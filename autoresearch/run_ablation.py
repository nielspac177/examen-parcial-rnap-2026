"""Driver del bucle de autoresearch para Q2 (ablación sobre STARE).

Ejecuta una lista de configuraciones, parsea la métrica primaria
(`dice_val`) y la secundaria (`auc_val`), y mantiene el estado en
`autoresearch.jsonl` + un worklog + un dashboard, siguiendo el protocolo de la
skill autoresearch. Cada experimento que mejora el mejor Dice se marca `keep`.

Uso:
    python -m autoresearch.run_ablation
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AR = ROOT / "autoresearch"
JSONL = AR / "autoresearch.jsonl"
DASH = AR / "autoresearch-dashboard.md"
WORKLOG = AR / "experiments" / "worklog.md"

# (descripción, config). El primero es el baseline del segmento.
EXPERIMENTS = [
    ("baseline: U-Net + combo BCE+Dice + CLAHE", "q2_retina/configs/ar_base.yaml"),
    ("pérdida Dice pura", "q2_retina/configs/ar_dice.yaml"),
    ("pérdida BCE pura", "q2_retina/configs/ar_bce.yaml"),
    ("Attention U-Net", "q2_retina/configs/ar_attention.yaml"),
    ("sin CLAHE", "q2_retina/configs/ar_noclahe.yaml"),
    ("profundidad 3 (vs 4)", "q2_retina/configs/ar_depth3.yaml"),
]


def run_one(config: str):
    env = {"AR_CONFIG": config}
    t0 = time.time()
    proc = subprocess.run(
        ["bash", str(AR / "autoresearch.sh")],
        cwd=str(ROOT), env={**__import__("os").environ, **env},
        capture_output=True, text=True,
    )
    dur = time.time() - t0
    out = proc.stdout + proc.stderr
    dice = auc = 0.0
    for line in out.splitlines():
        m = re.search(r"METRIC dice_val=([0-9.]+)", line)
        if m:
            dice = float(m.group(1))
        m = re.search(r"METRIC auc_val=([0-9.]+)", line)
        if m:
            auc = float(m.group(1))
    return dice, auc, dur, proc.returncode


def write_dashboard(results):
    best = max((r["dice"] for r in results if r["status"] != "crash"), default=0.0)
    base = results[0]["dice"] if results else 0.0
    lines = [
        "# Autoresearch Dashboard: Q2 segmentación de vasos (STARE)",
        "",
        f"**Runs:** {len(results)} | "
        f"**Kept:** {sum(r['status']=='keep' for r in results)} | "
        f"**Discarded:** {sum(r['status']=='discard' for r in results)} | "
        f"**Crashed:** {sum(r['status']=='crash' for r in results)}",
        f"**Baseline:** dice={base:.4f} (#1)",
        f"**Best:** dice={best:.4f}",
        "",
        "| # | dice_val | auc_val | status | descripción |",
        "|---|----------|---------|--------|-------------|",
    ]
    for r in results:
        delta = f" ({(r['dice']-base)*100:+.1f}%)" if base else ""
        lines.append(
            f"| {r['run']} | {r['dice']:.4f}{delta} | {r['auc']:.4f} | {r['status']} | {r['desc']} |"
        )
    DASH.write_text("\n".join(lines) + "\n")


def main():
    AR.mkdir(exist_ok=True)
    (AR / "experiments").mkdir(exist_ok=True)
    JSONL.write_text(
        json.dumps({"type": "config", "name": "q2-vessel-dice", "metricName": "dice_val",
                    "metricUnit": "Dice", "bestDirection": "higher"}) + "\n"
    )
    WORKLOG.write_text(
        "# Worklog — Autoresearch Q2 (STARE)\n\n"
        "Objetivo: maximizar el Dice de validación de la U-Net de segmentación de vasos.\n"
        "Cada experimento entrena 15 épocas con la misma partición (seed=42).\n\n"
    )

    results = []
    best = -1.0
    for i, (desc, config) in enumerate(EXPERIMENTS, start=1):
        print(f"\n===== Run {i}: {desc} ({config}) =====", flush=True)
        dice, auc, dur, rc = run_one(config)
        if rc != 0:
            status = "crash"
        elif dice > best:
            status = "keep"
            best = dice
        else:
            status = "discard"
        results.append({"run": i, "dice": dice, "auc": auc, "status": status,
                        "desc": desc, "config": config, "dur": dur})
        with open(JSONL, "a") as f:
            f.write(json.dumps({"run": i, "metric": dice, "metrics": {"auc_val": auc},
                                "status": status, "description": desc,
                                "timestamp": int(time.time()), "segment": 0}) + "\n")
        with open(WORKLOG, "a") as f:
            f.write(f"### Run {i}: {desc} — dice={dice:.4f} ({status.upper()})\n"
                    f"- config: {config}\n- auc={auc:.4f}, duración={dur:.0f}s\n"
                    f"- delta vs baseline: {(dice-results[0]['dice'])*100:+.1f}%\n\n")
        write_dashboard(results)
        print(f"Run {i}: dice={dice:.4f} auc={auc:.4f} -> {status} ({dur:.0f}s)", flush=True)

    # Resumen final para el informe
    with open(AR / "ablation_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\n=== ABLACIÓN COMPLETA ===", flush=True)
    for r in results:
        print(f"  {r['desc']:42s} dice={r['dice']:.4f} auc={r['auc']:.4f} [{r['status']}]")


if __name__ == "__main__":
    main()
