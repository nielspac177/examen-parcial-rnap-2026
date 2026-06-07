"""Experimento de generalización entre conjuntos de datos (cambio de dominio).

El examen pide entrenar en un dataset y evaluar en otro adquirido con una cámara
distinta (DRIVE -> CHASE_DB1) para medir la brecha de rendimiento, y aplicar al
menos una estrategia de mitigación. Aquí:

1. Se carga un modelo entrenado en el dominio fuente.
2. Se evalúa en el dominio fuente (val) y en el dominio objetivo.
3. Como mitigación se compara el objetivo **con y sin CLAHE**, que normaliza el
   contraste local y reduce la diferencia de apariencia entre cámaras.

Uso:
    python -m q2_retina.src.domain_shift \
        --source-config q2_retina/configs/default.yaml \
        --target-dataset chase --target-root q2_retina/data/raw/CHASEDB1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.device import get_device  # noqa: E402
from q2_retina.src.data import RetinaFullDataset, build_samples, split_samples  # noqa: E402
from q2_retina.src.engine import evaluate_samples, load_config  # noqa: E402
from q2_retina.src.eval import load_model  # noqa: E402


def _eval_dataset(model, cfg_ds: dict, depth: int, device) -> dict:
    samples = build_samples(cfg_ds)
    ds = RetinaFullDataset(samples, pad_to=2**depth)
    return evaluate_samples(model, ds, device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-config", required=True)
    ap.add_argument("--target-dataset", default="chase")
    ap.add_argument("--target-root", required=True)
    ap.add_argument("--ckpt", default=None)
    args = ap.parse_args()

    cfg = load_config(args.source_config)
    device = get_device(cfg.get("device"))
    depth = cfg.get("depth", 4)
    ckpt = args.ckpt or str(Path(cfg["out_dir"]) / "best.pt")
    model = load_model(cfg, ckpt, device)

    # 1) Dominio fuente (validación)
    src_samples = build_samples(cfg)
    _, src_val = split_samples(src_samples, cfg.get("val_frac", 0.25), cfg.get("seed", 42))
    src_metrics = evaluate_samples(model, RetinaFullDataset(src_val, pad_to=2**depth), device)

    # 2) Dominio objetivo, sin y con CLAHE (mitigación)
    base = {"dataset": args.target_dataset, "root": args.target_root}
    tgt_noclahe = _eval_dataset(model, {**base, "use_clahe": False}, depth, device)
    tgt_clahe = _eval_dataset(model, {**base, "use_clahe": True}, depth, device)

    gap_noclahe = src_metrics["dice"] - tgt_noclahe["dice"]
    gap_clahe = src_metrics["dice"] - tgt_clahe["dice"]
    report = {
        "source_val": src_metrics,
        "target_no_clahe": tgt_noclahe,
        "target_clahe": tgt_clahe,
        "dice_gap_no_clahe": gap_noclahe,
        "dice_gap_clahe": gap_clahe,
        "gap_reduction_from_clahe": gap_noclahe - gap_clahe,
    }
    out = Path(cfg["out_dir"]) / "domain_shift.json"
    with open(out, "w") as f:
        json.dump(report, f, indent=2)

    print(f"[Q2] Dice fuente (val)        : {src_metrics['dice']:.4f}")
    print(f"[Q2] Dice objetivo sin CLAHE  : {tgt_noclahe['dice']:.4f} (brecha {gap_noclahe:+.4f})")
    print(f"[Q2] Dice objetivo con CLAHE  : {tgt_clahe['dice']:.4f} (brecha {gap_clahe:+.4f})")
    print(f"[Q2] CLAHE reduce la brecha en: {gap_noclahe - gap_clahe:+.4f} de Dice")
    print(f"[Q2] reporte: {out}")


if __name__ == "__main__":
    main()
