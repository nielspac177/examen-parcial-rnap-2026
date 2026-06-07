"""Análisis cualitativo de fallos del clasificador (Q1).

Identifica los ejemplos peor clasificados del conjunto de prueba (mayor error
entre la probabilidad predicha y la etiqueta real), guarda un mosaico con sus
imágenes y emite hipótesis automáticas sobre la causa (falso positivo vs. falso
negativo, confianza). El examen pide comentar al menos cinco casos.

Uso:
    python -m q1_tire.src.failures --config q1_tire/configs/default.yaml --n 6
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.device import get_device  # noqa: E402
from q1_tire.src.data import TireDataset  # noqa: E402
from q1_tire.src.gradcam import denormalize  # noqa: E402
from q1_tire.src.eval import load_model  # noqa: E402
from q1_tire.src.train import build_items, load_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--n", type=int, default=6)
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = get_device(cfg.get("device"))
    out_dir = Path(cfg.get("out_dir", "q1_tire/runs/default"))
    ckpt = args.ckpt or str(out_dir / "best.pt")

    (_, _, test_items), names = build_items(cfg)
    ds = TireDataset(test_items, size=cfg.get("img_size", 224), train=False)
    model, names = load_model(cfg, ckpt, device)

    rows = []
    with torch.no_grad():
        for i in range(len(ds)):
            x, y = ds[i]
            prob = torch.sigmoid(model(x.unsqueeze(0).to(device)).squeeze()).item()
            label = int(y.item())
            error = abs(prob - label)
            rows.append({"idx": i, "label": label, "prob": prob, "error": error})

    rows.sort(key=lambda r: r["error"], reverse=True)
    worst = [r for r in rows if (r["prob"] >= 0.5) != (r["label"] == 1)][: args.n]
    if len(worst) < args.n:  # completar con los de mayor error
        worst = rows[: args.n]

    # Hipótesis automática por caso
    for r in worst:
        pred = 1 if r["prob"] >= 0.5 else 0
        if pred == 1 and r["label"] == 0:
            r["tipo"] = "Falso positivo (textura sana confundida con daño)"
        elif pred == 0 and r["label"] == 1:
            r["tipo"] = "Falso negativo (daño no detectado: posible grieta sutil/iluminación)"
        else:
            r["tipo"] = "Correcto pero de baja confianza"
        r["pred"] = names[pred] if pred < len(names) else str(pred)
        r["real"] = names[r["label"]] if r["label"] < len(names) else str(r["label"])

    # Mosaico
    ncol = min(3, len(worst))
    nrow = int(np.ceil(len(worst) / ncol)) if worst else 1
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 3.2 * nrow))
    axes = np.atleast_1d(axes).ravel()
    for ax, r in zip(axes, worst):
        x, _ = ds[r["idx"]]
        ax.imshow(denormalize(x))
        ax.set_title(f"real={r['real']} pred={r['pred']}\np={r['prob']:.2f}", fontsize=8)
        ax.axis("off")
    for ax in axes[len(worst):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig("reports/q1_tires/figures/failure_cases.png", dpi=150)

    with open(out_dir / "failure_cases.json", "w") as f:
        json.dump(worst, f, indent=2)
    print("[Q1] Casos mal clasificados:")
    for r in worst:
        print(f"    idx={r['idx']} real={r['real']} pred={r['pred']} p={r['prob']:.2f} -> {r['tipo']}")
    print("[Q1] figura: reports/q1_tires/figures/failure_cases.png")


if __name__ == "__main__":
    main()
