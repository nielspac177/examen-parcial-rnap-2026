"""Análisis cualitativo de fallos por grosor de vaso.

El examen pide identificar qué vasos son más difíciles de segmentar (capilares
finos vs. arterias grandes) y explicarlo. Aquí se cuantifica:

1. Para cada píxel-vaso de la máscara real se estima el **grosor local** con la
   transformada de distancia (radio * 2). Se agrupan en finos / medios / gruesos.
2. Se mide la **sensibilidad (recall)** del modelo en cada grupo.

La predicción típica de la U-Net acierta mucho mejor en vasos gruesos que en
capilares finos; esto evidencia la pérdida de detalle del submuestreo y motiva
las skip connections y las variantes con atención.

Uso:
    python -m q2_retina.src.failures --config q2_retina/configs/default.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common.device import get_device  # noqa: E402
from q2_retina.src.data import RetinaFullDataset, build_samples, split_samples  # noqa: E402
from q2_retina.src.engine import infer_full, load_config  # noqa: E402
from q2_retina.src.eval import load_model  # noqa: E402


def vessel_thickness(mask: np.ndarray) -> np.ndarray:
    """Grosor local aproximado (en píxeles) de cada píxel-vaso."""
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3)
    return dist * 2.0  # diámetro ~ 2 * radio


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = get_device(cfg.get("device"))
    depth = cfg.get("depth", 4)
    ckpt = args.ckpt or str(Path(cfg["out_dir"]) / "best.pt")
    model = load_model(cfg, ckpt, device)

    samples = build_samples(cfg)
    _, val_s = split_samples(samples, cfg.get("val_frac", 0.25), cfg.get("seed", 42))
    val_ds = RetinaFullDataset(val_s, pad_to=2**depth)

    bins = [(0, 3, "finos"), (3, 6, "medios"), (6, 99, "gruesos")]
    hits = {name: 0 for *_, name in bins}
    totals = {name: 0 for *_, name in bins}

    for i in range(len(val_ds)):
        x, mask, fov, meta = val_ds[i]
        prob = infer_full(model, x, meta, device)
        gt = mask.numpy().astype(np.uint8)
        pred = (prob > 0.5).astype(np.uint8)
        thick = vessel_thickness(gt)
        for lo, hi, name in bins:
            sel = (gt == 1) & (thick >= lo) & (thick < hi)
            totals[name] += int(sel.sum())
            hits[name] += int((pred[sel] == 1).sum())

    recall = {n: (hits[n] / totals[n] if totals[n] else float("nan")) for *_, n in bins}
    print("[Q2] Sensibilidad por grosor de vaso:")
    for *_, n in bins:
        print(f"    {n:8s}: recall={recall[n]:.4f}  (n={totals[n]} px)")

    out_dir = Path(cfg["out_dir"])
    with open(out_dir / "failure_by_thickness.json", "w") as f:
        json.dump({"recall": recall, "pixels": totals}, f, indent=2)

    names = [n for *_, n in bins]
    fig, ax = plt.subplots(figsize=(4.5, 3.4))
    ax.bar(names, [recall[n] for n in names], color=["#d73027", "#fc8d59", "#4575b4"])
    ax.set_ylabel("Sensibilidad (recall)")
    ax.set_title("Dificultad por grosor de vaso")
    ax.set_ylim(0, 1)
    for i, n in enumerate(names):
        ax.text(i, recall[n] + 0.02, f"{recall[n]:.2f}", ha="center")
    fig.tight_layout()
    fig.savefig("reports/q2_retina/figures/failure_by_thickness.png", dpi=150)
    print("[Q2] figura: reports/q2_retina/figures/failure_by_thickness.png")


if __name__ == "__main__":
    main()
