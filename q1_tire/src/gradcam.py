"""Interpretabilidad con Grad-CAM para el clasificador de llantas (Q1).

Usa la implementación propia de ``common.gradcam`` para generar mapas de
activación de clase sobre ejemplos de ambas clases (buen estado / dañada),
mostrando qué regiones de la textura activan la predicción de daño.

Uso:
    python -m q1_tire.src.gradcam --config q1_tire/configs/default.yaml --n 6
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.device import get_device  # noqa: E402
from common.gradcam import GradCAM  # noqa: E402
from common.viz import overlay_heatmap  # noqa: E402
from q1_tire.src.data import IMAGENET_MEAN, IMAGENET_STD, TireDataset  # noqa: E402
from q1_tire.src.eval import load_model  # noqa: E402
from q1_tire.src.train import build_items, load_config  # noqa: E402


def denormalize(x: torch.Tensor) -> np.ndarray:
    """Revierte la normalización ImageNet para visualizar la imagen."""
    img = x.cpu().numpy().transpose(1, 2, 0)
    img = img * np.array(IMAGENET_STD) + np.array(IMAGENET_MEAN)
    return np.clip(img, 0, 1)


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

    fig_dir = Path("reports/q1_tires/figures")
    cam = GradCAM(model, model.gradcam_target)
    shown = {0: 0, 1: 0}
    per_class = max(1, args.n // 2)
    for i in range(len(ds)):
        x, y = ds[i]
        label = int(y.item())
        if shown[label] >= per_class:
            continue
        heat = cam(x.unsqueeze(0).to(device))
        img = denormalize(x)
        cls = names[label] if label < len(names) else str(label)
        overlay_heatmap(img, heat, fig_dir / f"gradcam_{cls}_{i}.png")
        shown[label] += 1
        if all(v >= per_class for v in shown.values()):
            break
    cam.remove()
    print(f"[Q1] Grad-CAM guardado en {fig_dir} (ambas clases: {names})")


if __name__ == "__main__":
    main()
