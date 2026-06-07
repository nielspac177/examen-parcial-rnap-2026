"""Evaluación final de un modelo entrenado de Q2.

Carga el mejor checkpoint, calcula las métricas en distribución (sensibilidad,
especificidad, F1, AUC-ROC, Dice) y genera figuras cualitativas (tríada
imagen/máscara/predicción) para el informe.

Uso:
    python -m q2_retina.src.eval --config q2_retina/configs/default.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.device import get_device  # noqa: E402
from common.viz import show_segmentation_triplet  # noqa: E402
from q2_retina.src.data import RetinaFullDataset, build_samples, split_samples  # noqa: E402
from q2_retina.src.engine import evaluate_samples, infer_full, load_config  # noqa: E402
from q2_retina.src.models.unet import build_unet  # noqa: E402


def load_model(cfg: dict, ckpt_path: str, device):
    model = build_unet(
        cfg.get("model", "unet"),
        in_channels=1,
        out_channels=1,
        base_channels=cfg.get("base_channels", 32),
        depth=cfg.get("depth", 4),
        dropout=cfg.get("dropout", 0.0),
    ).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", default=None, help="ruta a best.pt (por defecto out_dir/best.pt)")
    ap.add_argument("--n-figures", type=int, default=3)
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = get_device(cfg.get("device"))
    out_dir = Path(cfg.get("out_dir", "q2_retina/runs/default"))
    ckpt_path = args.ckpt or str(out_dir / "best.pt")

    samples = build_samples(cfg)
    _, val_s = split_samples(samples, cfg.get("val_frac", 0.25), cfg.get("seed", 42))
    val_ds = RetinaFullDataset(val_s, pad_to=2 ** cfg.get("depth", 4))

    model = load_model(cfg, ckpt_path, device)
    metrics = evaluate_samples(model, val_ds, device)
    print("[Q2] Métricas en distribución (validación):")
    for k, v in metrics.items():
        print(f"    {k:12s}: {v:.4f}")

    fig_dir = Path("reports/q2_retina/figures")
    for i in range(min(args.n_figures, len(val_ds))):
        x, mask, fov, meta = val_ds[i]
        prob = infer_full(model, x, meta, device)
        img = x[0, : int(meta["h"]), : int(meta["w"])].numpy()
        show_segmentation_triplet(
            img, mask.numpy(), (prob > 0.5).astype(np.uint8),
            fig_dir / f"qualitative_{meta['name']}.png",
        )
    with open(out_dir / "eval_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[Q2] figuras guardadas en {fig_dir}")


if __name__ == "__main__":
    main()
