"""Evaluación final del clasificador de llantas (Q1).

Calcula exactitud, precisión, recall, F1 y AUC-ROC sobre el conjunto de prueba,
genera la matriz de confusión comentada y guarda las métricas en JSON.

Uso:
    python -m q1_tire.src.eval --config q1_tire/configs/default.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.device import get_device  # noqa: E402
from common.metrics import classification_metrics, confusion_matrix  # noqa: E402
from common.viz import plot_confusion_matrix  # noqa: E402
from q1_tire.src.data import TireDataset  # noqa: E402
from q1_tire.src.models.transfer import build_classifier  # noqa: E402
from q1_tire.src.train import build_items, load_config  # noqa: E402


def load_model(cfg, ckpt_path, device):
    model = build_classifier(cfg).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt.get("classes", ["normal", "cracked"])


@torch.no_grad()
def predict(model, loader, device):
    probs, labels = [], []
    for x, y in loader:
        logit = model(x.to(device)).squeeze(1)
        probs.append(torch.sigmoid(logit).cpu())
        labels.append(y)
    return torch.cat(probs).numpy(), torch.cat(labels).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = get_device(cfg.get("device"))
    out_dir = Path(cfg.get("out_dir", "q1_tire/runs/default"))
    ckpt = args.ckpt or str(out_dir / "best.pt")

    (_, _, test_items), names = build_items(cfg)
    test_ds = TireDataset(test_items, size=cfg.get("img_size", 224), train=False)
    loader = DataLoader(test_ds, batch_size=cfg.get("batch_size", 32), shuffle=False)

    model, names = load_model(cfg, ckpt, device)
    probs, labels = predict(model, loader, device)
    m = classification_metrics(labels, probs)
    cm = confusion_matrix(labels, (probs >= 0.5).astype(int), num_classes=2)

    print("[Q1] Métricas en prueba:")
    for k, v in m.as_dict().items():
        print(f"    {k:10s}: {v:.4f}")
    print(f"[Q1] Matriz de confusión (filas=verdad {names}):\n{cm}")

    plot_confusion_matrix(cm, names, "reports/q1_tires/figures/confusion_matrix.png", "Matriz de confusión (prueba)")
    with open(out_dir / "test_metrics.json", "w") as f:
        json.dump({"metrics": m.as_dict(), "confusion_matrix": cm.tolist(), "classes": names}, f, indent=2)
    print("[Q1] figura: reports/q1_tires/figures/confusion_matrix.png")


if __name__ == "__main__":
    main()
