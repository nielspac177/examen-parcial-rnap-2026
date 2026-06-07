"""Utilidades de inferencia y configuración compartidas por train/eval.

Separar la inferencia de imagen completa evita duplicar código entre el
entrenamiento (validación por época), la evaluación final y el experimento de
cambio de dominio.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import yaml

# Hace importable ``common`` y el paquete del repo al correr con `python -m`.
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.metrics import segmentation_metrics  # noqa: E402


def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


@torch.no_grad()
def infer_full(model, x: torch.Tensor, meta: dict, device) -> np.ndarray:
    """Predice el mapa de probabilidad de una imagen completa (padded).

    Recorta de vuelta al tamaño original guardado en ``meta``.
    """
    model.eval()
    x = x.to(device)
    if x.ndim == 3:
        x = x.unsqueeze(0)
    logits = model(x)
    prob = torch.sigmoid(logits)[0, 0].cpu().numpy()
    h, w = int(meta["h"]), int(meta["w"])
    return prob[:h, :w]


@torch.no_grad()
def evaluate_samples(model, full_dataset, device, threshold: float = 0.5) -> Dict[str, float]:
    """Promedia métricas de segmentación sobre un conjunto de imágenes completas."""
    accs: List[dict] = []
    for i in range(len(full_dataset)):
        x, mask, fov, meta = full_dataset[i]
        prob = infer_full(model, x, meta, device)
        gt = mask.numpy()
        fov_np = fov.numpy().astype(bool)
        m = segmentation_metrics(gt, prob, mask=fov_np, threshold=threshold)
        accs.append(m.as_dict())
    keys = accs[0].keys()
    return {k: float(np.nanmean([a[k] for a in accs])) for k in keys}
