"""Métricas de evaluación compartidas por los tres proyectos.

Se implementan a mano (sobre NumPy / scikit-learn) para tener control total
sobre las definiciones y poder reportarlas exactamente como pide el examen:

* Clasificación (Q1): exactitud, precisión, recall, F1 y AUC-ROC + matriz de
  confusión.
* Segmentación (Q2): Dice, IoU, sensibilidad, especificidad, F1, AUC-ROC.

Las funciones aceptan ``numpy.ndarray`` o ``torch.Tensor`` indistintamente.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict

import numpy as np

try:  # torch es opcional para que el módulo se pueda importar sin él
    import torch

    _Tensor = torch.Tensor
except Exception:  # pragma: no cover
    torch = None
    _Tensor = ()


def _to_numpy(x) -> np.ndarray:
    if torch is not None and isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


# --------------------------------------------------------------------------- #
# Clasificación binaria (Q1)
# --------------------------------------------------------------------------- #
@dataclass
class ClassificationMetrics:
    accuracy: float
    precision: float
    recall: float
    f1: float
    auc_roc: float

    def as_dict(self) -> Dict[str, float]:
        return asdict(self)


def classification_metrics(
    y_true, y_prob, threshold: float = 0.5
) -> ClassificationMetrics:
    """Calcula las métricas de clasificación binaria.

    ``y_prob`` es la probabilidad de la clase positiva (p. ej. "dañada").
    El AUC-ROC se calcula sobre las probabilidades; el resto sobre la
    predicción binarizada con ``threshold``.
    """
    from sklearn.metrics import roc_auc_score

    y_true = _to_numpy(y_true).astype(int).ravel()
    y_prob = _to_numpy(y_prob).astype(float).ravel()
    y_pred = (y_prob >= threshold).astype(int)

    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())

    accuracy = (tp + tn) / max(tp + tn + fp + fn, 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    try:
        auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else float("nan")
    except ValueError:
        auc = float("nan")

    return ClassificationMetrics(accuracy, precision, recall, f1, auc)


def confusion_matrix(y_true, y_pred, num_classes: int = 2) -> np.ndarray:
    """Matriz de confusión ``num_classes x num_classes`` (filas = verdad)."""
    y_true = _to_numpy(y_true).astype(int).ravel()
    y_pred = _to_numpy(y_pred).astype(int).ravel()
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


# --------------------------------------------------------------------------- #
# Segmentación binaria (Q2)
# --------------------------------------------------------------------------- #
@dataclass
class SegmentationMetrics:
    dice: float
    iou: float
    sensitivity: float  # recall de la clase vaso (foreground)
    specificity: float
    f1: float
    accuracy: float
    auc_roc: float

    def as_dict(self) -> Dict[str, float]:
        return asdict(self)


def segmentation_metrics(
    y_true, y_prob, mask=None, threshold: float = 0.5
) -> SegmentationMetrics:
    """Métricas de segmentación binaria píxel a píxel.

    Parameters
    ----------
    y_true: máscara binaria de referencia (vaso = 1).
    y_prob: probabilidad por píxel predicha por el modelo.
    mask:   máscara opcional del campo de visión (FOV); los píxeles fuera de
            ella se excluyen, como es estándar en los benchmarks DRIVE/CHASE.
    """
    from sklearn.metrics import roc_auc_score

    y_true = _to_numpy(y_true).astype(np.uint8).ravel()
    y_prob = _to_numpy(y_prob).astype(float).ravel()
    if mask is not None:
        m = _to_numpy(mask).astype(bool).ravel()
        y_true, y_prob = y_true[m], y_prob[m]
    y_pred = (y_prob >= threshold).astype(np.uint8)

    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())

    dice = 2 * tp / max(2 * tp + fp + fn, 1)
    iou = tp / max(tp + fp + fn, 1)
    sensitivity = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    precision = tp / max(tp + fp, 1)
    f1 = 2 * precision * sensitivity / max(precision + sensitivity, 1e-12)
    accuracy = (tp + tn) / max(tp + tn + fp + fn, 1)
    try:
        auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else float("nan")
    except ValueError:
        auc = float("nan")

    return SegmentationMetrics(dice, iou, sensitivity, specificity, f1, accuracy, auc)
