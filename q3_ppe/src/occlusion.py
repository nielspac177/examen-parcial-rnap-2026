"""Análisis de robustez ante oclusión (Q3).

El examen pide particionar el conjunto de prueba por nivel estimado de oclusión
(bajo / medio / alto) y reportar la caída de rendimiento entre grupos. Como las
anotaciones de oclusión rara vez están disponibles, se **estima** el nivel de
oclusión de cada imagen a partir del solapamiento mutuo entre cajas: cuanto más
se solapan los objetos, mayor la probabilidad de oclusión.

Provee además utilidades para agregar una métrica por grupo de oclusión.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

Box = Tuple[float, float, float, float]


def _iou(a: Box, b: Box) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def occlusion_score(boxes: Sequence[Box]) -> float:
    """Puntaje de oclusión [0,1] de una imagen: IoU máximo entre pares de cajas.

    Si hay 0-1 objetos no hay oclusión por solapamiento (score 0).
    """
    if len(boxes) < 2:
        return 0.0
    best = 0.0
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            best = max(best, _iou(boxes[i], boxes[j]))
    return best


def occlusion_level(score: float, low: float = 0.1, high: float = 0.35) -> str:
    """Convierte un puntaje en una etiqueta bajo/medio/alto."""
    if score < low:
        return "bajo"
    if score < high:
        return "medio"
    return "alto"


def partition_by_occlusion(
    image_boxes: Dict[str, List[Box]], low: float = 0.1, high: float = 0.35
) -> Dict[str, List[str]]:
    """Agrupa los nombres de imagen por nivel de oclusión estimado."""
    groups: Dict[str, List[str]] = {"bajo": [], "medio": [], "alto": []}
    for name, boxes in image_boxes.items():
        lvl = occlusion_level(occlusion_score(boxes), low, high)
        groups[lvl].append(name)
    return groups


def aggregate_metric_by_group(
    groups: Dict[str, List[str]], per_image_metric: Dict[str, float]
) -> Dict[str, float]:
    """Promedia una métrica (p. ej. recall por imagen) dentro de cada grupo."""
    out = {}
    for lvl, names in groups.items():
        vals = [per_image_metric[n] for n in names if n in per_image_metric]
        out[lvl] = float(np.mean(vals)) if vals else float("nan")
    return out


def performance_drop(by_group: Dict[str, float]) -> Dict[str, float]:
    """Caída de rendimiento de cada grupo respecto al de menor oclusión."""
    base = by_group.get("bajo")
    if base is None or np.isnan(base):
        return {k: float("nan") for k in by_group}
    return {k: (base - v) for k, v in by_group.items()}
