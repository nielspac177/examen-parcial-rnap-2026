"""Funciones de visualización para figuras de los informes.

Se mantienen sencillas y dependientes solo de matplotlib para que las figuras
sean reproducibles y se puedan regenerar con un comando. Paleta apta para
daltónicos donde aplica.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

import matplotlib

matplotlib.use("Agg")  # backend sin pantalla, necesario en CI
import matplotlib.pyplot as plt  # noqa: E402


def _ensure_parent(path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def plot_confusion_matrix(
    cm: np.ndarray, class_names: Sequence[str], out_path: str | Path, title: str = ""
) -> Path:
    """Dibuja y guarda una matriz de confusión anotada."""
    out_path = _ensure_parent(out_path)
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Verdad")
    if title:
        ax.set_title(title)
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, str(cm[i, j]), ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_curves(history: dict, out_path: str | Path, title: str = "") -> Path:
    """Curvas de entrenamiento (una línea por clave del historial)."""
    out_path = _ensure_parent(out_path)
    fig, ax = plt.subplots(figsize=(5.0, 3.6))
    for key, values in history.items():
        ax.plot(range(1, len(values) + 1), values, label=key, marker="o", ms=3)
    ax.set_xlabel("Época")
    ax.set_ylabel("Valor")
    if title:
        ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def overlay_heatmap(
    image: np.ndarray, heatmap: np.ndarray, out_path: str | Path, alpha: float = 0.5
) -> Path:
    """Superpone un mapa de calor (Grad-CAM / probabilidad) sobre la imagen."""
    out_path = _ensure_parent(out_path)
    fig, ax = plt.subplots(figsize=(4.0, 4.0))
    if image.ndim == 2:
        ax.imshow(image, cmap="gray")
    else:
        ax.imshow(image)
    ax.imshow(heatmap, cmap="jet", alpha=alpha)
    ax.axis("off")
    fig.tight_layout(pad=0)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def show_segmentation_triplet(
    image: np.ndarray, gt: np.ndarray, pred: np.ndarray, out_path: str | Path
) -> Path:
    """Panel imagen / máscara real / predicción para el análisis cualitativo."""
    out_path = _ensure_parent(out_path)
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.2))
    titles = ["Imagen", "Máscara real", "Predicción"]
    panels = [image, gt, pred]
    for ax, t, p in zip(axes, titles, panels):
        ax.imshow(p, cmap=None if (p.ndim == 3) else "gray")
        ax.set_title(t)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
