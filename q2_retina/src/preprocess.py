"""Preprocesamiento de imágenes de fundus.

Dos utilidades clave para la segmentación de vasos y, sobre todo, para la
estrategia de adaptación de dominio que pide el examen:

* **Canal verde**: en fotografía de fundus el canal verde tiene el mayor
  contraste vaso/fondo; es la entrada estándar en la literatura.
* **CLAHE** (Contrast Limited Adaptive Histogram Equalization): normaliza el
  contraste local. Reduce las diferencias de iluminación/cámara entre datasets
  (DRIVE vs. CHASE_DB1) y es la principal herramienta para cerrar la brecha de
  dominio sin reentrenar.

También se incluye la estimación de la máscara del campo de visión (FOV), el
círculo de retina visible fuera del cual no se evalúa.
"""

from __future__ import annotations

import cv2
import numpy as np


def green_channel(rgb: np.ndarray) -> np.ndarray:
    """Devuelve el canal verde (HxW, uint8) de una imagen RGB."""
    return rgb[..., 1]


def apply_clahe(gray: np.ndarray, clip_limit: float = 2.0, grid: int = 8) -> np.ndarray:
    """Aplica CLAHE a una imagen en escala de grises uint8."""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(grid, grid))
    return clahe.apply(gray)


def estimate_fov_mask(rgb: np.ndarray, thresh: int = 20) -> np.ndarray:
    """Estima la máscara binaria del FOV a partir de la luminancia.

    El fondo fuera de la retina es casi negro; un umbral simple sobre el canal
    rojo (o la luminancia) lo separa. Se limpia con operaciones morfológicas.
    """
    lum = rgb[..., 0] if rgb.ndim == 3 else rgb
    mask = (lum > thresh).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask.astype(np.uint8)


def preprocess_fundus(
    rgb: np.ndarray, use_clahe: bool = True, clip_limit: float = 2.0
) -> np.ndarray:
    """Pipeline completo: canal verde -> (CLAHE) -> normalización a [0,1].

    Devuelve un array float32 (HxW) listo para apilar como canal de entrada.
    """
    g = green_channel(rgb) if rgb.ndim == 3 else rgb
    if use_clahe:
        g = apply_clahe(g, clip_limit=clip_limit)
    return (g.astype(np.float32) / 255.0)
