"""Utilidades compartidas entre los tres proyectos del examen parcial.

Reúne en un solo lugar las piezas que se repiten en clasificación (Q1),
segmentación (Q2) y detección (Q3): control de semillas, selección de
dispositivo (MPS/CUDA/CPU), métricas y herramientas de visualización.
"""

from .seed import seed_everything
from .device import get_device

__all__ = ["seed_everything", "get_device"]
