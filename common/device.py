"""Selección de dispositivo de cómputo.

El repositorio se desarrolló en un Apple Silicon (M3 Max) que expone la GPU
mediante el backend MPS de PyTorch, pero debe correr igual en una máquina con
GPU NVIDIA (CUDA) o en CPU pura (CI de GitHub Actions). Esta función centraliza
la elección para que el resto del código no tenga que repetir la lógica.
"""

from __future__ import annotations

import torch


def get_device(prefer: str | None = None) -> torch.device:
    """Devuelve el mejor dispositivo disponible.

    Orden de preferencia: CUDA → MPS → CPU. Con ``prefer`` se puede forzar uno
    concreto (útil en los tests, que se ejecutan en CPU).
    """
    if prefer is not None:
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def device_name(device: torch.device) -> str:
    """Nombre legible del dispositivo para los logs y los informes."""
    if device.type == "cuda":
        return torch.cuda.get_device_name(0)
    if device.type == "mps":
        return "Apple Silicon GPU (MPS)"
    return "CPU"
