"""Control de aleatoriedad para experimentos reproducibles.

La reproducibilidad es un requisito explícito del examen ("el código debe
ejecutarse de extremo a extremo"). Fijar la semilla en todas las fuentes de
aleatoriedad (Python, NumPy, PyTorch) y, opcionalmente, forzar kernels
deterministas hace que dos corridas con la misma configuración produzcan los
mismos números.
"""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def seed_everything(seed: int = 42, deterministic: bool = True) -> int:
    """Fija la semilla global y devuelve el valor usado.

    Parameters
    ----------
    seed:
        Semilla entera aplicada a ``random``, ``numpy`` y ``torch``.
    deterministic:
        Si es ``True`` se desactiva el autotuner de cuDNN y se pide a PyTorch
        que use algoritmos deterministas cuando existan. En MPS/CPU el efecto
        es limitado pero no perjudica.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # warn_only evita que la falta de un kernel determinista en MPS aborte.
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:  # pragma: no cover - depende de la versión
            pass
    return seed


def seed_worker(worker_id: int) -> None:
    """Inicializa la semilla de cada worker del ``DataLoader``.

    Se pasa como ``worker_init_fn`` para que el barajado y las augmentations
    aplicadas en subprocesos también sean reproducibles.
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
