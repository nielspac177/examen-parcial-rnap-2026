"""Funciones de pérdida para segmentación binaria, implementadas desde cero.

El examen pide comparar funciones de pérdida (BCE vs. Dice vs. combinada) como
parte de la ablación. La segmentación de vasos es un problema muy desbalanceado
(los vasos ocupan ~10 % de los píxeles dentro del FOV), por lo que la elección
de la pérdida importa mucho:

* **BCE** trata cada píxel por igual → sesgo hacia el fondo mayoritario.
* **Dice** optimiza directamente el solapamiento → robusta al desbalance.
* **Combinada** (BCE + Dice) suma estabilidad de gradiente y foco en la región.
* **Focal** (Lin et al., 2017) baja el peso de los píxeles fáciles.
* **Tversky** generaliza Dice ponderando FP vs FN (útil para subir sensibilidad).

Todas reciben *logits* (sin sigmoide) y la máscara objetivo en {0,1}.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        probs = probs.reshape(probs.size(0), -1)
        target = target.reshape(target.size(0), -1).float()
        inter = (probs * target).sum(dim=1)
        union = probs.sum(dim=1) + target.sum(dim=1)
        dice = (2 * inter + self.smooth) / (union + self.smooth)
        return (1 - dice).mean()


class FocalLoss(nn.Module):
    """Focal loss binaria. ``gamma`` controla el down-weighting de fáciles."""

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        target = target.float()
        bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        p = torch.sigmoid(logits)
        p_t = p * target + (1 - p) * (1 - target)
        alpha_t = self.alpha * target + (1 - self.alpha) * (1 - target)
        loss = alpha_t * (1 - p_t).pow(self.gamma) * bce
        return loss.mean()


class TverskyLoss(nn.Module):
    """Tversky loss: ``alpha`` pondera FP, ``beta`` pondera FN."""

    def __init__(self, alpha: float = 0.3, beta: float = 0.7, smooth: float = 1.0):
        super().__init__()
        self.alpha, self.beta, self.smooth = alpha, beta, smooth

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits).reshape(logits.size(0), -1)
        target = target.reshape(target.size(0), -1).float()
        tp = (probs * target).sum(dim=1)
        fp = (probs * (1 - target)).sum(dim=1)
        fn = ((1 - probs) * target).sum(dim=1)
        tversky = (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)
        return (1 - tversky).mean()


class ComboLoss(nn.Module):
    """Combinación ponderada BCE + Dice (la opción por defecto recomendada)."""

    def __init__(self, bce_weight: float = 0.5, pos_weight: float | None = None):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice = DiceLoss()
        self.pos_weight = pos_weight

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        target = target.float()
        pw = None
        if self.pos_weight is not None:
            pw = torch.as_tensor(self.pos_weight, device=logits.device, dtype=logits.dtype)
        bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pw)
        return self.bce_weight * bce + (1 - self.bce_weight) * self.dice(logits, target)


def build_loss(name: str, **kwargs) -> nn.Module:
    """Selecciona la pérdida por nombre desde la configuración."""
    name = name.lower()
    table = {
        "bce": lambda: _BCE(**kwargs),
        "dice": lambda: DiceLoss(),
        "focal": lambda: FocalLoss(**{k: v for k, v in kwargs.items() if k in {"alpha", "gamma"}}),
        "tversky": lambda: TverskyLoss(**{k: v for k, v in kwargs.items() if k in {"alpha", "beta"}}),
        "combo": lambda: ComboLoss(**{k: v for k, v in kwargs.items() if k in {"bce_weight", "pos_weight"}}),
    }
    if name not in table:
        raise ValueError(f"Pérdida desconocida: {name!r}")
    return table[name]()


class _BCE(nn.Module):
    def __init__(self, pos_weight: float | None = None, **_):
        super().__init__()
        self.pos_weight = pos_weight

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pw = None
        if self.pos_weight is not None:
            pw = torch.as_tensor(self.pos_weight, device=logits.device, dtype=logits.dtype)
        return F.binary_cross_entropy_with_logits(logits, target.float(), pos_weight=pw)
