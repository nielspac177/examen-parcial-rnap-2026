"""Modelos de transfer learning con backbone preentrenado en ImageNet.

El enunciado permite explícitamente usar pesos preentrenados del backbone para
esta tarea. Se reemplaza la cabeza de clasificación por una de un solo logit
(binaria) y se ofrecen dos regímenes de ajuste fino:

* ``freeze_backbone=True``  -> extractor de características fijo (solo entrena la cabeza).
* ``freeze_backbone=False`` -> ajuste fino de toda la red (mejor con más datos).

Soporta ResNet-50 y EfficientNet-B0. La cabeza y la lógica de congelado son
propias; solo el backbone proviene de ``torchvision``.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torchvision.models as tvm


class TransferClassifier(nn.Module):
    def __init__(
        self,
        backbone: str = "resnet50",
        num_outputs: int = 1,
        pretrained: bool = True,
        freeze_backbone: bool = False,
        dropout: float = 0.4,
    ):
        super().__init__()
        self.backbone_name = backbone.lower()

        if self.backbone_name == "resnet50":
            weights = tvm.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
            net = tvm.resnet50(weights=weights)
            in_feats = net.fc.in_features
            net.fc = nn.Identity()
            self.backbone = net
            self._target = self.backbone.layer4[-1]  # último bloque conv (Grad-CAM)
        elif self.backbone_name in {"efficientnet_b0", "efficientnet"}:
            weights = tvm.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
            net = tvm.efficientnet_b0(weights=weights)
            in_feats = net.classifier[-1].in_features
            net.classifier = nn.Identity()
            self.backbone = net
            self._target = self.backbone.features[-1]
        else:
            raise ValueError(f"Backbone no soportado: {backbone!r}")

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_feats, num_outputs),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)
        return self.head(feats)

    @property
    def gradcam_target(self) -> nn.Module:
        return self._target


def build_classifier(cfg: dict) -> nn.Module:
    """Fábrica de modelos de Q1 según la configuración."""
    arch = cfg.get("model", "scratch").lower()
    if arch in {"scratch", "scratch_cnn", "cnn"}:
        from .scratch_cnn import ScratchCNN

        return ScratchCNN(
            in_channels=3,
            num_outputs=1,
            widths=tuple(cfg.get("widths", (32, 64, 128, 256))),
            dropout=cfg.get("dropout", 0.4),
        )
    return TransferClassifier(
        backbone=arch,
        num_outputs=1,
        pretrained=cfg.get("pretrained", True),
        freeze_backbone=cfg.get("freeze_backbone", False),
        dropout=cfg.get("dropout", 0.4),
    )
