"""CNN convolucional implementada desde cero para clasificación de textura.

Arquitectura tipo VGG reducida: bloques (Conv-BN-ReLU) con submuestreo, seguidos
de *global average pooling* y una cabeza lineal. Se diseñó para clasificación
binaria de textura de llantas (buen estado vs. dañada) y para servir de línea
base "desde cero" frente al transfer learning.

La salida es un único logit (se usa con ``BCEWithLogitsLoss``). El atributo
``features`` expone la última capa convolucional como objetivo natural de
Grad-CAM.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, n_convs: int = 2):
        super().__init__()
        layers = []
        c = in_ch
        for _ in range(n_convs):
            layers += [
                nn.Conv2d(c, out_ch, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            ]
            c = out_ch
        layers.append(nn.MaxPool2d(2))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class ScratchCNN(nn.Module):
    """CNN propia para textura. ``widths`` define los canales por etapa."""

    def __init__(
        self,
        in_channels: int = 3,
        num_outputs: int = 1,
        widths=(32, 64, 128, 256),
        dropout: float = 0.4,
    ):
        super().__init__()
        blocks = []
        c = in_channels
        for w in widths:
            blocks.append(ConvBlock(c, w))
            c = w
        # `features` se hookea para Grad-CAM (mapas espaciales más profundos).
        self.features = nn.Sequential(*blocks)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(widths[-1], num_outputs),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.gap(x)
        return self.classifier(x)

    @property
    def gradcam_target(self) -> nn.Module:
        """Última capa convolucional (objetivo recomendado para Grad-CAM)."""
        last_block = self.features[-1].block
        convs = [m for m in last_block if isinstance(m, nn.Conv2d)]
        return convs[-1]
