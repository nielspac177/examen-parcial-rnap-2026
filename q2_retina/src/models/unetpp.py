"""U-Net++ / Nested U-Net (Zhou et al., 2018), implementada desde cero.

Rediseña las conexiones de salto como una malla densa de nodos intermedios
``X[i][j]``: cada nodo recibe todas las salidas previas de su mismo nivel más la
versión submuestreada del nivel inferior. El objetivo es reducir la brecha
semántica entre las features del codificador y del decodificador. Aquí se usa
una profundidad fija de 4 niveles (la configuración canónica del artículo).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .unet import DoubleConv


class UNetPlusPlus(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 32,
        depth: int = 4,  # aceptado por compatibilidad de API; U-Net++ usa 5 niveles
        dropout: float = 0.0,
        deep_supervision: bool = False,
    ):
        super().__init__()
        self.deep_supervision = deep_supervision
        c = [base_channels * (2**i) for i in range(5)]  # [32,64,128,256,512]
        self.pool = nn.MaxPool2d(2)
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)

        # Columna 0 (codificador estándar)
        self.x00 = DoubleConv(in_channels, c[0], dropout)
        self.x10 = DoubleConv(c[0], c[1], dropout)
        self.x20 = DoubleConv(c[1], c[2], dropout)
        self.x30 = DoubleConv(c[2], c[3], dropout)
        self.x40 = DoubleConv(c[3], c[4], dropout)

        # Nodos anidados: entrada = (#skips del mismo nivel)*c[i] + c[i+1] (upsample)
        self.x01 = DoubleConv(c[0] + c[1], c[0], dropout)
        self.x11 = DoubleConv(c[1] + c[2], c[1], dropout)
        self.x21 = DoubleConv(c[2] + c[3], c[2], dropout)
        self.x31 = DoubleConv(c[3] + c[4], c[3], dropout)

        self.x02 = DoubleConv(c[0] * 2 + c[1], c[0], dropout)
        self.x12 = DoubleConv(c[1] * 2 + c[2], c[1], dropout)
        self.x22 = DoubleConv(c[2] * 2 + c[3], c[2], dropout)

        self.x03 = DoubleConv(c[0] * 3 + c[1], c[0], dropout)
        self.x13 = DoubleConv(c[1] * 3 + c[2], c[1], dropout)

        self.x04 = DoubleConv(c[0] * 4 + c[1], c[0], dropout)

        if deep_supervision:
            self.heads = nn.ModuleList([nn.Conv2d(c[0], out_channels, 1) for _ in range(4)])
        else:
            self.head = nn.Conv2d(c[0], out_channels, 1)

    def _up_to(self, x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[-2:] != ref.shape[-2:]:
            x = nn.functional.interpolate(
                x, size=ref.shape[-2:], mode="bilinear", align_corners=False
            )
        return x

    def forward(self, x):
        x00 = self.x00(x)
        x10 = self.x10(self.pool(x00))
        x01 = self.x01(torch.cat([x00, self._up_to(x10, x00)], 1))

        x20 = self.x20(self.pool(x10))
        x11 = self.x11(torch.cat([x10, self._up_to(x20, x10)], 1))
        x02 = self.x02(torch.cat([x00, x01, self._up_to(x11, x00)], 1))

        x30 = self.x30(self.pool(x20))
        x21 = self.x21(torch.cat([x20, self._up_to(x30, x20)], 1))
        x12 = self.x12(torch.cat([x10, x11, self._up_to(x21, x10)], 1))
        x03 = self.x03(torch.cat([x00, x01, x02, self._up_to(x12, x00)], 1))

        x40 = self.x40(self.pool(x30))
        x31 = self.x31(torch.cat([x30, self._up_to(x40, x30)], 1))
        x22 = self.x22(torch.cat([x20, x21, self._up_to(x31, x20)], 1))
        x13 = self.x13(torch.cat([x10, x11, x12, self._up_to(x22, x10)], 1))
        x04 = self.x04(torch.cat([x00, x01, x02, x03, self._up_to(x13, x00)], 1))

        if self.deep_supervision:
            outs = [h(x) for h, x in zip(self.heads, [x01, x02, x03, x04])]
            return torch.mean(torch.stack(outs), dim=0)
        return self.head(x04)
