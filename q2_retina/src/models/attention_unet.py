"""Attention U-Net (Oktay et al., 2018), implementada desde cero.

Añade *attention gates* en las conexiones de salto: antes de concatenar la skip
del codificador, una compuerta aprende a resaltar las regiones relevantes
(vasos) y atenuar el fondo, usando como contexto la señal del decodificador.
Esto suele ayudar con estructuras finas y dispersas como los capilares.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .unet import DoubleConv


class AttentionGate(nn.Module):
    """Compuerta de atención aditiva (additive attention) de Oktay et al.

    Recibe la skip ``x`` (del codificador) y la señal de compuerta ``g`` (del
    decodificador, más profunda y semántica) y devuelve ``x`` reescalada por un
    mapa de atención en [0,1].
    """

    def __init__(self, f_g: int, f_l: int, f_int: int):
        super().__init__()
        self.w_g = nn.Sequential(
            nn.Conv2d(f_g, f_int, kernel_size=1, bias=True), nn.BatchNorm2d(f_int)
        )
        self.w_x = nn.Sequential(
            nn.Conv2d(f_l, f_int, kernel_size=1, bias=True), nn.BatchNorm2d(f_int)
        )
        self.psi = nn.Sequential(
            nn.Conv2d(f_int, 1, kernel_size=1, bias=True), nn.BatchNorm2d(1), nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        if g.shape[-2:] != x.shape[-2:]:
            g = nn.functional.interpolate(
                g, size=x.shape[-2:], mode="bilinear", align_corners=False
            )
        attn = self.psi(self.relu(self.w_g(g) + self.w_x(x)))
        return x * attn


class AttentionUNet(nn.Module):
    """U-Net con compuertas de atención en las skips."""

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 32,
        depth: int = 4,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.depth = depth
        chs = [base_channels * (2**i) for i in range(depth + 1)]

        self.enc_blocks = nn.ModuleList()
        prev = in_channels
        for i in range(depth):
            self.enc_blocks.append(DoubleConv(prev, chs[i], dropout))
            prev = chs[i]
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(chs[depth - 1], chs[depth], dropout)

        self.upconvs = nn.ModuleList()
        self.gates = nn.ModuleList()
        self.dec_blocks = nn.ModuleList()
        for i in range(depth, 0, -1):
            self.upconvs.append(nn.ConvTranspose2d(chs[i], chs[i - 1], 2, stride=2))
            self.gates.append(AttentionGate(chs[i - 1], chs[i - 1], chs[i - 1] // 2))
            self.dec_blocks.append(DoubleConv(chs[i - 1] * 2, chs[i - 1], dropout))

        self.head = nn.Conv2d(chs[0], out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for enc in self.enc_blocks:
            x = enc(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        for up, gate, dec, skip in zip(
            self.upconvs, self.gates, self.dec_blocks, reversed(skips)
        ):
            x = up(x)
            if x.shape[-2:] != skip.shape[-2:]:
                x = nn.functional.interpolate(
                    x, size=skip.shape[-2:], mode="bilinear", align_corners=False
                )
            skip = gate(x, skip)  # atención antes de concatenar
            x = torch.cat([skip, x], dim=1)
            x = dec(x)
        return self.head(x)
