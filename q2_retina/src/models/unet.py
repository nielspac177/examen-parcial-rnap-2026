"""U-Net implementada desde cero (Ronneberger et al., 2015).

Arquitectura encoder-decoder con conexiones de salto (skip connections). El
codificador reduce la resolución y aumenta los canales captando contexto; el
decodificador la recupera y, gracias a las skips, reintroduce el detalle fino
indispensable para segmentar vasos capilares delgados.

La profundidad (`depth`) y el ancho base (`base_channels`) son configurables
para el estudio de ablación que pide el examen. No se usa ninguna librería de
segmentación de terceros: solo ``torch.nn``.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    """Bloque (Conv 3x3 -> BN -> ReLU) x2, el ladrillo básico de la U-Net."""

    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNet(nn.Module):
    """U-Net binaria configurable.

    Parameters
    ----------
    in_channels: canales de entrada (1 = canal verde, 3 = RGB).
    out_channels: 1 (segmentación binaria, salida en logits).
    base_channels: canales del primer nivel (se duplican al bajar).
    depth: número de niveles de submuestreo del codificador.
    dropout: dropout espacial en cada DoubleConv (regularización).
    """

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
        chs = [base_channels * (2**i) for i in range(depth + 1)]  # p.ej. [32,64,128,256,512]

        # --- Codificador ---
        self.enc_blocks = nn.ModuleList()
        prev = in_channels
        for i in range(depth):
            self.enc_blocks.append(DoubleConv(prev, chs[i], dropout))
            prev = chs[i]
        self.pool = nn.MaxPool2d(2)

        # --- Cuello de botella ---
        self.bottleneck = DoubleConv(chs[depth - 1], chs[depth], dropout)

        # --- Decodificador ---
        self.upconvs = nn.ModuleList()
        self.dec_blocks = nn.ModuleList()
        for i in range(depth, 0, -1):
            self.upconvs.append(
                nn.ConvTranspose2d(chs[i], chs[i - 1], kernel_size=2, stride=2)
            )
            # concat con la skip -> 2*chs[i-1] canales de entrada
            self.dec_blocks.append(DoubleConv(chs[i - 1] * 2, chs[i - 1], dropout))

        self.head = nn.Conv2d(chs[0], out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for enc in self.enc_blocks:
            x = enc(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        for up, dec, skip in zip(self.upconvs, self.dec_blocks, reversed(skips)):
            x = up(x)
            # Ajuste por si las dimensiones no coinciden (entradas no múltiplo de 2^depth)
            if x.shape[-2:] != skip.shape[-2:]:
                x = nn.functional.interpolate(
                    x, size=skip.shape[-2:], mode="bilinear", align_corners=False
                )
            x = torch.cat([skip, x], dim=1)
            x = dec(x)
        return self.head(x)


def build_unet(name: str = "unet", **kwargs) -> nn.Module:
    """Fábrica usada por el entrenador para elegir la variante por configuración."""
    name = name.lower()
    if name == "unet":
        return UNet(**kwargs)
    if name in {"attention_unet", "att_unet"}:
        from .attention_unet import AttentionUNet

        return AttentionUNet(**kwargs)
    if name in {"unetpp", "unet++", "nested_unet"}:
        from .unetpp import UNetPlusPlus

        return UNetPlusPlus(**kwargs)
    raise ValueError(f"Modelo desconocido: {name!r}")
