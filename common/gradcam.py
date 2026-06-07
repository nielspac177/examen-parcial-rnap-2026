"""Implementación propia de Grad-CAM (Selvaraju et al., 2017).

El examen exige interpretabilidad mediante Grad-CAM "o una técnica equivalente"
y prohíbe copiar código de terceros, por lo que aquí se implementa desde cero
usando *forward* y *backward hooks* de PyTorch. La idea es simple:

1. Se registra un hook que captura las activaciones ``A`` de una capa
   convolucional objetivo durante el forward.
2. Otro hook captura los gradientes ``dY/dA`` durante el backward de la clase
   de interés.
3. Los pesos de importancia son el promedio espacial de los gradientes
   ``alpha_k = GAP(dY/dA_k)``; el mapa es ``ReLU(sum_k alpha_k * A_k)``.

Funciona con cualquier ``nn.Module`` (CNN propia o ResNet/EfficientNet).
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F


class GradCAM:
    """Genera mapas de activación de clase para una capa convolucional."""

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.target_layer = target_layer
        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None
        self._fwd = target_layer.register_forward_hook(self._save_activation)
        # full_backward_hook captura el gradiente respecto a la salida de la capa
        self._bwd = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inp, out):
        self._activations = out.detach()

    def _save_gradient(self, module, grad_in, grad_out):
        self._gradients = grad_out[0].detach()

    def remove(self) -> None:
        """Elimina los hooks (llamar al terminar para no fugar memoria)."""
        self._fwd.remove()
        self._bwd.remove()

    def __enter__(self) -> "GradCAM":
        return self

    def __exit__(self, *exc) -> None:
        self.remove()

    @torch.enable_grad()
    def __call__(
        self, x: torch.Tensor, class_idx: Optional[int] = None
    ) -> np.ndarray:
        """Devuelve el mapa Grad-CAM normalizado [0,1] del tamaño de la entrada.

        ``x`` debe ser un único ejemplo con forma ``(1, C, H, W)``.
        Si ``class_idx`` es ``None`` se usa la clase de mayor logit.
        """
        self.model.eval()
        x = x.requires_grad_(True)
        logits = self.model(x)
        if logits.ndim == 1:
            logits = logits.unsqueeze(0)

        # Soporta salida de 1 logit (sigmoide) o de C logits (softmax).
        if logits.shape[1] == 1:
            score = logits[:, 0].sum()
        else:
            if class_idx is None:
                class_idx = int(logits.argmax(dim=1).item())
            score = logits[:, class_idx].sum()

        self.model.zero_grad(set_to_none=True)
        score.backward(retain_graph=False)

        # alpha_k = promedio espacial del gradiente
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)  # (1,K,1,1)
        cam = (weights * self._activations).sum(dim=1, keepdim=True)  # (1,1,h,w)
        cam = F.relu(cam)
        cam = F.interpolate(
            cam, size=x.shape[2:], mode="bilinear", align_corners=False
        )
        cam = cam[0, 0]
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam.detach().cpu().numpy()
