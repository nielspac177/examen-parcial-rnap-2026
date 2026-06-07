"""Carga de datos para clasificación de textura de llantas (Q1).

El dataset *Tire Texture Image Recognition* (Kaggle) organiza las imágenes en
carpetas por clase (p. ej. ``normal/`` y ``cracked/``). Se usa el formato
``ImageFolder`` estándar. Además se incluye un generador **sintético** de
texturas para los smoke tests / CI sin descargas.

Funcionalidad relevante para el examen:
* split estratificado reproducible,
* control del **desbalance de clases** (pesos de muestreo / pesos de pérdida),
* augmentations orientadas a textura.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, WeightedRandomSampler

try:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2

    _HAS_ALB = True
except Exception:  # pragma: no cover
    _HAS_ALB = False


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")


@dataclass
class Item:
    path: Optional[str]
    label: int
    array: Optional[np.ndarray] = None  # usado por el dataset sintético


def discover_imagefolder(root: str, class_map: Optional[dict] = None) -> Tuple[List[Item], List[str]]:
    """Recorre ``root/<clase>/*.jpg`` y devuelve items + nombres de clase.

    ``class_map`` permite forzar qué carpetas son 0/1 (p. ej.
    ``{"normal": 0, "cracked": 1}``). Si es None se ordenan alfabéticamente.
    """
    classes = sorted(
        d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))
    )
    if class_map is None:
        class_map = {c: i for i, c in enumerate(classes)}
    items: List[Item] = []
    for c in classes:
        label = class_map[c]
        cdir = os.path.join(root, c)
        for fn in sorted(os.listdir(cdir)):
            if fn.lower().endswith(IMG_EXTS):
                items.append(Item(path=os.path.join(cdir, fn), label=label))
    names = [c for c, _ in sorted(class_map.items(), key=lambda kv: kv[1])]
    return items, names


def make_synthetic(n_per_class: int = 20, size: int = 64, imbalance: float = 1.0, seed: int = 0):
    """Texturas sintéticas: clase 0 = lisa, clase 1 = con "grietas" (líneas).

    ``imbalance`` reduce la clase positiva (1) para simular desbalance.
    """
    rng = np.random.default_rng(seed)
    items: List[Item] = []
    counts = {0: n_per_class, 1: max(1, int(n_per_class * imbalance))}
    for label, n in counts.items():
        for _ in range(n):
            base = rng.uniform(0.3, 0.6)
            img = np.clip(base + rng.normal(0, 0.05, (size, size, 3)), 0, 1)
            if label == 1:  # añadir "grietas": segmentos oscuros
                for _ in range(rng.integers(3, 8)):
                    x, y = rng.integers(0, size, 2)
                    ang = rng.uniform(0, np.pi)
                    for t in range(rng.integers(10, 25)):
                        xx = int(np.clip(x + np.cos(ang) * t, 0, size - 1))
                        yy = int(np.clip(y + np.sin(ang) * t, 0, size - 1))
                        img[yy, xx] *= 0.3
            items.append(Item(path=None, label=int(label), array=(img * 255).astype(np.uint8)))
    return items


def stratified_split(items: List[Item], val_frac=0.15, test_frac=0.15, seed=42):
    """Split estratificado por clase, reproducible."""
    rng = np.random.default_rng(seed)
    by_class = {}
    for it in items:
        by_class.setdefault(it.label, []).append(it)
    train, val, test = [], [], []
    for label, group in by_class.items():
        idx = rng.permutation(len(group))
        n = len(group)
        n_test = int(round(n * test_frac))
        n_val = int(round(n * val_frac))
        for j, i in enumerate(idx):
            if j < n_test:
                test.append(group[i])
            elif j < n_test + n_val:
                val.append(group[i])
            else:
                train.append(group[i])
    return train, val, test


def _alb_pipeline(size: int, train: bool):
    if train:
        return A.Compose([
            A.Resize(size, size),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.RandomBrightnessContrast(0.2, 0.2, p=0.5),
            A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=20, p=0.5),
            A.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ToTensorV2(),
        ])
    return A.Compose([
        A.Resize(size, size),
        A.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ToTensorV2(),
    ])


class TireDataset(Dataset):
    def __init__(self, items: List[Item], size: int = 224, train: bool = False):
        self.items = items
        self.size = size
        self.train = train
        self.tf = _alb_pipeline(size, train) if _HAS_ALB else None

    def __len__(self):
        return len(self.items)

    def _load(self, it: Item) -> np.ndarray:
        if it.array is not None:
            return it.array
        return np.array(Image.open(it.path).convert("RGB"))

    def __getitem__(self, idx):
        it = self.items[idx]
        img = self._load(it)
        if self.tf is not None:
            x = self.tf(image=img)["image"]
        else:  # respaldo sin albumentations
            import cv2

            img = cv2.resize(img, (self.size, self.size)).astype(np.float32) / 255.0
            img = (img - np.array(IMAGENET_MEAN)) / np.array(IMAGENET_STD)
            x = torch.from_numpy(img.transpose(2, 0, 1)).float()
        return x, torch.tensor(it.label, dtype=torch.float32)


def class_counts(items: List[Item]) -> dict:
    counts = {}
    for it in items:
        counts[it.label] = counts.get(it.label, 0) + 1
    return counts


def make_weighted_sampler(items: List[Item]) -> WeightedRandomSampler:
    """Sampler que sobremuestrea la clase minoritaria (mitigación de desbalance)."""
    counts = class_counts(items)
    weights = [1.0 / counts[it.label] for it in items]
    return WeightedRandomSampler(weights, num_samples=len(items), replacement=True)


def pos_weight_from(items: List[Item]) -> float:
    """``pos_weight`` para BCE = N_negativos / N_positivos."""
    counts = class_counts(items)
    n_pos = counts.get(1, 1)
    n_neg = counts.get(0, 1)
    return n_neg / max(n_pos, 1)
