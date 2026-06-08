"""Carga de datos para segmentación de vasos retinianos.

Soporta los tres datasets del examen con una interfaz común y, además, un
generador **sintético** para los smoke tests / CI (no requiere descargas).

Estrategia:
* Entrenamiento por **parches** aleatorios (data augmentation con albumentations).
  Los parches multiplican los datos efectivos a partir de pocas imágenes
  (DRIVE/STARE tienen ~20-40), lo habitual en este dominio.
* Evaluación sobre la **imagen completa** (con padding a múltiplo de 2^depth),
  aplicando la máscara del FOV como es estándar en los benchmarks.

Cada imagen se preprocesa a 1 canal (verde + CLAHE opcional), que es la entrada
con mayor contraste vaso/fondo.
"""

from __future__ import annotations

import glob
import os
from dataclasses import dataclass
from typing import List, Optional, Tuple

import albumentations as A
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .preprocess import estimate_fov_mask, preprocess_fundus


@dataclass
class Sample:
    """Una imagen de fundus con su máscara de vasos y FOV (todo HxW)."""

    image: np.ndarray  # float32 HxW en [0,1] (canal preprocesado)
    mask: np.ndarray  # uint8 HxW en {0,1}
    fov: np.ndarray  # uint8 HxW en {0,1}
    name: str


# --------------------------------------------------------------------------- #
# Lectores por dataset
# --------------------------------------------------------------------------- #
def _read_image(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _read_mask(path: str) -> np.ndarray:
    # OpenCV no lee GIF (DRIVE entrega 1st_manual/ y mask/ como .gif), así que
    # usamos PIL, que soporta GIF, PPM, PNG y TIF de forma uniforme.
    m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if m is None:
        from PIL import Image

        m = np.array(Image.open(path).convert("L"))
    return (m > 127).astype(np.uint8)


def load_stare(root: str, annotator: str = "ah", use_clahe: bool = True) -> List[Sample]:
    """STARE: imágenes en stare-images/, máscaras en labels-{ah,vk}/."""
    img_dir = os.path.join(root, "stare-images")
    lab_dir = os.path.join(root, f"labels-{annotator}")
    samples = []
    for img_path in sorted(glob.glob(os.path.join(img_dir, "*.ppm"))):
        stem = os.path.splitext(os.path.basename(img_path))[0]  # im0001
        lab_path = os.path.join(lab_dir, f"{stem}.{annotator}.ppm")
        if not os.path.exists(lab_path):
            continue
        rgb = _read_image(img_path)
        samples.append(
            Sample(
                image=preprocess_fundus(rgb, use_clahe=use_clahe),
                mask=_read_mask(lab_path),
                fov=estimate_fov_mask(rgb),
                name=stem,
            )
        )
    return samples


def load_drive(root: str, split: str = "training", use_clahe: bool = True) -> List[Sample]:
    """DRIVE: estructura oficial training|test con images/, 1st_manual/, mask/."""
    base = os.path.join(root, split)
    img_dir = os.path.join(base, "images")
    man_dir = os.path.join(base, "1st_manual")
    fov_dir = os.path.join(base, "mask")
    samples = []
    for img_path in sorted(glob.glob(os.path.join(img_dir, "*.tif"))):
        stem = os.path.basename(img_path).split("_")[0]  # p.ej. 21
        man = glob.glob(os.path.join(man_dir, f"{stem}_*.gif"))
        fov = glob.glob(os.path.join(fov_dir, f"{stem}_*.gif"))
        if not man:
            continue
        rgb = _read_image(img_path)
        fov_mask = _read_mask(fov[0]) if fov else estimate_fov_mask(rgb)
        samples.append(
            Sample(
                image=preprocess_fundus(rgb, use_clahe=use_clahe),
                mask=_read_mask(man[0]),
                fov=fov_mask,
                name=stem,
            )
        )
    return samples


def load_chase(root: str, use_clahe: bool = True) -> List[Sample]:
    """CHASE_DB1: Image_##L.jpg + Image_##L_1stHO.png (anotador 1)."""
    samples = []
    for img_path in sorted(glob.glob(os.path.join(root, "*.jpg"))):
        stem = os.path.splitext(os.path.basename(img_path))[0]  # Image_01L
        man = os.path.join(root, f"{stem}_1stHO.png")
        if not os.path.exists(man):
            continue
        rgb = _read_image(img_path)
        samples.append(
            Sample(
                image=preprocess_fundus(rgb, use_clahe=use_clahe),
                mask=_read_mask(man),
                fov=estimate_fov_mask(rgb),
                name=stem,
            )
        )
    return samples


def make_synthetic(n: int = 6, size: int = 128, seed: int = 0) -> List[Sample]:
    """Genera muestras sintéticas tipo-fundus para smoke tests (sin descargas).

    Dibuja "vasos" como curvas ramificadas brillantes sobre un fondo oscuro
    dentro de un FOV circular. No pretende ser realista: solo ejercita el
    pipeline completo (datos -> modelo -> pérdida -> métricas) en CPU.
    """
    rng = np.random.default_rng(seed)
    samples = []
    yy, xx = np.mgrid[0:size, 0:size]
    fov = ((xx - size / 2) ** 2 + (yy - size / 2) ** 2) < (size / 2 - 2) ** 2
    fov = fov.astype(np.uint8)
    for i in range(n):
        mask = np.zeros((size, size), np.uint8)
        for _ in range(rng.integers(4, 8)):
            x, y = rng.integers(10, size - 10, size=2)
            ang = rng.uniform(0, 2 * np.pi)
            for _ in range(rng.integers(20, 40)):
                ang += rng.normal(0, 0.3)
                x = int(np.clip(x + np.cos(ang) * 2, 0, size - 1))
                y = int(np.clip(y + np.sin(ang) * 2, 0, size - 1))
                cv2.circle(mask, (x, y), rng.integers(1, 2), 1, -1)
        mask = (mask & fov).astype(np.uint8)
        img = 0.15 + 0.5 * mask.astype(np.float32)
        img += rng.normal(0, 0.05, (size, size)).astype(np.float32)
        img = np.clip(img * fov, 0, 1)
        samples.append(Sample(img, mask, fov, name=f"syn{i:02d}"))
    return samples


# --------------------------------------------------------------------------- #
# Datasets de PyTorch
# --------------------------------------------------------------------------- #
def _train_aug(patch: int) -> A.Compose:
    return A.Compose(
        [
            A.RandomCrop(patch, patch),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.RandomBrightnessContrast(0.1, 0.1, p=0.3),
        ]
    )


class RetinaPatchDataset(Dataset):
    """Parches aleatorios para entrenamiento."""

    def __init__(self, samples: List[Sample], patch: int = 96, patches_per_epoch: int = 800,
                 seed: int = 42):
        self.samples = samples
        self.patch = patch
        self.length = patches_per_epoch
        self.aug = _train_aug(patch)
        self.seed = seed

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        # Usa el RNG global de numpy, que `seed_worker` re-siembra por worker a
        # partir de la semilla de torch -> reproducible y distinto en cada worker.
        s = self.samples[np.random.randint(len(self.samples))]
        # Pad si la imagen es menor que el parche (caso sintético pequeño).
        img, mask = s.image, s.mask
        if img.shape[0] < self.patch or img.shape[1] < self.patch:
            ph = max(self.patch - img.shape[0], 0)
            pw = max(self.patch - img.shape[1], 0)
            img = np.pad(img, ((0, ph), (0, pw)))
            mask = np.pad(mask, ((0, ph), (0, pw)))
        out = self.aug(image=img, mask=mask)
        x = torch.from_numpy(out["image"]).unsqueeze(0).float()
        y = torch.from_numpy(out["mask"]).unsqueeze(0).float()
        return x, y


class RetinaFullDataset(Dataset):
    """Imágenes completas (con padding a múltiplo de ``pad_to``) para evaluación."""

    def __init__(self, samples: List[Sample], pad_to: int = 16):
        self.samples = samples
        self.pad_to = pad_to

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        h, w = s.image.shape
        ph = (self.pad_to - h % self.pad_to) % self.pad_to
        pw = (self.pad_to - w % self.pad_to) % self.pad_to
        img = np.pad(s.image, ((0, ph), (0, pw)))
        x = torch.from_numpy(img).unsqueeze(0).float()
        meta = {"h": h, "w": w, "name": s.name}
        return x, torch.from_numpy(s.mask).long(), torch.from_numpy(s.fov).long(), meta


# --------------------------------------------------------------------------- #
# Fábrica gobernada por configuración
# --------------------------------------------------------------------------- #
def build_samples(cfg: dict) -> List[Sample]:
    """Devuelve la lista de muestras según ``cfg['dataset']``."""
    name = cfg["dataset"].lower()
    use_clahe = cfg.get("use_clahe", True)
    if name == "synthetic":
        return make_synthetic(n=cfg.get("n_synthetic", 6), size=cfg.get("synthetic_size", 128))
    if name == "stare":
        return load_stare(cfg["root"], annotator=cfg.get("annotator", "ah"), use_clahe=use_clahe)
    if name == "drive":
        return load_drive(cfg["root"], split=cfg.get("split", "training"), use_clahe=use_clahe)
    if name == "chase":
        return load_chase(cfg["root"], use_clahe=use_clahe)
    raise ValueError(f"Dataset desconocido: {name!r}")


def split_samples(
    samples: List[Sample], val_frac: float = 0.2, seed: int = 42
) -> Tuple[List[Sample], List[Sample]]:
    """Partición train/val reproducible por barajado fijo."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(samples))
    n_val = max(1, int(round(len(samples) * val_frac)))
    val_idx = set(idx[:n_val].tolist())
    train = [s for i, s in enumerate(samples) if i not in val_idx]
    val = [s for i, s in enumerate(samples) if i in val_idx]
    return train, val
