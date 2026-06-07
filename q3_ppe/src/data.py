"""Datos para Q3: generador sintético de detecciones y de dataset YOLO.

Dos utilidades:
* ``make_synthetic_detections`` — escenas de trabajadores con/sin EPP para
  probar el verificador de cumplimiento y el análisis de oclusión sin descargas
  ni detector (lo usa el smoke test y el CI).
* ``make_synthetic_yolo_dataset`` — escribe un mini-dataset en formato YOLO
  (imágenes + etiquetas + data.yaml) para verificar el pipeline real de
  entrenamiento de Ultralytics en pocos segundos.
"""

from __future__ import annotations

import os
from typing import Dict, List, Tuple

import numpy as np

from .compliance import Detection

PPE_CLASSES = ["person", "helmet", "vest", "head"]  # 'head' = cabeza sin casco


def make_synthetic_detections(n_frames: int = 8, seed: int = 0) -> List[List[Detection]]:
    """Genera detecciones por fotograma con una mezcla de cumplimiento.

    Cada trabajador tiene una probabilidad de llevar casco y chaleco; algunos
    fotogramas tienen solapamiento (oclusión) entre trabajadores.
    """
    rng = np.random.default_rng(seed)
    frames = []
    for _ in range(n_frames):
        dets: List[Detection] = []
        n_workers = int(rng.integers(1, 4))
        for w in range(n_workers):
            x = rng.uniform(0, 0.6) * 600
            y = rng.uniform(0, 0.3) * 400
            pw, ph = 80, 200
            person = (x, y, x + pw, y + ph)
            dets.append(Detection("person", float(rng.uniform(0.6, 0.95)), person))
            if rng.random() < 0.7:  # casco
                dets.append(Detection("helmet", float(rng.uniform(0.5, 0.9)),
                                      (x + 20, y + 5, x + 60, y + 45)))
            if rng.random() < 0.6:  # chaleco
                dets.append(Detection("vest", float(rng.uniform(0.5, 0.9)),
                                      (x + 10, y + 70, x + 70, y + 150)))
        frames.append(dets)
    return frames


def detections_to_boxes(frames: List[List[Detection]]) -> Dict[str, List[Tuple]]:
    """Convierte fotogramas en {nombre_imagen: [cajas]} para el análisis de oclusión."""
    return {f"frame_{i:03d}": [d.box for d in dets] for i, dets in enumerate(frames)}


# --------------------------------------------------------------------------- #
# Mini dataset YOLO real (para probar el entrenamiento de Ultralytics)
# --------------------------------------------------------------------------- #
def make_synthetic_yolo_dataset(out_dir: str, n_train: int = 8, n_val: int = 4, size: int = 64, seed: int = 0) -> str:
    """Crea un dataset YOLO sintético y devuelve la ruta a su ``data.yaml``."""
    import cv2

    rng = np.random.default_rng(seed)
    classes = ["person", "helmet", "vest"]
    for split, n in [("train", n_train), ("val", n_val)]:
        img_dir = os.path.join(out_dir, "images", split)
        lab_dir = os.path.join(out_dir, "labels", split)
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(lab_dir, exist_ok=True)
        for i in range(n):
            img = (rng.uniform(0.2, 0.4, (size, size, 3)) * 255).astype(np.uint8)
            lines = []
            for _ in range(int(rng.integers(1, 3))):
                cls = int(rng.integers(0, len(classes)))
                cx, cy = rng.uniform(0.3, 0.7, 2)
                bw, bh = rng.uniform(0.2, 0.4, 2)
                color = [(0, 0, 255), (0, 255, 0), (255, 0, 0)][cls]
                x1 = int((cx - bw / 2) * size); y1 = int((cy - bh / 2) * size)
                x2 = int((cx + bw / 2) * size); y2 = int((cy + bh / 2) * size)
                cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)
                lines.append(f"{cls} {cx:.4f} {cy:.4f} {bw:.4f} {bh:.4f}")
            cv2.imwrite(os.path.join(img_dir, f"{split}_{i:03d}.jpg"), img)
            with open(os.path.join(lab_dir, f"{split}_{i:03d}.txt"), "w") as f:
                f.write("\n".join(lines))

    yaml_path = os.path.join(out_dir, "data.yaml")
    with open(yaml_path, "w") as f:
        f.write(
            f"path: {os.path.abspath(out_dir)}\n"
            f"train: images/train\nval: images/val\n"
            f"nc: {len(classes)}\nnames: {classes}\n"
        )
    return yaml_path
