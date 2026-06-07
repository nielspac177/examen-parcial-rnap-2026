"""Envoltura del detector YOLO (Ultralytics) para Q3.

El enunciado recomienda explícitamente usar YOLOv8/YOLOv9, por lo que el
detector se apoya en Ultralytics. La contribución propia de Q3 es el verificador
de cumplimiento (`compliance.py`), el análisis de oclusión (`occlusion.py`) y la
evaluación por clase; esta clase solo encapsula entrenamiento/inferencia con
decisiones de entrenamiento **documentadas y reproducibles**.

``ultralytics`` se importa de forma perezosa para que el resto de Q3 (y el CI)
funcionen sin tenerlo instalado.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from .compliance import Detection


@dataclass
class TrainConfig:
    data_yaml: str                  # ruta al dataset.yaml en formato YOLO
    model: str = "yolov8n.pt"      # backbone preentrenado (n/s/m segun recursos)
    epochs: int = 50
    imgsz: int = 640               # resolución de entrada (entregable: documentar)
    batch: int = 16
    mosaic: float = 1.0            # aumento mosaico (1=on, 0=off) -> ablación
    close_mosaic: int = 10         # desactiva mosaico en las últimas épocas
    lr0: float = 0.01
    patience: int = 20
    seed: int = 42
    device: Optional[str] = None
    project: str = "q3_ppe/runs"
    name: str = "yolo_ppe"
    extra: dict = field(default_factory=dict)


class YOLODetector:
    def __init__(self, weights: str = "yolov8n.pt"):
        from ultralytics import YOLO  # import perezoso

        self.model = YOLO(weights)
        self.names = self.model.names

    @classmethod
    def train(cls, cfg: TrainConfig):
        """Entrena un YOLO con la configuración documentada y devuelve el detector."""
        from ultralytics import YOLO

        model = YOLO(cfg.model)
        model.train(
            data=cfg.data_yaml,
            epochs=cfg.epochs,
            imgsz=cfg.imgsz,
            batch=cfg.batch,
            mosaic=cfg.mosaic,
            close_mosaic=cfg.close_mosaic,
            lr0=cfg.lr0,
            patience=cfg.patience,
            seed=cfg.seed,
            device=cfg.device,
            project=cfg.project,
            name=cfg.name,
            **cfg.extra,
        )
        det = cls.__new__(cls)
        det.model = model
        det.names = model.names
        return det

    def predict_frame(self, image, conf: float = 0.25, imgsz: int = 640) -> List[Detection]:
        """Devuelve las detecciones de un fotograma como lista de ``Detection``."""
        res = self.model.predict(image, conf=conf, imgsz=imgsz, verbose=False)[0]
        dets: List[Detection] = []
        if res.boxes is None:
            return dets
        for b in res.boxes:
            cls_id = int(b.cls.item())
            dets.append(
                Detection(
                    cls_name=self.names[cls_id],
                    conf=float(b.conf.item()),
                    box=tuple(float(v) for v in b.xyxy[0].tolist()),
                )
            )
        return dets

    def val(self, data_yaml: str, imgsz: int = 640):
        """Validación con métricas mAP por clase (delegada a Ultralytics)."""
        return self.model.val(data=data_yaml, imgsz=imgsz, verbose=False)
