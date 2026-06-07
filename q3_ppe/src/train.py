"""Entrenamiento del detector YOLO para EPP (Q3).

Lee la configuración (YAML), construye un ``TrainConfig`` con todas las
decisiones de entrenamiento **documentadas** (resolución, mosaico, lr, etc.) y
entrena con Ultralytics. Requiere ``ultralytics`` y un dataset en formato YOLO.

Uso:
    python -m q3_ppe.src.train --config q3_ppe/configs/default.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from q3_ppe.src.detector import TrainConfig, YOLODetector  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    tcfg = TrainConfig(
        data_yaml=cfg["data_yaml"],
        model=cfg.get("model", "yolov8n.pt"),
        epochs=cfg.get("epochs", 50),
        imgsz=cfg.get("imgsz", 640),
        batch=cfg.get("batch", 16),
        mosaic=cfg.get("mosaic", 1.0),
        close_mosaic=cfg.get("close_mosaic", 10),
        lr0=cfg.get("lr0", 0.01),
        patience=cfg.get("patience", 20),
        seed=cfg.get("seed", 42),
        device=cfg.get("device"),
        project=cfg.get("project", "q3_ppe/runs"),
        name=cfg.get("name", "yolo_ppe"),
        extra=cfg.get("extra", {}),
    )
    print(f"[Q3] Entrenando YOLO: modelo={tcfg.model} imgsz={tcfg.imgsz} "
          f"mosaic={tcfg.mosaic} epochs={tcfg.epochs}")
    YOLODetector.train(tcfg)
    print(f"[Q3] Pesos en {tcfg.project}/{tcfg.name}/weights/best.pt")


if __name__ == "__main__":
    main()
