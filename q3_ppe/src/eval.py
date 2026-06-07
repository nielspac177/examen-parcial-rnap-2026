"""Evaluación del detector YOLO de EPP (Q3).

Reporta mAP@0.5 y mAP@0.5:0.95 globales y por clase usando Ultralytics, y
guarda el desglose en JSON para el informe.

Uso:
    python -m q3_ppe.src.eval --config q3_ppe/configs/default.yaml --weights <best.pt>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from q3_ppe.src.detector import YOLODetector  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--weights", required=True, help="ruta a best.pt entrenado")
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    det = YOLODetector(args.weights)
    metrics = det.val(cfg["data_yaml"], imgsz=cfg.get("imgsz", 640))

    # Desglose por clase (API de Ultralytics)
    per_class = {}
    try:
        names = det.names
        for i, ap50_95 in enumerate(metrics.box.maps):  # maps: AP@0.5:0.95 por clase
            per_class[names[i]] = float(ap50_95)
    except Exception as e:  # pragma: no cover
        print(f"[Q3] aviso: no se pudo desglosar por clase: {e}")

    report = {
        "mAP50": float(metrics.box.map50),
        "mAP50_95": float(metrics.box.map),
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "per_class_mAP50_95": per_class,
    }
    out = Path(cfg.get("project", "q3_ppe/runs")) / "eval_metrics.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"[Q3] mAP@0.5={report['mAP50']:.4f} | mAP@0.5:0.95={report['mAP50_95']:.4f}")
    print(f"[Q3] desglose por clase: {per_class}")
    print(f"[Q3] reporte: {out}")


if __name__ == "__main__":
    main()
