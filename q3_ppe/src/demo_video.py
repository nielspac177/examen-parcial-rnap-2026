"""Demostración del verificador de cumplimiento sobre imágenes o video (Q3).

Corre el detector YOLO sobre cada fotograma, pasa las detecciones al verificador
de cumplimiento y dibuja: cajas verdes para trabajadores conformes, rojas para
no conformes, y la tasa de cumplimiento del fotograma. Produce imágenes
anotadas y/o un video de salida (entregable: demo sobre obras no vistas).

Uso:
    python -m q3_ppe.src.demo_video --weights best.pt --source carpeta_o_video.mp4 --out q3_ppe/runs/demo
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from q3_ppe.src.compliance import ComplianceConfig, check_frame  # noqa: E402
from q3_ppe.src.detector import YOLODetector  # noqa: E402

GREEN = (0, 200, 0)
RED = (0, 0, 255)


def annotate(frame, result):
    for w in result.workers:
        x1, y1, x2, y2 = [int(v) for v in w.person_box]
        color = GREEN if w.compliant else RED
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        if not w.compliant:
            cv2.putText(frame, ",".join(w.reasons), (x1, max(0, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, RED, 2)
    txt = f"Cumplimiento: {result.compliance_rate*100:.0f}%  ({result.n_compliant}/{result.n_workers})"
    cv2.putText(frame, txt, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    return frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--source", required=True, help="carpeta de imágenes o archivo de video")
    ap.add_argument("--out", default="q3_ppe/runs/demo")
    ap.add_argument("--conf", type=float, default=0.25)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    det = YOLODetector(args.weights)
    cfg = ComplianceConfig(conf_threshold=args.conf)

    if os.path.isdir(args.source):
        paths = sorted(
            p for ext in ("jpg", "jpeg", "png") for p in glob.glob(os.path.join(args.source, f"*.{ext}"))
        )
        for p in paths:
            img = cv2.imread(p)
            dets = det.predict_frame(img, conf=args.conf)
            res = check_frame(dets, cfg)
            cv2.imwrite(os.path.join(args.out, os.path.basename(p)), annotate(img, res))
        print(f"[Q3] {len(paths)} imágenes anotadas en {args.out}")
    else:
        cap = cv2.VideoCapture(args.source)
        fps = cap.get(cv2.CAP_PROP_FPS) or 20
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(os.path.join(args.out, "demo.mp4"),
                                 cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        n = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            dets = det.predict_frame(frame, conf=args.conf)
            writer.write(annotate(frame, check_frame(dets, cfg)))
            n += 1
        cap.release(); writer.release()
        print(f"[Q3] video anotado ({n} fotogramas) en {args.out}/demo.mp4")


if __name__ == "__main__":
    main()
