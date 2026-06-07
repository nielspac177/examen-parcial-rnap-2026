"""Smoke test de Q3 (sin GPU ni Ultralytics): verificador + oclusión.

Ejecuta el verificador de cumplimiento y el análisis de oclusión sobre
detecciones sintéticas, demostrando que el componente propio funciona de
extremo a extremo. Es el target que corre el CI (`make q3-smoke`).
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from q3_ppe.src.compliance import ComplianceConfig, aggregate, check_frame  # noqa: E402
from q3_ppe.src.data import detections_to_boxes, make_synthetic_detections  # noqa: E402
from q3_ppe.src.occlusion import partition_by_occlusion  # noqa: E402


def main():
    frames_dets = make_synthetic_detections(n_frames=8, seed=1)
    cfg = ComplianceConfig(strict=True)

    results = [check_frame(d, cfg) for d in frames_dets]
    summary = aggregate(results)

    print("[Q3] Verificador de cumplimiento (detecciones sintéticas):")
    for i, r in enumerate(results):
        print(f"    frame_{i:03d}: trabajadores={r.n_workers} conformes={r.n_compliant} "
              f"tasa={r.compliance_rate:.2f} marcados={len(r.flagged_boxes)}")
    print(f"[Q3] Resumen secuencia: {summary}")

    boxes = detections_to_boxes(frames_dets)
    groups = partition_by_occlusion(boxes)
    print("[Q3] Partición por oclusión estimada:")
    for lvl, names in groups.items():
        print(f"    {lvl:6s}: {len(names)} fotogramas")

    assert 0.0 <= summary["overall_compliance_rate"] <= 1.0
    print("[Q3] smoke OK")


if __name__ == "__main__":
    main()
