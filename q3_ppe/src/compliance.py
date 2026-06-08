"""Verificador de cumplimiento de EPP basado en reglas (componente propio de Q3).

Este es el módulo central implementado desde cero que pide el examen: recibe las
detecciones por fotograma de un detector (YOLO) y decide, por **reglas
geométricas**, si cada trabajador cumple con su Equipo de Protección Personal
(casco y chaleco). Devuelve la tasa de cumplimiento por fotograma y marca los
bounding boxes no conformes.

Lógica de asociación:
* Cada "persona" (o "cabeza") es un trabajador candidato.
* Un casco se asocia a un trabajador si su caja se solapa con la **región
  superior** de la persona (donde está la cabeza).
* Un chaleco se asocia si se solapa con la **región del torso**.
* Si el dataset trae clases explícitas de violación ("sin-casco", "head"), se
  usan como evidencia directa de no conformidad.

El diseño es deliberadamente conservador respecto a los **falsos negativos**
(no detectar una violación): ante ambigüedad, ver `strict` en la configuración.
Las implicaciones éticas de esta elección se discuten en `ethics.md`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple


@dataclass
class Detection:
    cls_name: str
    conf: float
    box: Tuple[float, float, float, float]  # x1,y1,x2,y2


@dataclass
class ComplianceConfig:
    person_classes: Sequence[str] = ("person", "worker")
    helmet_classes: Sequence[str] = ("helmet", "hardhat", "hat", "casco")
    vest_classes: Sequence[str] = ("vest", "safety-vest", "chaleco")
    # Clases que evidencian violación directamente (p. ej. "head" = sin casco).
    no_helmet_classes: Sequence[str] = ("no-helmet", "head", "no-hardhat", "sin-casco")
    no_vest_classes: Sequence[str] = ("no-vest", "sin-chaleco")
    required_ppe: Sequence[str] = ("helmet", "vest")
    conf_threshold: float = 0.25
    iou_assoc: float = 0.05  # solape mínimo para asociar EPP a un trabajador
    strict: bool = True  # si True, falta de evidencia de EPP => no conforme


@dataclass
class WorkerStatus:
    person_box: Tuple[float, float, float, float]
    has_helmet: bool
    has_vest: bool
    compliant: bool
    reasons: List[str] = field(default_factory=list)


@dataclass
class FrameResult:
    workers: List[WorkerStatus]
    compliance_rate: float
    n_workers: int
    n_compliant: int
    flagged_boxes: List[Tuple[float, float, float, float]]


def _iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _overlap_frac(inner, outer) -> float:
    """Fracción del área de ``inner`` contenida en ``outer`` (asociación EPP→persona)."""
    ix1, iy1 = max(inner[0], outer[0]), max(inner[1], outer[1])
    ix2, iy2 = min(inner[2], outer[2]), min(inner[3], outer[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_inner = max(1e-6, (inner[2] - inner[0]) * (inner[3] - inner[1]))
    return inter / area_inner


def _region(box, part: str):
    """Devuelve la sub-región (cabeza/torso) de una caja de persona."""
    x1, y1, x2, y2 = box
    h = y2 - y1
    if part == "head":
        return (x1, y1, x2, y1 + 0.4 * h)
    if part == "torso":
        return (x1, y1 + 0.25 * h, x2, y1 + 0.75 * h)
    return box


def check_frame(detections: List[Detection], cfg: Optional[ComplianceConfig] = None) -> FrameResult:
    """Evalúa el cumplimiento de EPP de un fotograma a partir de sus detecciones."""
    cfg = cfg or ComplianceConfig()
    dets = [d for d in detections if d.conf >= cfg.conf_threshold]

    def in_set(name, group):
        return name.lower() in {g.lower() for g in group}

    persons = [d for d in dets if in_set(d.cls_name, cfg.person_classes)]
    helmets = [d for d in dets if in_set(d.cls_name, cfg.helmet_classes)]
    vests = [d for d in dets if in_set(d.cls_name, cfg.vest_classes)]
    no_helmets = [d for d in dets if in_set(d.cls_name, cfg.no_helmet_classes)]
    no_vests = [d for d in dets if in_set(d.cls_name, cfg.no_vest_classes)]

    workers: List[WorkerStatus] = []
    flagged: List[Tuple[float, float, float, float]] = []

    def _ppe_ok(has_positive: bool, explicit_negative: bool) -> bool:
        """Decide si un EPP está presente según la evidencia y el modo strict.

        - evidencia explícita de violación -> no cumple.
        - detección positiva del EPP        -> cumple.
        - sin evidencia: strict=True => no cumple (conservador, prioriza FN bajos);
                         strict=False => beneficio de la duda (cumple).
        """
        if explicit_negative:
            return False
        if has_positive:
            return True
        return not cfg.strict

    # Trabajadores a partir de las cajas de persona.
    worker_boxes = [p.box for p in persons]
    for p in persons:
        head = _region(p.box, "head")
        torso = _region(p.box, "torso")
        has_helmet = any(_overlap_frac(h.box, head) >= cfg.iou_assoc for h in helmets)
        has_vest = any(_overlap_frac(v.box, torso) >= cfg.iou_assoc for v in vests)
        explicit_no_helmet = any(_iou(nh.box, p.box) >= cfg.iou_assoc for nh in no_helmets)
        explicit_no_vest = any(_iou(nv.box, p.box) >= cfg.iou_assoc for nv in no_vests)

        helmet_ok = _ppe_ok(has_helmet, explicit_no_helmet)
        vest_ok = _ppe_ok(has_vest, explicit_no_vest)
        reasons = []
        if "helmet" in cfg.required_ppe and not helmet_ok:
            reasons.append("sin casco")
        if "vest" in cfg.required_ppe and not vest_ok:
            reasons.append("sin chaleco")
        compliant = len(reasons) == 0
        if not compliant:
            flagged.append(p.box)
        workers.append(WorkerStatus(p.box, helmet_ok, vest_ok, compliant, reasons))

    # Cabezas "sin casco" que NO se solapan con ninguna persona detectada se
    # cuentan como trabajadores descubiertos (datasets sin clase 'person').
    for nh in no_helmets:
        if all(_iou(nh.box, wb) < cfg.iou_assoc for wb in worker_boxes):
            reasons = ["sin casco"]
            flagged.append(nh.box)
            workers.append(WorkerStatus(nh.box, False, not cfg.strict, len(reasons) == 0, reasons))

    n = len(workers)
    n_ok = sum(w.compliant for w in workers)
    rate = (n_ok / n) if n else 1.0
    return FrameResult(workers, rate, n, n_ok, flagged)


def aggregate(frames: List[FrameResult]) -> Dict[str, float]:
    """Resumen sobre una secuencia de fotogramas (para un clip de video)."""
    total = sum(f.n_workers for f in frames)
    ok = sum(f.n_compliant for f in frames)
    # El promedio por fotograma excluye los fotogramas sin trabajadores para no
    # inflar la métrica con 1.0 "gratuitos".
    nonempty = [f for f in frames if f.n_workers > 0]
    return {
        "frames": len(frames),
        "total_workers": total,
        "total_compliant": ok,
        "overall_compliance_rate": (ok / total) if total else 1.0,
        "mean_frame_rate": (sum(f.compliance_rate for f in nonempty) / len(nonempty)) if nonempty else 1.0,
    }
