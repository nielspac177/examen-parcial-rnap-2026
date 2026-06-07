"""Smoke tests de Q3: verificador de cumplimiento y análisis de oclusión."""

from q3_ppe.src.compliance import ComplianceConfig, Detection, aggregate, check_frame
from q3_ppe.src.occlusion import occlusion_level, occlusion_score, partition_by_occlusion


def _worker(x=0, helmet=True, vest=True):
    dets = [Detection("person", 0.9, (x, 0, x + 80, 200))]
    if helmet:
        dets.append(Detection("helmet", 0.8, (x + 20, 5, x + 60, 45)))
    if vest:
        dets.append(Detection("vest", 0.8, (x + 10, 70, x + 70, 150)))
    return dets


def test_compliant_worker():
    res = check_frame(_worker(helmet=True, vest=True))
    assert res.n_workers == 1
    assert res.n_compliant == 1
    assert res.compliance_rate == 1.0
    assert len(res.flagged_boxes) == 0


def test_non_compliant_missing_helmet():
    res = check_frame(_worker(helmet=False, vest=True))
    assert res.n_compliant == 0
    assert "sin casco" in res.workers[0].reasons
    assert len(res.flagged_boxes) == 1


def test_explicit_violation_class():
    dets = [
        Detection("person", 0.9, (0, 0, 80, 200)),
        Detection("head", 0.8, (20, 5, 60, 45)),  # cabeza sin casco
        Detection("vest", 0.8, (10, 70, 70, 150)),
    ]
    res = check_frame(dets, ComplianceConfig(strict=True))
    assert res.n_compliant == 0


def test_aggregate():
    frames = [check_frame(_worker(helmet=True)), check_frame(_worker(helmet=False))]
    agg = aggregate(frames)
    assert agg["total_workers"] == 2
    assert agg["total_compliant"] == 1
    assert abs(agg["overall_compliance_rate"] - 0.5) < 1e-6


def test_occlusion_score_and_levels():
    assert occlusion_score([(0, 0, 10, 10)]) == 0.0
    s = occlusion_score([(0, 0, 10, 10), (0, 0, 10, 10)])
    assert s > 0.9
    assert occlusion_level(0.0) == "bajo"
    assert occlusion_level(0.5) == "alto"


def test_partition():
    boxes = {"a": [(0, 0, 10, 10)], "b": [(0, 0, 10, 10), (1, 1, 11, 11)]}
    groups = partition_by_occlusion(boxes)
    assert sum(len(v) for v in groups.values()) == 2
