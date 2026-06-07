"""Smoke tests de Q1: modelos, datos y Grad-CAM corren en CPU sin descargas."""

import numpy as np
import torch

from common.gradcam import GradCAM
from common.metrics import classification_metrics, confusion_matrix
from q1_tire.src.data import make_synthetic, make_weighted_sampler, pos_weight_from, stratified_split
from q1_tire.src.models.scratch_cnn import ScratchCNN
from q1_tire.src.models.transfer import build_classifier


def test_synthetic_and_split():
    items = make_synthetic(n_per_class=10, size=48, imbalance=0.5)
    tr, va, te = stratified_split(items, 0.2, 0.2, seed=0)
    assert len(tr) + len(va) + len(te) == len(items)
    assert pos_weight_from(items) > 1.0  # más negativos que positivos


def test_scratch_forward_and_gradcam():
    model = ScratchCNN(in_channels=3, num_outputs=1, widths=(8, 16, 32))
    x = torch.randn(2, 3, 48, 48)
    out = model(x)
    assert out.shape == (2, 1)
    cam = GradCAM(model, model.gradcam_target)
    heat = cam(x[:1])
    cam.remove()
    assert heat.shape == (48, 48)
    assert 0.0 <= heat.min() <= heat.max() <= 1.0001


def test_transfer_builds():
    cfg = {"model": "resnet50", "pretrained": False, "freeze_backbone": True, "dropout": 0.3}
    model = build_classifier(cfg)
    out = model(torch.randn(1, 3, 64, 64))
    assert out.shape == (1, 1)
    assert hasattr(model, "gradcam_target")


def test_metrics():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.4, 0.6, 0.9])
    m = classification_metrics(y, p)
    assert 0 <= m.f1 <= 1
    cm = confusion_matrix(y, (p >= 0.5).astype(int))
    assert cm.sum() == 4


def test_weighted_sampler_len():
    items = make_synthetic(n_per_class=8, size=32, imbalance=0.25)
    sampler = make_weighted_sampler(items)
    assert len(list(sampler)) == len(items)
