"""Smoke tests de Q2: verifican que cada pieza corre en CPU sin descargas."""

import numpy as np
import torch

from q2_retina.src.data import RetinaFullDataset, RetinaPatchDataset, make_synthetic
from q2_retina.src.engine import evaluate_samples
from q2_retina.src.losses import build_loss
from q2_retina.src.models.unet import build_unet


def test_synthetic_shapes():
    s = make_synthetic(n=3, size=64)
    assert len(s) == 3
    assert s[0].image.shape == (64, 64)
    assert set(np.unique(s[0].mask)).issubset({0, 1})


def test_models_forward():
    x = torch.randn(2, 1, 64, 64)
    for name in ["unet", "attention_unet", "unetpp"]:
        model = build_unet(name, in_channels=1, out_channels=1, base_channels=8, depth=3)
        out = model(x)
        assert out.shape == (2, 1, 64, 64), name


def test_losses_finite():
    logits = torch.randn(2, 1, 32, 32)
    target = (torch.rand(2, 1, 32, 32) > 0.5).float()
    for name in ["bce", "dice", "focal", "tversky", "combo"]:
        loss = build_loss(name)(logits, target)
        assert torch.isfinite(loss), name
        assert loss.item() >= 0


def test_eval_runs():
    samples = make_synthetic(n=2, size=64)
    model = build_unet("unet", in_channels=1, out_channels=1, base_channels=8, depth=3)
    ds = RetinaFullDataset(samples, pad_to=8)
    metrics = evaluate_samples(model, ds, torch.device("cpu"))
    for key in ["dice", "iou", "sensitivity", "specificity", "auc_roc"]:
        assert key in metrics


def test_patch_dataset_item():
    samples = make_synthetic(n=2, size=64)
    ds = RetinaPatchDataset(samples, patch=48, patches_per_epoch=4)
    x, y = ds[0]
    assert x.shape == (1, 48, 48)
    assert y.shape == (1, 48, 48)
