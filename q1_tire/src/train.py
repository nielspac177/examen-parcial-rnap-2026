"""Entrenamiento del clasificador de llantas (Q1).

Soporta la CNN desde cero y los modelos de transfer learning, además de las
estrategias de mitigación de desbalance (sampler ponderado, ``pos_weight`` en
BCE, o focal loss). Gobernado por YAML para reproducibilidad y ablación.

Uso:
    python -m q1_tire.src.train --config q1_tire/configs/default.yaml
    python -m q1_tire.src.train --config q1_tire/configs/smoke.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.device import device_name, get_device  # noqa: E402
from common.metrics import classification_metrics  # noqa: E402
from common.seed import seed_everything, seed_worker  # noqa: E402
from common.viz import plot_curves  # noqa: E402
from q1_tire.src.data import (  # noqa: E402
    TireDataset,
    class_counts,
    discover_imagefolder,
    make_synthetic,
    make_weighted_sampler,
    pos_weight_from,
    stratified_split,
)
from q1_tire.src.models.transfer import build_classifier  # noqa: E402


def load_config(path: str) -> dict:
    import yaml

    with open(path) as f:
        return yaml.safe_load(f)


def build_items(cfg: dict):
    if cfg["dataset"] == "synthetic":
        items = make_synthetic(
            n_per_class=cfg.get("n_per_class", 30),
            size=cfg.get("img_size", 64),
            imbalance=cfg.get("synthetic_imbalance", 1.0),
        )
        names = ["normal", "cracked"]
        return stratified_split(items, cfg.get("val_frac", 0.2), cfg.get("test_frac", 0.2), cfg.get("seed", 42)), names
    items, names = discover_imagefolder(cfg["root"], cfg.get("class_map"))
    return stratified_split(items, cfg.get("val_frac", 0.15), cfg.get("test_frac", 0.15), cfg.get("seed", 42)), names


def focal_bce(logits, target, alpha=0.25, gamma=2.0):
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    p = torch.sigmoid(logits)
    p_t = p * target + (1 - p) * (1 - target)
    alpha_t = alpha * target + (1 - alpha) * (1 - target)
    return (alpha_t * (1 - p_t).pow(gamma) * bce).mean()


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    probs, labels = [], []
    for x, y in loader:
        x = x.to(device)
        logit = model(x).squeeze(1)
        probs.append(torch.sigmoid(logit).cpu())
        labels.append(y)
    probs = torch.cat(probs).numpy()
    labels = torch.cat(labels).numpy()
    return classification_metrics(labels, probs)


def train(cfg: dict) -> dict:
    seed_everything(cfg.get("seed", 42))
    device = get_device(cfg.get("device"))
    out_dir = Path(cfg.get("out_dir", "q1_tire/runs/default"))
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Q1] dispositivo: {device_name(device)} | salida: {out_dir}")

    (train_items, val_items, test_items), names = build_items(cfg)
    print(f"[Q1] clases={names} | train={class_counts(train_items)} val={len(val_items)} test={len(test_items)}")

    size = cfg.get("img_size", 224)
    train_ds = TireDataset(train_items, size=size, train=True)
    val_ds = TireDataset(val_items, size=size, train=False)

    # --- Mitigación de desbalance ---
    strategy = cfg.get("imbalance_strategy", "none")  # none|sampler|pos_weight|focal
    sampler = None
    pos_weight = None
    if strategy == "sampler":
        sampler = make_weighted_sampler(train_items)
    elif strategy == "pos_weight":
        pos_weight = torch.tensor(pos_weight_from(train_items), device=device)
    print(f"[Q1] estrategia de desbalance: {strategy}")

    g = torch.Generator().manual_seed(cfg.get("seed", 42))
    train_loader = DataLoader(
        train_ds, batch_size=cfg.get("batch_size", 32),
        shuffle=(sampler is None), sampler=sampler,
        num_workers=cfg.get("num_workers", 0), worker_init_fn=seed_worker, generator=g,
    )
    val_loader = DataLoader(val_ds, batch_size=cfg.get("batch_size", 32), shuffle=False)

    model = build_classifier(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Q1] modelo={cfg.get('model','scratch')} params={n_params/1e6:.2f}M")

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=cfg.get("lr", 1e-3), weight_decay=cfg.get("weight_decay", 1e-4),
    )
    epochs = cfg.get("epochs", 25)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    history = {"train_loss": [], "val_f1": [], "val_auc": []}
    best_f1, best_path = -1.0, out_dir / "best.pt"
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        for x, y in tqdm(train_loader, desc=f"época {epoch}/{epochs}", leave=False):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logit = model(x).squeeze(1)
            if strategy == "focal":
                loss = focal_bce(logit, y, **cfg.get("focal_kwargs", {}))
            else:
                loss = F.binary_cross_entropy_with_logits(logit, y, pos_weight=pos_weight)
            loss.backward()
            optimizer.step()
            running += loss.item() * x.size(0)
        scheduler.step()
        train_loss = running / len(train_ds)
        m = evaluate(model, val_loader, device)
        history["train_loss"].append(train_loss)
        history["val_f1"].append(m.f1)
        history["val_auc"].append(m.auc_roc)
        print(f"[Q1] época {epoch}: loss={train_loss:.4f} val_f1={m.f1:.4f} val_auc={m.auc_roc:.4f}")
        if m.f1 > best_f1:
            best_f1 = m.f1
            torch.save({"model": model.state_dict(), "config": cfg, "classes": names}, best_path)

    elapsed = time.time() - t0
    summary = {
        "best_val_f1": best_f1,
        "params_millions": n_params / 1e6,
        "epochs": epochs,
        "elapsed_sec": elapsed,
        "strategy": strategy,
        "config": cfg,
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    plot_curves({"train_loss": history["train_loss"]}, out_dir / "loss_curve.png", "Pérdida (Q1)")
    plot_curves({"val_f1": history["val_f1"], "val_auc": history["val_auc"]}, out_dir / "val_curve.png", "Validación (Q1)")
    print(f"METRIC f1_val={best_f1:.6f}")
    print(f"[Q1] terminado en {elapsed:.1f}s | mejor F1 val={best_f1:.4f}")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    train(load_config(args.config))


if __name__ == "__main__":
    main()
