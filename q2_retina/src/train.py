"""Entrenamiento de la U-Net para segmentación de vasos retinianos.

Uso:
    python -m q2_retina.src.train --config q2_retina/configs/default.yaml
    python -m q2_retina.src.train --config q2_retina/configs/smoke.yaml

Todo se gobierna por el YAML de configuración (modelo, pérdida, datos,
hiperparámetros), lo que hace el experimento reproducible y facilita la
ablación. Al final imprime una línea ``METRIC dice_val=<valor>`` que consume el
bucle de autoresearch.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.device import get_device, device_name  # noqa: E402
from common.seed import seed_everything, seed_worker  # noqa: E402
from common.viz import plot_curves  # noqa: E402
from q2_retina.src.data import (  # noqa: E402
    RetinaFullDataset,
    RetinaPatchDataset,
    build_samples,
    split_samples,
)
from q2_retina.src.engine import evaluate_samples, load_config  # noqa: E402
from q2_retina.src.losses import build_loss  # noqa: E402
from q2_retina.src.models.unet import build_unet  # noqa: E402


def train(cfg: dict) -> dict:
    seed_everything(cfg.get("seed", 42))
    device = get_device(cfg.get("device"))
    out_dir = Path(cfg.get("out_dir", "q2_retina/runs/default"))
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Q2] dispositivo: {device_name(device)} | salida: {out_dir}")

    # --- Datos ---
    samples = build_samples(cfg)
    train_s, val_s = split_samples(samples, cfg.get("val_frac", 0.2), cfg.get("seed", 42))
    print(f"[Q2] muestras: {len(samples)} (train={len(train_s)}, val={len(val_s)})")

    train_ds = RetinaPatchDataset(
        train_s, patch=cfg.get("patch", 96), patches_per_epoch=cfg.get("patches_per_epoch", 800),
        seed=cfg.get("seed", 42),
    )
    val_ds = RetinaFullDataset(val_s, pad_to=2 ** cfg.get("depth", 4))
    g = torch.Generator().manual_seed(cfg.get("seed", 42))
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.get("batch_size", 16),
        shuffle=True,
        num_workers=cfg.get("num_workers", 0),
        worker_init_fn=seed_worker,
        generator=g,
    )

    # --- Modelo / pérdida / optimizador ---
    model = build_unet(
        cfg.get("model", "unet"),
        in_channels=1,
        out_channels=1,
        base_channels=cfg.get("base_channels", 32),
        depth=cfg.get("depth", 4),
        dropout=cfg.get("dropout", 0.0),
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Q2] modelo: {cfg.get('model','unet')} | parámetros: {n_params/1e6:.2f}M")

    loss_fn = build_loss(cfg.get("loss", "combo"), **cfg.get("loss_kwargs", {}))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.get("lr", 1e-3), weight_decay=cfg.get("weight_decay", 1e-4)
    )
    epochs = cfg.get("epochs", 40)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    history = {"train_loss": [], "val_dice": [], "val_auc": []}
    best_dice, best_path = -1.0, out_dir / "best.pt"
    eval_every = cfg.get("eval_every", 1)
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        pbar = tqdm(train_loader, desc=f"época {epoch}/{epochs}", leave=False)
        for x, y in pbar:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
            running += loss.item() * x.size(0)
            pbar.set_postfix(loss=f"{loss.item():.4f}")
        scheduler.step()
        train_loss = running / len(train_ds)
        history["train_loss"].append(train_loss)

        if epoch % eval_every == 0 or epoch == epochs:
            metrics = evaluate_samples(model, val_ds, device)
            history["val_dice"].append(metrics["dice"])
            history["val_auc"].append(metrics["auc_roc"])
            print(
                f"[Q2] época {epoch}: loss={train_loss:.4f} "
                f"val_dice={metrics['dice']:.4f} val_auc={metrics['auc_roc']:.4f}"
            )
            if metrics["dice"] > best_dice:
                best_dice = metrics["dice"]
                torch.save(
                    {"model": model.state_dict(), "config": cfg, "val_metrics": metrics},
                    best_path,
                )

    elapsed = time.time() - t0
    # Métricas finales del mejor modelo sobre validación
    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    final = evaluate_samples(model, val_ds, device)
    summary = {
        "best_val_dice": best_dice,
        "final_val_metrics": final,
        "params_millions": n_params / 1e6,
        "epochs": epochs,
        "elapsed_sec": elapsed,
        "config": cfg,
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    plot_curves(
        {"train_loss": history["train_loss"]}, out_dir / "loss_curve.png", "Pérdida de entrenamiento"
    )
    if history["val_dice"]:
        plot_curves(
            {"val_dice": history["val_dice"], "val_auc": history["val_auc"]},
            out_dir / "val_curve.png",
            "Validación",
        )

    # Línea legible por autoresearch.sh
    print(f"METRIC dice_val={best_dice:.6f}")
    print(f"METRIC auc_val={final['auc_roc']:.6f}")
    print(f"[Q2] entrenamiento terminado en {elapsed:.1f}s | mejor Dice val={best_dice:.4f}")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    train(cfg)


if __name__ == "__main__":
    main()
