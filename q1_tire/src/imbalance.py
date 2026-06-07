"""Estudio del desbalance de clases y su mitigación (Q1).

El examen pide cuantificar el efecto del desbalance e implementar y evaluar al
menos una estrategia de mitigación. Este script entrena el mismo modelo bajo
varias estrategias sobre los mismos datos (desbalanceados) y compara las
métricas, con énfasis en el **recall de la clase minoritaria** (las llantas
dañadas), que es la que importa por seguridad.

Estrategias comparadas: ninguna, sampler ponderado, ``pos_weight`` en BCE,
focal loss.

Uso:
    python -m q1_tire.src.imbalance --config q1_tire/configs/default.yaml
    # para una demostración rápida sin Kaggle:
    python -m q1_tire.src.imbalance --config q1_tire/configs/smoke.yaml --imbalance 0.25
"""

from __future__ import annotations

import argparse
import json
import sys
from copy import deepcopy
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.device import get_device  # noqa: E402
from common.metrics import classification_metrics  # noqa: E402
from q1_tire.src.data import TireDataset  # noqa: E402
from q1_tire.src.eval import predict  # noqa: E402
from q1_tire.src.models.transfer import build_classifier  # noqa: E402
from q1_tire.src.train import build_items, load_config, train  # noqa: E402

STRATEGIES = ["none", "sampler", "pos_weight", "focal"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--imbalance", type=float, default=None, help="fracción de la clase positiva (synthetic)")
    args = ap.parse_args()

    base = load_config(args.config)
    if args.imbalance is not None:
        base["synthetic_imbalance"] = args.imbalance
    device = get_device(base.get("device"))

    results = {}
    for strat in STRATEGIES:
        cfg = deepcopy(base)
        cfg["imbalance_strategy"] = strat
        cfg["out_dir"] = f"{base['out_dir']}_imb_{strat}"
        print(f"\n===== Estrategia: {strat} =====")
        train(cfg)
        # Evaluar en test
        (_, _, test_items), names = build_items(cfg)
        ds = TireDataset(test_items, size=cfg.get("img_size", 224), train=False)
        loader = DataLoader(ds, batch_size=cfg.get("batch_size", 32), shuffle=False)
        model = build_classifier(cfg).to(device)
        ckpt = torch.load(Path(cfg["out_dir"]) / "best.pt", map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        probs, labels = predict(model, loader, device)
        m = classification_metrics(labels, probs)
        results[strat] = m.as_dict()
        print(f"  -> F1={m.f1:.4f} recall(dañada)={m.recall:.4f} AUC={m.auc_roc:.4f}")

    out = Path(base["out_dir"]).parent / "imbalance_comparison.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(results, f, indent=2)

    # Gráfico comparativo F1 y recall
    fig, ax = plt.subplots(figsize=(6, 3.6))
    x = range(len(STRATEGIES))
    ax.bar([i - 0.2 for i in x], [results[s]["f1"] for s in STRATEGIES], width=0.4, label="F1")
    ax.bar([i + 0.2 for i in x], [results[s]["recall"] for s in STRATEGIES], width=0.4, label="Recall (dañada)")
    ax.set_xticks(list(x))
    ax.set_xticklabels(STRATEGIES)
    ax.set_ylim(0, 1)
    ax.set_title("Mitigación del desbalance de clases")
    ax.legend()
    fig.tight_layout()
    fig.savefig("reports/q1_tires/figures/imbalance_comparison.png", dpi=150)
    print(f"\n[Q1] comparación guardada en {out} y figura en reports/q1_tires/figures/")


if __name__ == "__main__":
    main()
