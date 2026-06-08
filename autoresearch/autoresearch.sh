#!/usr/bin/env bash
# Benchmark del bucle de autoresearch: entrena la U-Net de Q2 sobre STARE con la
# configuración indicada y emite las líneas `METRIC ...` que el loop consume.
#   Uso:  AR_CONFIG=q2_retina/configs/ar_base.yaml ./autoresearch/autoresearch.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
CONFIG="${AR_CONFIG:-q2_retina/configs/ar_base.yaml}"

# Pre-check rápido de sintaxis (<1s): evita lanzar entrenamientos con código roto.
source .venv/bin/activate
python -m py_compile q2_retina/src/*.py q2_retina/src/models/*.py common/*.py

export PYTHONUNBUFFERED=1
# tr convierte el \r de tqdm en \n para poder filtrar las líneas METRIC.
python -m q2_retina.src.train --config "$CONFIG" 2>&1 | tr '\r' '\n' | grep -aE "^METRIC|^\[Q2\] época"
