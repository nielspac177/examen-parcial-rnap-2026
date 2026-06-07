#!/usr/bin/env bash
# Descarga datasets de detección de EPP en formato YOLO.
# La mayoría requieren cuenta (Roboflow) o git (SHWD). Este script documenta
# las rutas esperadas y automatiza lo que se pueda.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$HERE/data/raw"
mkdir -p "$DEST"

cat <<'MSG'
=== Datasets de EPP (Q3) ===
El destino final debe ser un dataset YOLO con un data.yaml en:
   q3_ppe/data/raw/ppe/data.yaml   (train/val + nc + names)

Opciones:

1) Roboflow Universe — "Safety Helmet Detection" (~5k img, CC BY 4.0) o
   "PPE Detection" (~10k img). Exportar en formato "YOLOv8" y descomprimir en
   q3_ppe/data/raw/ppe/.  (Requiere cuenta gratuita de Roboflow.)
   Con la API de Roboflow:
       pip install roboflow
       python -c "from roboflow import Roboflow; \
         Rf=Roboflow(api_key='TU_API_KEY'); \
         Rf.workspace('WS').project('PROJ').version(N).download('yolov8', \
         location='q3_ppe/data/raw/ppe')"

2) SHWD (Safety Helmet Wearing Dataset) — ejemplos explícitos de 'sin casco':
       git clone https://github.com/njvisionpower/Safety-Helmet-Wearing-Dataset \
         "q3_ppe/data/raw/SHWD"
   (Está en formato VOC; convertir a YOLO antes de entrenar.)

Tras descargar, ajusta 'data_yaml' en q3_ppe/configs/default.yaml.
MSG

# Intento opcional de clonar SHWD (no requiere credenciales)
if command -v git >/dev/null 2>&1; then
  if [ ! -d "$DEST/SHWD" ]; then
    echo "==> Clonando SHWD (anotaciones VOC)..."
    git clone --depth 1 https://github.com/njvisionpower/Safety-Helmet-Wearing-Dataset "$DEST/SHWD" || \
      echo "[!] No se pudo clonar SHWD automáticamente; clónalo manualmente."
  fi
fi
