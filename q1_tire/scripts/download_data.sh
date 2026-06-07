#!/usr/bin/env bash
# Descarga el dataset "Tire Texture Image Recognition" desde Kaggle.
# Requiere la CLI de Kaggle y credenciales en ~/.kaggle/kaggle.json
#   pip install kaggle
#   (Kaggle -> Account -> Create New API Token -> guardar kaggle.json)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$HERE/data/raw/tire-texture"
mkdir -p "$DEST"

if ! command -v kaggle >/dev/null 2>&1; then
  cat <<'MSG'
[!] No se encontró la CLI de Kaggle. Opciones:
    1) pip install kaggle  y configurar ~/.kaggle/kaggle.json (chmod 600)
    2) Descargar manualmente desde:
       https://www.kaggle.com/datasets/jehanbhathena/tire-texture-image-recognition
       y descomprimir en: q1_tire/data/raw/tire-texture/
MSG
  exit 1
fi

echo "==> Descargando con kaggle CLI..."
kaggle datasets download -d jehanbhathena/tire-texture-image-recognition -p "$DEST" --unzip

echo "==> Listo. Estructura esperada: $DEST/<clase>/*.jpg"
echo "    Ajusta 'class_map' en q1_tire/configs/default.yaml a los nombres reales de carpeta."
find "$DEST" -maxdepth 1 -type d | sed 's/^/    /'
