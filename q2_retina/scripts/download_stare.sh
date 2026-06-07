#!/usr/bin/env bash
# Descarga el dataset STARE (Structured Analysis of the Retina).
# 20 imágenes de fundus + 2 conjuntos de anotaciones de vasos (anotadores AH y VK).
# Descarga directa, sin credenciales. Fuente: A. Hoover, Clemson University.
#   https://cecas.clemson.edu/~ahoover/stare/
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$HERE/data/raw/STARE"
BASE="https://cecas.clemson.edu/~ahoover/stare/probing"
mkdir -p "$DEST"/{stare-images,labels-ah,labels-vk}

fetch_and_extract() {
  local name="$1" subdir="$2"
  local tarpath="$DEST/$name.tar"
  if [ ! -f "$tarpath" ]; then
    echo "==> Descargando $name.tar"
    curl -fsSL "$BASE/$name.tar" -o "$tarpath"
  fi
  echo "==> Extrayendo $name.tar en $subdir"
  tar -xf "$tarpath" -C "$DEST/$subdir"
  # Las imágenes vienen como .ppm.gz; descomprimir si aplica.
  find "$DEST/$subdir" -name '*.gz' -exec gunzip -f {} +
}

fetch_and_extract "stare-images" "stare-images"
fetch_and_extract "labels-ah"    "labels-ah"
fetch_and_extract "labels-vk"    "labels-vk"

echo "==> STARE listo en: $DEST"
echo "    imágenes : $(find "$DEST/stare-images" -type f | wc -l | tr -d ' ')"
echo "    labels-ah: $(find "$DEST/labels-ah"    -type f | wc -l | tr -d ' ')"
echo "    labels-vk: $(find "$DEST/labels-vk"    -type f | wc -l | tr -d ' ')"
