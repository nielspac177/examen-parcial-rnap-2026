# Q2 — Segmentación de vasos retinianos (U-Net)

Segmentación binaria píxel a píxel de la red vascular en imágenes de fundus,
para tamizaje de retinopatía diabética. Tres arquitecturas **implementadas
desde cero** (sin librerías de segmentación de terceros):

- `models/unet.py` — U-Net (Ronneberger et al., 2015), profundidad y ancho configurables.
- `models/attention_unet.py` — Attention U-Net (Oktay et al., 2018) con *attention gates*.
- `models/unetpp.py` — U-Net++ / Nested U-Net (Zhou et al., 2018).

## Cómo correr

```bash
make data-stare        # descarga STARE (sin credenciales)
make q2                # entrena U-Net en STARE y evalúa
# o directamente:
python -m q2_retina.src.train --config q2_retina/configs/default.yaml
python -m q2_retina.src.eval  --config q2_retina/configs/default.yaml
```

Smoke (CPU, sin datos): `python -m q2_retina.src.train --config q2_retina/configs/smoke.yaml`

## Datasets

| Dataset | Descarga | Estado |
|---------|----------|--------|
| **STARE** (20 img, 2 anotadores) | `make data-stare` (directo) | ✅ automático |
| **DRIVE** (40 img, split fijo) | Registro en https://drive.grand-challenge.org/ → descomprimir en `data/raw/DRIVE/{training,test}/` | ⬇️ manual |
| **CHASE_DB1** (28 img, otra cámara) | https://blogs.kingston.ac.uk/retinal/chasedb1/ → `data/raw/CHASEDB1/` | ⬇️ manual |

Estructura esperada (lectores en `src/data.py`):
- DRIVE: `data/raw/DRIVE/training/{images,1st_manual,mask}/`
- CHASE: `data/raw/CHASEDB1/Image_01L.jpg` + `Image_01L_1stHO.png`

## Entregables del examen cubiertos

1. **U-Net propia en PyTorch** — `models/` (3 variantes, backbone desde cero).
2. **Ablación** — `configs/` permite variar modelo, profundidad, pérdida (BCE/Dice/Focal/Tversky/combinada) y CLAHE; correr varias configs y comparar `summary.json`.
3. **Evaluación en distribución** — `src/eval.py`: sensibilidad, especificidad, F1, AUC-ROC, Dice (con máscara FOV).
4. **Generalización cross-dataset** — `src/domain_shift.py`: entrenar en fuente, evaluar en objetivo, reportar brecha.
5. **Análisis de fallos por grosor** — `src/failures.py`: recall en vasos finos/medios/gruesos.
6. **Adaptación de dominio / preprocesamiento** — CLAHE (`src/preprocess.py`), evaluada dentro de `domain_shift.py` (brecha con vs. sin CLAHE).

## Decisiones de diseño

- **Entrada de 1 canal**: canal verde + CLAHE opcional (máximo contraste vaso/fondo).
- **Entrenamiento por parches** aleatorios con augmentation → multiplica los datos efectivos de un dataset pequeño.
- **Evaluación sobre imagen completa** con padding a múltiplo de `2^depth` y métricas restringidas al FOV (estándar en DRIVE/CHASE).
- **Pérdida combinada BCE+Dice** por defecto: estabilidad de gradiente + robustez al fuerte desbalance vaso/fondo.
