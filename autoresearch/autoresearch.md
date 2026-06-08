# Autoresearch: maximizar el Dice de segmentación de vasos (Q2, STARE)

## Objetivo
Optimizar de forma autónoma la calidad de segmentación de la U-Net de la
Pregunta 2 sobre el dataset STARE. Cada experimento entrena un modelo con una
configuración distinta y se queda con el que mejora la métrica primaria. Los
experimentos kept/discarded constituyen además el **estudio de ablación** del
informe de Q2.

## Métricas
- **Primaria**: `dice_val` (Dice en validación, dentro del FOV) — mayor es mejor.
- **Secundaria**: `auc_val` (AUC-ROC por píxel).

## Cómo correr
`AR_CONFIG=<ruta.yaml> ./autoresearch/autoresearch.sh` — imprime `METRIC dice_val=<n>`.

## Archivos en alcance
- `q2_retina/configs/ar_*.yaml` — variantes de configuración (lo que se modifica).
- `q2_retina/src/models/*.py` — arquitecturas (unet/attention/unet++).
- `q2_retina/src/losses.py` — funciones de pérdida.
- `q2_retina/src/data.py` — augmentations y preprocesamiento (CLAHE).

## Fuera de límites
- `common/` (utilidades estables), los tests, y el dataset descargado.

## Restricciones
- Los smoke tests (`pytest`) deben seguir pasando.
- Sin dependencias nuevas.
- Comparación justa: misma partición (seed=42), mismo presupuesto de épocas salvo
  que la idea sea precisamente cambiar el presupuesto.

## Qué se ha probado (segmento 0, 15 épocas c/u sobre STARE)
- **baseline** U-Net combo BCE+Dice + CLAHE → Dice 0.8124 (keep).
- pérdida Dice pura → 0.7510 (discard, −6.1%).
- pérdida BCE pura → 0.7494 (discard, −6.3%).
- **Attention U-Net** → 0.8288 (keep, +1.6%, mejor).
- sin CLAHE → 0.7853 (discard, −2.7% → CLAHE ayuda).
- profundidad 3 vs 4 → 0.8116 (discard, ≈ igual).

Conclusiones: la pérdida combinada >> puras; CLAHE aporta ~2.7 pts; la atención
mejora ligeramente. Próximas ideas: Tversky para subir recall de capilares,
parche 128, dropout 0.0/0.2, U-Net++. Ver `experiments/worklog.md` y
`autoresearch-dashboard.md`.

## Ideas candidatas
- Variantes arquitectónicas: attention_unet, unet++, profundidad 3 vs 4 vs 5.
- Pérdidas: dice puro, focal, tversky (subir sensibilidad de capilares).
- Preprocesamiento: CLAHE on/off, clip_limit.
- Augmentations: más rotaciones/escala; parche 96 vs 128.
- Regularización: dropout 0.0/0.1/0.2.
