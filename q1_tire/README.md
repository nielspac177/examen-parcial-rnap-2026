# Q1 — Clasificación de llantas dañadas por textura

Clasificación binaria (buen estado vs. dañada) a partir de la textura
superficial de la llanta. Dos arquitecturas comparadas:

- `models/scratch_cnn.py` — **CNN propia** tipo VGG reducida (desde cero).
- `models/transfer.py` — **transfer learning** con ResNet-50 / EfficientNet-B0
  preentrenados en ImageNet (la cabeza y el régimen de congelado son propios).

## Cómo correr

```bash
bash q1_tire/scripts/download_data.sh        # Kaggle (requiere credenciales)
# ajusta class_map en configs/default.yaml a los nombres de carpeta reales
python -m q1_tire.src.train    --config q1_tire/configs/default.yaml
python -m q1_tire.src.eval     --config q1_tire/configs/default.yaml
python -m q1_tire.src.gradcam  --config q1_tire/configs/default.yaml --n 6
python -m q1_tire.src.imbalance --config q1_tire/configs/default.yaml
python -m q1_tire.src.failures  --config q1_tire/configs/default.yaml
```

Smoke (CPU, sin datos): `python -m q1_tire.src.train --config q1_tire/configs/smoke.yaml`

Para el modelo de transfer learning, cambia en el YAML:
`model: resnet50` (o `efficientnet_b0`), `freeze_backbone: false`.

## Entregables del examen cubiertos

1. **Dos arquitecturas** — CNN desde cero (`scratch`) + transfer learning (`resnet50`/`efficientnet_b0`).
2. **Evaluación comparativa** — `src/eval.py`: exactitud, precisión, recall, F1, AUC-ROC + matriz de confusión.
3. **Ablación** — vía configs: estrategia de aumento (en `data.py`), tasa de aprendizaje, pérdida (BCE vs. focal), profundidad del backbone (`widths`/`freeze_backbone`).
4. **Interpretabilidad Grad-CAM** — `src/gradcam.py` (implementación propia en `common/gradcam.py`), mapas para ambas clases.
5. **Desbalance de clases** — `src/imbalance.py`: compara ninguna / sampler / `pos_weight` / focal y cuantifica el efecto en F1 y recall de la clase minoritaria.
6. **Análisis de fallos** — `src/failures.py`: ≥5 casos mal clasificados con hipótesis de causa.

## Notas de diseño

- Salida de **un logit** + `BCEWithLogitsLoss` (coherente con métricas y Grad-CAM).
- Normalización ImageNet y augmentations orientadas a textura (flips, rotaciones, brillo/contraste).
- Split **estratificado** y reproducible (semilla fija).
