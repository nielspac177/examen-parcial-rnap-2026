# Q3 — Detección de cumplimiento de EPP en obra (YOLO)

Detección de trabajadores y verificación de su Equipo de Protección Personal
(casco, chaleco) en obras de construcción, con un **verificador de cumplimiento
basado en reglas** (componente propio) sobre un detector YOLOv8.

## Componentes

- `src/compliance.py` — **verificador de cumplimiento por reglas** (propio): asocia EPP a cada trabajador por geometría, calcula la tasa de cumplimiento por fotograma y marca los no conformes.
- `src/occlusion.py` — **análisis de robustez ante oclusión** (propio): estima el nivel de oclusión por solapamiento y agrega métricas por grupo (bajo/medio/alto).
- `src/detector.py` — envoltura de Ultralytics YOLO (entrenamiento/inferencia documentados).
- `src/eval.py` — mAP@0.5 y mAP@0.5:0.95 con desglose por clase.
- `src/demo_video.py` — demo anotada (imágenes o video) con cajas verde/rojo y tasa de cumplimiento.
- `ETHICS.md` — implicaciones éticas (FN vs FP, privacidad, sesgos).

## Cómo correr

```bash
# Smoke (sin GPU ni ultralytics): verificador + oclusión sobre datos sintéticos
python -m q3_ppe.src.smoke

# Entrenamiento real (requiere ultralytics + dataset YOLO):
source .venv/bin/activate && uv pip install ultralytics==8.3.0
bash q3_ppe/scripts/download_data.sh        # documenta cómo obtener los datos
python -m q3_ppe.src.train --config q3_ppe/configs/default.yaml
python -m q3_ppe.src.eval  --config q3_ppe/configs/default.yaml --weights q3_ppe/runs/yolo_ppe/weights/best.pt
python -m q3_ppe.src.demo_video --weights q3_ppe/runs/yolo_ppe/weights/best.pt --source <carpeta_o_video> --out q3_ppe/runs/demo
```

## Datasets

| Dataset | Fuente | Uso |
|---------|--------|-----|
| Safety Helmet Detection (~5k, CC BY 4.0) | Roboflow Universe | entrenamiento principal |
| PPE Detection (~10k) | Roboflow Universe | aumento / cross-dataset |
| SHWD | github.com/njvisionpower/Safety-Helmet-Wearing-Dataset | negativos "sin casco" |

Estructura esperada tras la descarga: `q3_ppe/data/raw/ppe/data.yaml` (formato YOLOv8). Ver `scripts/download_data.sh`.

## Entregables del examen cubiertos

1. **YOLO ajustado con decisiones documentadas** — `detector.TrainConfig` + `configs/default.yaml` (anclas vía YOLOv8 anchor-free, mosaico on/off, `imgsz`, lr, augment).
2. **Evaluación cuantitativa** — `src/eval.py`: mAP@0.5 y mAP@0.5:0.95 con desglose por clase.
3. **Robustez ante oclusión** — `src/occlusion.py`: partición bajo/medio/alto y caída de rendimiento.
4. **Verificador de cumplimiento + demo** — `src/compliance.py` + `src/demo_video.py`.
5. **Ética** — `ETHICS.md` (FN vs FP, privacidad, sesgos por distribución de datos).

## Nota sobre integridad

El detector usa Ultralytics (recomendado por el enunciado). Los componentes
**propios** y evaluados son el verificador de cumplimiento, el análisis de
oclusión y el desglose de evaluación — todos implementados desde cero y testeados
(`tests/test_smoke.py`).
