# Examen Parcial — Redes Neuronales y Aprendizaje Profundo (2026-I)

Soluciones reproducibles a las tres preguntas del examen parcial del curso
*Redes Neuronales y Aprendizaje Profundo* (Maestría en IA, UNI).

**Autor:** Niels Pacheco · nielspacheco1997@gmail.com

| # | Pregunta | Tarea | Modelos propios | Dataset |
|---|----------|-------|-----------------|---------|
| **Q1** | Clasificación de llantas dañadas | Clasificación binaria por textura | CNN desde cero + transfer learning (ResNet-50 / EfficientNet) + Grad-CAM | [Tire Texture (Kaggle)](https://www.kaggle.com/datasets/jehanbhathena/tire-texture-image-recognition) |
| **Q2** | Segmentación de vasos retinianos | Segmentación binaria píxel a píxel | U-Net / Attention U-Net / U-Net++ desde cero | [DRIVE](https://drive.grand-challenge.org/) · [STARE](https://cecas.clemson.edu/~ahoover/stare/) · [CHASE_DB1](https://blogs.kingston.ac.uk/retinal/chasedb1/) |
| **Q3** | Cumplimiento de EPP en obra | Detección + verificación por reglas | Verificador de cumplimiento + análisis de oclusión (detector YOLOv8) | [Safety Helmet / PPE (Roboflow)](https://roboflow.com) · [SHWD](https://github.com/njvisionpower/Safety-Helmet-Wearing-Dataset) |

> **Integridad académica.** Todos los componentes principales de arquitectura
> (la CNN, las variantes de U-Net, las funciones de pérdida, Grad-CAM y el
> verificador de cumplimiento) están **implementados desde cero** y comentados,
> con referencia a los artículos originales. No se ha copiado ningún notebook
> público. Los únicos pesos preentrenados son los backbones de ImageNet en el
> transfer learning de Q1 (permitido por el enunciado) y el detector de Q3,
> cuyo uso recomienda explícitamente el examen.

---

## Instalación (un solo comando)

Con [`uv`](https://github.com/astral-sh/uv) (recomendado):

```bash
make setup            # crea .venv (Python 3.11) e instala todo
```

O con `pip` / `conda`:

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# alternativa: conda env create -f environment.yml && conda activate rnap-2026
```

El código detecta automáticamente el dispositivo: **CUDA → MPS (Apple Silicon)
→ CPU**. Se desarrolló y entrenó en un Apple M3 Max (MPS).

### Comprobación rápida sin descargar nada

```bash
make smoke            # corre los 3 pipelines de extremo a extremo con datos sintéticos
make test             # pytest de los 3 subproyectos
```

`make smoke` entrena y evalúa versiones diminutas de cada modelo sobre datos
sintéticos generados en memoria; sirve para **verificar reproducibilidad** sin
GPU ni datasets, y es lo que corre el CI de GitHub Actions en cada push.

---

## Reproducir cada pregunta con datos reales

Cada pregunta descarga sus datos a `q*/data/raw/`. Algunos datasets requieren
credenciales (Kaggle/Roboflow) o registro (DRIVE); los scripts lo documentan.

```bash
# Q2 — el único con datos de descarga directa y entrenamiento real incluido:
make data-stare       # descarga STARE (20 imágenes, sin credenciales)
make q2               # entrena U-Net en STARE y evalúa (genera figuras + métricas)

# Q1 — requiere el dataset de Kaggle (ver q1_tire/README.md):
bash q1_tire/scripts/download_data.sh
make q1

# Q3 — requiere Roboflow + SHWD (ver q3_ppe/README.md) y ultralytics:
source .venv/bin/activate && uv pip install ultralytics==8.3.0
bash q3_ppe/scripts/download_data.sh
make q3
```

Cada subproyecto tiene su propio `README.md` con detalles, configuraciones y la
descripción de los entregables del enunciado que cubre.

---

## Resultados (resumen)

Las tablas completas y figuras están en cada `reports/`. Los números de Q2 son
de un entrenamiento real en STARE (M3 Max / MPS); Q1 y Q3 se completan al
descargar sus datasets.

| Pregunta | Métrica principal | Valor | Notas |
|----------|-------------------|-------|-------|
| **Q2 (U-Net, STARE in-distribution)** | Dice / AUC-ROC | **0.843 / 0.982** | entrenamiento real (MPS, 60 épocas); Sens 0.846, Spec 0.981 |
| Q2 (fallos por grosor de vaso) | recall finos / gruesos | 0.75 / 0.94 | capilares finos = caso difícil |
| Q2 (generalización → CHASE_DB1) | brecha de Dice | _ejecutar `domain_shift` con CHASE_ | experimento listo (requiere descargar CHASE/DRIVE) |
| Q1 (transfer vs scratch) | F1 / AUC-ROC | _ejecutar `make q1` con Kaggle_ | pipeline verificado |
| Q3 (YOLOv8) | mAP@0.5 / @0.5:0.95 | _ejecutar `make q3` con Roboflow_ | pipeline verificado |

> Los números de Q2 provienen de un entrenamiento real reproducible con
> `make data-stare && make q2`. La ablación completa (pérdida, arquitectura,
> profundidad, CLAHE) está en `autoresearch/autoresearch-dashboard.md`.

---

## Estructura

```
common/        utilidades compartidas (seeds, device, métricas, Grad-CAM, viz)
q1_tire/       clasificación de llantas (CNN + transfer + Grad-CAM)
q2_retina/     segmentación de vasos (U-Net y variantes)
q3_ppe/        detección de EPP (YOLO + verificador de cumplimiento)
reports/       3 informes en formato NeurIPS (LaTeX)
autoresearch/  bucle de optimización autónomo sobre la U-Net de Q2
```

## Informes

```bash
make reports          # compila los 3 PDFs (requiere una instalación de LaTeX)
```

Si no tienes LaTeX local, las carpetas `reports/*` están listas para subir a
[Overleaf](https://overleaf.com) (plantilla NeurIPS incluida).
