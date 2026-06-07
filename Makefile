# ===========================================================================
# Examen Parcial RNAP 2026 — comandos reproducibles de un solo paso.
# El examen pide que "el código se ejecute de extremo a extremo con un único
# comando documentado". Cada pregunta tiene su target; `make smoke` prueba el
# pipeline completo sin descargar datos (datos sintéticos), ideal para CI.
# ===========================================================================

PY ?= python
VENV ?= .venv
ACT = . $(VENV)/bin/activate

.PHONY: help setup smoke test q1 q2 q3 q1-smoke q2-smoke q3-smoke \
        data-stare reports clean

help:
	@echo "Targets disponibles:"
	@echo "  make setup        Crea el venv (uv) e instala dependencias"
	@echo "  make smoke        Corre los 3 smoke tests sinteticos (CPU, ~minutos)"
	@echo "  make test         Ejecuta pytest en los 3 subproyectos"
	@echo "  make data-stare   Descarga el dataset STARE (retina, sin credenciales)"
	@echo "  make q1           Entrena/evalua Q1 (llantas)   -- requiere dataset Kaggle"
	@echo "  make q2           Entrena/evalua Q2 (retina)    -- requiere STARE/DRIVE"
	@echo "  make q3           Entrena/evalua Q3 (EPP/YOLO)  -- requiere Roboflow/SHWD"
	@echo "  make reports      Compila los 3 informes NeurIPS (necesita LaTeX)"
	@echo "  make clean        Borra runs/ y outputs/ temporales"

setup:
	uv venv --python 3.11 $(VENV)
	$(ACT) && uv pip install -r requirements.txt
	@echo "Listo. Para Q3 (YOLO):  $(ACT) && uv pip install ultralytics==8.3.0"

# --------------------------- Smoke tests (sin datos) ------------------------
smoke: q2-smoke q1-smoke q3-smoke
	@echo "==> Smoke tests OK: el pipeline corre de extremo a extremo."

q1-smoke:
	$(ACT) && $(PY) -m q1_tire.src.train --config q1_tire/configs/smoke.yaml

q2-smoke:
	$(ACT) && $(PY) -m q2_retina.src.train --config q2_retina/configs/smoke.yaml

q3-smoke:
	$(ACT) && $(PY) -m q3_ppe.src.smoke

test:
	$(ACT) && $(PY) -m pytest

# --------------------------- Datos ------------------------------------------
data-stare:
	bash q2_retina/scripts/download_stare.sh

# --------------------------- Runs reales ------------------------------------
q1:
	$(ACT) && $(PY) -m q1_tire.src.train --config q1_tire/configs/default.yaml
	$(ACT) && $(PY) -m q1_tire.src.eval  --config q1_tire/configs/default.yaml

q2:
	$(ACT) && $(PY) -m q2_retina.src.train --config q2_retina/configs/default.yaml
	$(ACT) && $(PY) -m q2_retina.src.eval  --config q2_retina/configs/default.yaml

q3:
	$(ACT) && $(PY) -m q3_ppe.src.train --config q3_ppe/configs/default.yaml
	$(ACT) && $(PY) -m q3_ppe.src.eval  --config q3_ppe/configs/default.yaml

# --------------------------- Informes ---------------------------------------
reports:
	cd reports/q1_tires  && latexmk -pdf main.tex || pdflatex main.tex
	cd reports/q2_retina && latexmk -pdf main.tex || pdflatex main.tex
	cd reports/q3_ppe    && latexmk -pdf main.tex || pdflatex main.tex

clean:
	rm -rf */runs */outputs runs outputs
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
