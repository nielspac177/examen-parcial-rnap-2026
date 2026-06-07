# Implicaciones éticas del sistema de vigilancia de EPP

> Esta sección resume el análisis ético requerido por el examen. La versión
> extendida (≥1 página) forma parte del informe NeurIPS de Q3.

## 1. Falsos negativos vs. falsos positivos

El verificador de cumplimiento puede equivocarse de dos maneras, con
consecuencias muy distintas:

- **Falso negativo** (no detectar una violación real): un trabajador sin casco
  pasa como conforme. El costo es de **seguridad**: el sistema da una falsa
  sensación de protección y puede contribuir a una lesión grave. En un sistema
  de seguridad, este error es el más caro.
- **Falso positivo** (marcar como infractor a quien sí cumple): genera fricción,
  desconfianza y, si se ligan a sanciones, **injusticia laboral**. Erosiona la
  aceptación del sistema y puede incentivar su sabotaje.

El verificador (`compliance.py`) usa por defecto `strict=True`, que **prioriza
reducir falsos negativos** (ante ausencia de evidencia de EPP, marca como no
conforme). Esto es defendible para *alertas internas*, pero **no** debe usarse
para sanciones automáticas: el umbral de decisión debería calibrarse con
supervisión humana y el sistema operar como apoyo, no como juez.

## 2. Privacidad de los trabajadores

- La videovigilancia continua de personas identificables es información
  sensible. Recomendaciones: **minimización** (procesar en el borde, no
  almacenar video crudo), **anonimización** (difuminar rostros; solo se necesita
  la presencia de EPP, no la identidad), retención mínima y acceso auditado.
- Debe existir **consentimiento informado** y transparencia: los trabajadores
  deben saber qué se mide, para qué y quién accede.
- Riesgo de *function creep*: un sistema instalado "para seguridad" puede
  reutilizarse para medir productividad o disciplinar. Debe limitarse por
  política y por diseño.

## 3. Sesgos por la distribución de los datos

- Los datasets de EPP (Roboflow/SHWD) sobre-representan ciertos entornos,
  iluminaciones, tipos de cuerpo y colores de casco/chaleco. El modelo puede
  **fallar sistemáticamente** con trabajadores de fenotipos, vestimenta o
  condiciones poco representadas, trasladando un sesgo a decisiones de seguridad.
- El **desbalance** (los no conformes son escasos) hace que el detector vea
  pocas violaciones reales en entrenamiento, justo la clase crítica.
- Mitigaciones: auditar el rendimiento **por subgrupos**, aumentar datos de los
  casos minoritarios, y reportar la incertidumbre. Nunca presentar la tasa de
  cumplimiento como verdad absoluta.

## 4. Recomendación de despliegue

Usar el sistema como **asistente de seguridad con humano en el bucle**: alertas
agregadas y anónimas para el supervisor, sin sanciones automáticas, con métricas
de error publicadas y revisión periódica de sesgos.
