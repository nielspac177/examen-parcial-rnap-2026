# Worklog — Autoresearch Q2 (STARE)

Objetivo: maximizar el Dice de validación de la U-Net de segmentación de vasos.
Cada experimento entrena 15 épocas con la misma partición (seed=42).

### Run 1: baseline: U-Net + combo BCE+Dice + CLAHE — dice=0.8124 (KEEP)
- config: q2_retina/configs/ar_base.yaml
- auc=0.9759, duración=540s
- delta vs baseline: +0.0%

### Run 2: pérdida Dice pura — dice=0.7510 (DISCARD)
- config: q2_retina/configs/ar_dice.yaml
- auc=0.9433, duración=486s
- delta vs baseline: -6.1%

