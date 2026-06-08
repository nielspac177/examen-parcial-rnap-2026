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

### Run 3: pérdida BCE pura — dice=0.7494 (DISCARD)
- config: q2_retina/configs/ar_bce.yaml
- auc=0.9588, duración=466s
- delta vs baseline: -6.3%

### Run 4: Attention U-Net — dice=0.8288 (KEEP)
- config: q2_retina/configs/ar_attention.yaml
- auc=0.9807, duración=489s
- delta vs baseline: +1.6%

### Run 5: sin CLAHE — dice=0.7853 (DISCARD)
- config: q2_retina/configs/ar_noclahe.yaml
- auc=0.9719, duración=432s
- delta vs baseline: -2.7%

### Run 6: profundidad 3 (vs 4) — dice=0.8116 (DISCARD)
- config: q2_retina/configs/ar_depth3.yaml
- auc=0.9781, duración=396s
- delta vs baseline: -0.1%

