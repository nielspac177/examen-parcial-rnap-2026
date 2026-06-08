# Autoresearch Dashboard: Q2 segmentación de vasos (STARE)

**Runs:** 6 | **Kept:** 2 | **Discarded:** 4 | **Crashed:** 0
**Baseline:** dice=0.8124 (#1)
**Best:** dice=0.8288

| # | dice_val | auc_val | status | descripción |
|---|----------|---------|--------|-------------|
| 1 | 0.8124 (+0.0%) | 0.9759 | keep | baseline: U-Net + combo BCE+Dice + CLAHE |
| 2 | 0.7510 (-6.1%) | 0.9433 | discard | pérdida Dice pura |
| 3 | 0.7494 (-6.3%) | 0.9588 | discard | pérdida BCE pura |
| 4 | 0.8288 (+1.6%) | 0.9807 | keep | Attention U-Net |
| 5 | 0.7853 (-2.7%) | 0.9719 | discard | sin CLAHE |
| 6 | 0.8116 (-0.1%) | 0.9781 | discard | profundidad 3 (vs 4) |
