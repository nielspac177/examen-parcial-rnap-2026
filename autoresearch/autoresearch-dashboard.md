# Autoresearch Dashboard: Q2 segmentación de vasos (STARE)

**Runs:** 2 | **Kept:** 1 | **Discarded:** 1 | **Crashed:** 0
**Baseline:** dice=0.8124 (#1)
**Best:** dice=0.8124

| # | dice_val | auc_val | status | descripción |
|---|----------|---------|--------|-------------|
| 1 | 0.8124 (+0.0%) | 0.9759 | keep | baseline: U-Net + combo BCE+Dice + CLAHE |
| 2 | 0.7510 (-6.1%) | 0.9433 | discard | pérdida Dice pura |
