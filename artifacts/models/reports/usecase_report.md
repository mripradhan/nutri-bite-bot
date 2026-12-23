# Clinical use case — regenerated from the deployed system

Model trained 2026-12-23T10:12:20+00:00, commit 9dac873.

## Model 1

| Target | Tier (XGBoost) | Guideline rules | P(low / moderate / high), calibrated | Severity | Top attributions |
|---|---|---|---|---|---|
| sodium_sensitivity | MODERATE | high | 0.57 / 0.39 / 0.04 | 0.47 | sbp (0.45), dbp (0.12), has_htn (0.11) |
| potassium_sensitivity | HIGH | high | 0.57 / 0.34 / 0.10 | 0.53 | serum_potassium (0.36), creatinine (0.22), fbs (0.12) |
| protein_restriction | MODERATE | high | 0.80 / 0.19 / 0.02 | 0.22 | has_ckd (0.28), fbs (0.27), creatinine (0.09) |
| carb_sensitivity | LOW | moderate | 0.90 / 0.04 / 0.06 | 0.16 | fbs (0.26), hba1c (0.19), has_dm (0.19) |

## Model 2 — portion decisions (deployed app.py)

| Ingredient | Decision | Max (g) | Binding constraint |
|---|---|---|---|
| Green gram dal (Moong dal) | Half Portion | 34.2 | phosphorus |
| Paneer (Cottage cheese) | Half Portion | 24.9 | phosphorus |
| Egg, whole, boiled | Half Portion | 56.7 | phosphorus |
| Rice, milled (white) | Allowed | 116.3 | phosphorus |
| Banana, ripe | Allowed | 119.5 | potassium |
| Apple | Allowed | 225.0 | potassium |
| Pineapple (Ananas) | Allowed | 300.0 | potassium |
| Bottle gourd (Lauki) | Allowed | 300.0 | potassium |
