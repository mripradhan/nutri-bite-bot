# Revision 4: model-side results and the manuscript changes they need

For: M (manuscript, response letter, package). From: G (models, tuning, statistics).
Branch `revision-4` at or after commit `97456f1`. Pull first. Sections follow the revision 4 plan
(Reviewer 2, comments C1–C5); this file covers C1, C2a and the MIMIC part of C5. C2b, C3, C4 and the
rest of C5 are M's workstreams and are not described here.

Every number below is read from a committed file. The file is given next to each table, so the
numbers ledger can point at it directly.

---

## 1. Read this first: the plan changed

**TabNet stays the deployed model, for all four targets.** The plan expected both models to be
retrained with per-target constraints and, probably, a new "model-agnostic" title. We did not do
that. What was done instead:

- The deployed model is the **unchanged revision 3 TabNet** (`artifacts/models`, byte-identical
  to revision 3). It was not retrained and not re-tuned.
- **XGBoost is a comparison only.** It is not deployed for any target.
- The new work (tuning, statistics, monotonicity) compares **tuned** TabNet with **tuned**
  XGBoost. Those tuned models live in `artifacts/models_r4/` and are **not deployed**.

**What follows from this for the manuscript**
- Every number that comes from the deployed TabNet is **unchanged from revision 3**. This covers
  Model 1 metrics, repeated CV, ceiling sensitivity, parameter sensitivity, error propagation, the
  use case (Section 5) and the recipe budget evaluation. Do not "update" them.
  - Exception: if M's C2b/C3/C4 changes alter budgets, the verifier or the engine, the analyses
    that use them must be rerun (see Section 6).
- Two comparison results **did** change: Table 6 (XGBoost reference) and the TabNet-vs-XGBoost
  downstream analysis. See Section 3.3.
- **Decide together: the title.** Plan decision 1 was to retitle to an architecture-independent
  framework. The evidence supports that framing (XGBoost is never worse on macro-F1, and the
  pipeline runs with either model through `RISK_MODEL=tabnet|xgboost` in `app.py`). But keeping
  TabNet deployed also works, if the paper says plainly that TabNet is kept for attribution and
  size, not accuracy. This was revision 3's argument, and the new data still supports it
  (Section 3.3).
- **Decide together: C2a for the deployed model.** The deployed TabNet still uses the **old
  shared constraint vector** that Reviewer 2 criticised. Measured against the new per-target
  directions, its predictions violate them often (Section 4). Plan decision 7 says to report
  violations, not to add a fix layer. Then the paper must report the deployed model's rates and
  say that the per-target constraints were applied to the comparison models only. The
  alternative, deploying a TabNet retrained with per-target constraints, would mean regenerating
  every downstream number; that is not recommended at this stage.

---

## 2. C1: systematic tuning and statistical comparison

### 2.1 What was done (methods text)
- **Search:** Optuna, TPE sampler with a fixed seed, MedianPruner (`clinical-models/hpo_search.py`).
- **Budget:** the same for both models. 25 trials per target per model (the plan's 4-day cut from
  40), so 200 trials in total.
- **Folds:** the same 3 patient-grouped inner folds for both models, built from training patients
  only (seed 2000, distinct from the evaluation folds). **The test set was never used.**
- **Objective:** mean macro-F1 over the inner folds. Balanced accuracy and AUROC (one-vs-rest,
  macro) are recorded as secondary metrics.
- **Search spaces:** as in the plan; see Supp. table `r4_S3_hpo_search_space.tex`.
- **TabNet run:** two overnight runs on a laptop GPU (RTX 4050). One trial failed (out of memory)
  and was re-run; failed trials do not count toward the 25.
- **XGBoost formulation: ordinal.** Each target uses two binary models, P(y≥1) and P(y≥2), each
  with native per-target monotone constraints, so the predictions are monotone by construction.
  - Why not the usual 3-class softmax: with monotone constraints it is still **not** monotone in
    its predicted probabilities. We checked this on revision 4 models; the softmax result is not
    in a committed report, and can be reproduced with `train_r4_models.py --xgb-multiclass`.
    `tests/test_monotonicity.py::test_multiclass_xgboost_with_native_constraints_is_not_monotone`
    demonstrates the same effect on synthetic data.
- **Final evaluation of the winners:** repeated patient-grouped CV, 3 repeats × 3 folds = 9
  paired scores per target (the plan's cut from 5×5; `hpo_final_eval.py`), then **one** scoring
  on the held-out test set.
- **Statistics** (`model_comparison_stats.py`):
  - CV: Nadeau–Bengio corrected resampled t-test.
  - Test set: DeLong test for AUROC per class (one-vs-rest), and a paired bootstrap over patients
    (2,000 resamples) for macro-F1 and balanced accuracy.
  - Holm correction within each family (CV; test), over targets × metrics.
  - Effect sizes are reported with 95% CIs. Differences are XGBoost − TabNet.

### 2.2 Tuning results
Source: `artifacts/models/reports/hpo/hpo_summary.json`. Supp. table: `r4_S3_hpo_results.tex`.

Best mean macro-F1 over the 3 inner folds, 25 trials each:

| Target | TabNet | XGBoost |
|---|---|---|
| Sodium sensitivity | 0.401 | 0.418 |
| Potassium sensitivity | 0.416 | 0.422 |
| Protein restriction | 0.408 | 0.419 |
| Carbohydrate sensitivity | 0.503 | 0.507 |

TabNet's search was allowed to switch its isotonic monotonic input transform on or off. It kept
the transform **on for sodium and potassium** and turned it **off for protein and carbohydrate**.

### 2.3 Final comparison (tuned TabNet vs tuned XGBoost)
Source: `artifacts/models/reports/hpo/model_comparison_stats.csv` / `.json` (CV fold scores in
`final_cv_scores.csv`). Supp. table: `r4_model_comparison.tex`.

**Macro-F1** (difference = XGBoost − TabNet, with 95% CI and Holm-adjusted p):

| Target | CV TabNet | CV XGB | CV diff [95% CI] | p_Holm | Test TabNet | Test XGB | Test diff [95% CI] | p_Holm |
|---|---|---|---|---|---|---|---|---|
| Sodium | 0.394 | 0.416 | +0.022 [0.013, 0.031] | **0.005** | 0.389 | 0.421 | +0.032 [0.027, 0.038] | **0.007** |
| Potassium | 0.411 | 0.422 | +0.011 [0.003, 0.019] | 0.083 | 0.414 | 0.426 | +0.011 [0.007, 0.015] | **0.007** |
| Protein | 0.405 | 0.419 | +0.014 [−0.000, 0.028] | 0.323 | 0.405 | 0.413 | +0.008 [0.005, 0.012] | **0.007** |
| Carbohydrate | 0.502 | 0.507 | +0.005 [−0.003, 0.013] | 0.757 | 0.508 | 0.512 | +0.004 [−0.000, 0.009] | 0.318 |

**Other metrics, in brief**
- **AUROC:**
  - XGBoost is higher, or not different, everywhere **except protein**. There, TabNet is
    significantly better at separating the high-risk class (test AUROC high-vs-rest 0.657 vs
    0.610, diff −0.047 [−0.062, −0.032], p_Holm < 0.001).
  - TabNet's protein CV macro-AUROC is also higher: 0.698 vs 0.678, p_Holm < 0.001.
- **Balanced accuracy:**
  - **Protein:** TabNet is significantly better (CV −0.022, p_Holm 0.001; test −0.020,
    p_Holm 0.007).
  - **Potassium (test only):** XGBoost is better (+0.012, p_Holm 0.009).
  - **Elsewhere:** no difference.

**Suggested reading for the paper.** XGBoost has equal or higher macro-F1 on every target. The
gaps are small (0.004–0.032) and significant on both CV and test only for sodium. Protein is a
genuine trade-off: XGBoost wins on macro-F1, TabNet on balanced accuracy and high-risk detection.
**No target gives TabNet a significant macro-F1 advantage.** This is the "architecture is not the
limiting factor" result the plan anticipated.

---

## 3. Comparison analyses that changed

### 3.1 Table 6: deployed TabNet vs XGBoost reference
Source: `artifacts/models/reports/evaluation/gbm_test_summary.json`, `gbm_test_metrics_ci.csv`
(test, with bootstrap CIs) and `gbm_repeated_cv_summary.json` (CV).

The XGBoost reference is now the **ordinal** model with **per-target native monotone
constraints**. It uses the revision 3 Table 6 hyperparameters (`gbm_params.json`), not the
revision 4 tuned ones. TabNet here is the deployed model, so its column is unchanged from
revision 3.

| Target | TabNet macro-F1 | XGBoost macro-F1 (raw) | XGBoost macro-F1 (matched) | Rules macro-F1 | TabNet AUROC | XGBoost AUROC (raw) |
|---|---|---|---|---|---|---|
| Sodium | 0.390 | 0.408 | 0.408 | 0.371 | 0.756 | 0.760 |
| Potassium | 0.413 | 0.420 | 0.421 | 0.386 | 0.721 | 0.731 |
| Protein | 0.379 | 0.403 | 0.402 | 0.321 | 0.673 | 0.683 |
| Carbohydrate | 0.486 | 0.508 | 0.507 | 0.317 | 0.775 | 0.781 |

On 3×3 repeated CV, macro-F1 for TabNet vs XGBoost (raw) is:
- sodium 0.393 vs 0.403
- potassium 0.415 vs 0.420
- protein 0.382 vs 0.403
- carbohydrate 0.496 vs 0.503

- **What changes in the text:** revision 3 said XGBoost "reaches AUROC 0.68–0.78 and macro-F1
  0.38–0.50 … e.g. carbohydrate 0.501 vs 0.486; sodium AUROC 0.761 vs 0.756". The new values are:
  - macro-F1 0.403–0.508
  - AUROC 0.683–0.781
  - carbohydrate 0.508 vs 0.486
  - sodium AUROC 0.760 vs 0.756
- **Where to update:** Table 6, the paragraph citing it, and the README. The README still has the
  old figures.

### 3.2 Monotonicity: see Section 4.

### 3.3 TabNet vs XGBoost beyond accuracy
Source: `artifacts/models/reports/evaluation/tabnet_vs_xgb_downstream.json` and
`tabnet_vs_xgb_attribution.csv`.

This is the deployed TabNet against the **tuned ordinal XGBoost**.

**Portion ceilings** (3,000 test patients × 101 IFCT ingredients, against outcome-based "oracle"
ceilings): the two models are practically equivalent.

| Measure | TabNet | XGBoost |
|---|---|---|
| Within ±25% of the oracle ceiling | 79.1% | 79.4% |
| Same portion label as the oracle | 89.9% | 89.9% |
| "Allowed" where the oracle says "avoid" | 0% | 0% |

- Difference in % within ±25%: +0.29 points [0.08, 0.49] (patient bootstrap). Statistically
  detectable, clinically negligible.
- XGBoost vs TabNet ceilings: 98.7% within ±25% of each other, and 98.5% have the same label.
- Severity correlation between the models: 0.86 (protein) to 0.97 (potassium).
- Patient by patient, TabNet is closer to the oracle for 23.4%, XGBoost for 25.1%, and they tie
  for 51.4%.

**Attribution: the case for keeping TabNet**
- **Stability:** top-3 overlap under 5%-SD input noise (Jaccard).

  | | Sodium | Potassium | Protein | Carbohydrate |
  |---|---|---|---|---|
  | TabNet attention | 0.943 | 0.948 | 0.923 | 0.950 |
  | XGBoost TreeSHAP | 0.895 | 0.865 | 0.853 | 0.852 |

- **Faithfulness:** the share of patients for whom deleting the top-3 attributed features moves
  the prediction more than deleting 3 random features.

  | | Sodium | Potassium | Protein | Carbohydrate |
  |---|---|---|---|---|
  | TabNet | 92.4% | 79.9% | 73.6% | 77.4% |
  | XGBoost | 89.7% | 73.1% | 75.9% | 77.0% |

  TabNet is as faithful or more so on 3 of 4 targets; protein is the exception.
- **Cost** (one patient, all four targets, one CPU thread):

  | | TabNet | XGBoost |
  |---|---|---|
  | Prediction (median) | 19.9 ms | 16.2 ms |
  | Prediction with attribution (median) | 40.0 ms | 251.2 ms |
  | Model size | 0.87 MB | 92.9 MB (JSON) |

---

## 4. C2a: per-target monotonic constraints and the empirical check

### 4.1 The constraint table
File: `clinical-models/config/monotonic_constraints.json` (rationale for every non-zero cell).
Supp. table: `r4_S4_constraints.tex`.

| Feature | Sodium (BP) | Potassium | Protein (AKI) | Carbohydrate |
|---|---|---|---|---|
| sbp, dbp | + | 0 | 0 | 0 |
| serum_potassium | 0 | + | 0 | 0 |
| creatinine | 0 | + | + | 0 |
| egfr | 0 | − | − | 0 |
| hba1c, fbs | 0 | 0 | 0 | + |
| bmi, serum_sodium | 0 | 0 | 0 | 0 |

**Status: DRAFT, pending clinician review** (the plan's clinician slot 1).
- If the clinician changes any cell, the tuning, final CV, statistics and monotonicity checks
  must be rerun. That is about two nights of GPU time.
- The citations in the rationale field still need checking against the reference list.

### 4.2 Empirical monotonicity of the predictions
Script: `clinical-models/monotonicity_check.py`. Reports: `artifacts/models/reports/monotonicity/*.json|csv`.
Supp. table: `r4_S4_violations.tex`.

**Method.** For 2,000 held-out test patients, each constrained feature is swept over its 1st–99th
percentile (25 points) with all other features fixed. A violation is any step against the
required direction in the expected severity E[s] = Σ k·p_k (calibrated probabilities).

**% of patients with at least one violation, per model:**

| Target / feature | Deployed TabNet (old shared constraints) | TabNet, per-target constraints | Tuned TabNet | Tuned XGBoost (ordinal) |
|---|---|---|---|---|
| Sodium / sbp | 23.8 | 48.7 | 52.5 | 0.0 |
| Sodium / dbp | 77.2 | 85.0 | 84.1 | 0.0 |
| Potassium / serum_potassium | 12.8 | 43.5 | 35.1 | 0.0 |
| Potassium / creatinine | 67.5 | 59.4 | 81.1 | 0.0 |
| Potassium / egfr | 15.7 | 13.8 | 88.5 | 0.0 |
| Protein / creatinine | 76.8 | 64.1 | 100.0 | 0.0 |
| Protein / egfr | 91.5 | 99.2 | 85.0 | 0.0 |
| Carbohydrate / hba1c | 15.9 | 21.6 | 81.1 | 0.0 |
| Carbohydrate / fbs | 22.9 | 23.7 | 99.8 | 0.0 |

**Points for the text**
- TabNet's isotonic transform acts on the **inputs**, so it does not make the **predictions**
  monotone. This holds even with per-target constraints and the transform switched on (second
  column).
- Per decision 7, these violations are **reported, not fixed**.
- The deployed model's rates (first column) are the ones that describe the system as used.
- The ordinal XGBoost has **no** violations, by construction.
- The violation table includes the maximum violation size. Quote it alongside the percentages so
  the reader can see how large the effects are, not only how common.
- A regression test (`tests/test_monotonicity.py`) fails if the violation rate of the deployed
  TabNet, or of the untuned revision 4 TabNet and XGBoost, rises above the thresholds in
  `clinical-models/config/monotonicity_thresholds.json`. The tuned models have no thresholds yet.

---

## 5. C5 (model side): MIMIC-IV reproducibility

- `artifacts/mimic_output_checksums.json` holds file and content SHA-256 hashes, row counts and
  column lists for three files:
  - `data/derived/cohort_v3.1.parquet` (545,848 rows)
  - `split_v3.1.parquet` (372,286 rows)
  - `r4_test_predictions.parquet` (189,683 rows)
- **No row-level data is released** (PhysioNet DUA). A credentialed user regenerates the files
  from MIMIC-IV v3.1 and runs `python clinical-models/mimic_checksums.py --verify`.
- **Data-availability statement:** say exactly that. Scripts and checksums are released; MIMIC-IV
  case-level files are not, and are reproducible with credentialed access. Aggregate tables are
  released openly.
- **One-command regeneration:** `run_all.sh`, with stages `test`, `train`, `hpo`, `final`,
  `downstream` and `checksums`. Use `--skip-mimic` without PhysioNet access.
- The tuned XGBoost boosters (60 MB) are not committed. `train_r4_models.py` rebuilds them from
  `artifacts/models/reports/hpo/best_configs.json`. The tuned TabNet is committed in
  `artifacts/models_r4/tabnet_tuned`.

---

## 6. Manuscript and letter checklist (model side)

**Decisions to settle first**
- [ ] Title and framing (Section 1).
- [ ] How C2a is presented for the deployed model (Section 1).
- [ ] Clinician sign-off on the constraint table (Section 4.1).

**Methods**
- [ ] Replace the one-at-a-time TabNet tuning description (old Supp. S3) with the equal-budget
      Optuna search (Section 2.1).
- [ ] Describe the ordinal XGBoost formulation and why softmax was not used (Section 2.1).
- [ ] Describe the final evaluation and the statistical tests (Section 2.1).
- [ ] Describe the per-target constraint table and the ICE-based monotonicity check (Section 4).

**Results**
- [ ] New comparison table (Section 2.3; full version in the supplement).
- [ ] Updated Table 6 numbers and text (Section 3.1).
- [ ] Updated TabNet-vs-XGBoost downstream numbers (Section 3.3).
- [ ] Monotonicity violation results (Section 4.2).

**Discussion and limitations**
- [ ] Architecture is not the limiting factor; protein is a trade-off.
- [ ] TabNet's input transform does not guarantee monotone outputs, and the deployed model
      violates the per-target directions.
- [ ] The tuning budget was reduced (25 trials, 3 inner folds, 3×3 final CV), and only one
      tuning run was done per model.

**Supplement** (regenerate with `python clinical-models/export_r4_supplement.py`; the `.tex`
files are git-ignored, and `r4_supplement.json` is tracked)
- [ ] `r4_S3_hpo_search_space.tex` and `r4_S3_hpo_results.tex` replace old S3.
- [ ] `r4_S4_constraints.tex` and `r4_S4_violations.tex` replace old S4.
- [ ] `r4_model_comparison.tex` (full statistics).

**Response letter**
- [ ] **C1:**
  - Equal budget, same folds, test set untouched.
  - Corrected t-test, DeLong, bootstrap, Holm.
  - Result as in Section 2.3.
  - The architecture choice is justified by attribution stability, cost and size (Section 3.3),
    not by accuracy.
  - The risk model is pluggable in the code (`RISK_MODEL`).
- [ ] **C2a:**
  - Constraints are now per target, with rationale.
  - The empirical check shows TabNet's predictions are not monotone; this is reported per
    decision 7.
  - The ordinal XGBoost is monotone by construction.
- [ ] **C5:** checksums plus regeneration scripts for MIMIC-derived files.

**Numbers ledger:** the source file for each number is given in the heading of each table above.

**If M's changes touch budgets, the engine or the verifier**, rerun the analyses that use them.
These read the deployed TabNet, which itself does not change:
```
./run_all.sh downstream   # parameter/ceiling sensitivity, error propagation, recipe budget, use case, supplement
```
`downstream` also reruns `evaluate_model1` and `repeated_cv` (unchanged model, a few hours) and
the Table 6 XGBoost scripts (about 15 minutes).
