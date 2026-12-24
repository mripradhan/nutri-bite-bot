# Revision 4: model-side results and the manuscript changes they need

For: M (manuscript, response letter, package). Model work by G (tuning, statistics, monotonicity).
Updated 2026-12-23 after the deployed model was switched to XGBoost (commit `e1ea823` and later on
`revision-4`). Sections follow the revision 4 plan (Reviewer 2, comments C1–C5). This file covers C1,
C2a, every model-dependent downstream result, and the MIMIC part of C5. C2b, C3, C4 and the rest of C5
are M's workstreams.

Every number below is read from a committed file. The source file is named with each table, so the
numbers ledger can point at it directly.

---

## 1. Read this first: the deployed model is now XGBoost

**What is deployed.** The **tuned ordinal XGBoost** (`artifacts/models`, promoted from
`artifacts/models_r4/xgboost_tuned`) is the deployed risk model for all four targets. `app.py`
serves it by default.

**What it replaced.** The revision 3 TabNet is kept, byte-identical, in
`artifacts/models/_legacy_pre_revision4`. It is not deployed.

**What it is compared against.** The **tuned TabNet** (`artifacts/models_r4/tabnet_tuned`), tuned
under the same budget as XGBoost. `RISK_MODEL=tabnet` serves it.

**Why the switch** (use this in the paper and the letter):
1. **Accuracy.** The equal-budget tuning and the statistical comparison (Section 2) show no target on
   which TabNet has a significant macro-F1 advantage. XGBoost is equal or better everywhere.
2. **Monotonicity.** Per-target monotonicity of the **predictions** (Section 4) holds by construction
   for the ordinal XGBoost: 0% violations. It does not hold for any TabNet variant, because TabNet's
   isotonic transform acts on its inputs only.
   - For a portion system, "higher risk never allows more food" is the property that matters.
   - The requirement was made explicit in this revision, in response to the reviewer. Say so; do not
     present it as an original design criterion.
3. **Consequence.** The framework is presented as architecture-independent. Plan decision 1 (new
   title) stands. TabNet stays in the paper as the evaluated alternative.

**What follows for the manuscript**
- **Every number that comes from the deployed model changed and has been regenerated.** This covers
  Model 1 metrics, Table 9 (ceilings), parameter sensitivity, error propagation, the use case and
  recipe budgets. Most moved by under one percentage point (Section 5).
- **The use case (Section 5 of the paper) changes materially:** the tiers differ on three of the four
  targets.
- **Old Table 6** (deployed TabNet vs a revision 3 XGBoost reference) **no longer exists.** It is
  replaced by Section 3 (deployed XGBoost vs rules) plus Section 2.3 (tuned vs tuned).
- **TabNet's repeated CV against the rules** (`repeated_cv.py`) is no longer rerun. Repeated CV now
  comes from the tuned-vs-tuned comparison (3×3, Section 2.3). If the paper needs repeated CV of the
  deployed model against the rules, that is a separate run.
- **Still to settle:** clinician sign-off on the constraint table (Section 4.1). If any direction
  changes, tuning and everything after it must be rerun.

---

## 2. C1: systematic tuning and statistical comparison

### 2.1 What was done (methods text)
- **Search:** Optuna, TPE sampler with a fixed seed, MedianPruner (`clinical-models/hpo_search.py`).
- **Budget:** the same for both models: 25 trials per target per model, 200 in total. This is the
  plan's 4-day cut from 40.
- **Folds:** the same 3 patient-grouped inner folds for both models, built from training patients
  only (seed 2000, distinct from the evaluation folds). **The test set was never used.**
- **Objective:** mean macro-F1 over the inner folds. Balanced accuracy and macro AUROC (one-vs-rest)
  are recorded as secondary metrics.
- **Search spaces:** as in the plan; see Supp. table `r4_S3_hpo_search_space.tex`.
- **Hardware:** TabNet ran over two overnight runs on a laptop GPU (RTX 4050). One trial failed (out
  of memory) and was re-run; failed trials do not count toward the 25.
- **XGBoost formulation: ordinal.**
  - Each target uses two binary models, P(y≥1) and P(y≥2), each with native per-target monotone
    constraints.
  - Class probabilities are [1−P1, P1−min(P2,P1), min(P2,P1)], so E[severity] = P1 + min(P2,P1) is
    monotone. Calibration is a per-model logit shift, which is monotone too.
  - Why not the usual 3-class softmax: native constraints do not make its expected severity monotone
    (all class scores are pushed the same way). This is reproducible with
    `train_r4_models.py --xgb-multiclass`, and shown on synthetic data by
    `tests/test_monotonicity.py::test_multiclass_xgboost_with_native_constraints_is_not_monotone`.
- **Final evaluation of the winners:** repeated patient-grouped CV, 3 repeats × 3 folds = 9 paired
  scores per target (`hpo_final_eval.py`), then **one** scoring of the saved tuned models on the
  held-out test set.
- **Statistics** (`model_comparison_stats.py`):
  - CV: Nadeau–Bengio corrected resampled t-test.
  - Test: DeLong test per class (one-vs-rest AUROC), and a paired patient-level bootstrap (2,000
    resamples) for macro-F1 and balanced accuracy.
  - Holm correction within each family (CV; test), over targets × metrics.
  - Effect sizes with 95% CIs. Differences are XGBoost − TabNet.
- **Reproducibility note for the methods or supplement.**
  - The deployed XGBoost was rebuilt from `best_configs.json` with xgboost 3.2.0 (the pinned version)
    on an RTX 3050 Ti. It is committed, and rebuilds byte-identically on that machine.
  - A rebuild on G's RTX 4050 differed by up to 0.001 macro-F1, from GPU arithmetic.
  - All numbers here are for the committed model.

### 2.2 Tuning results
Source: `artifacts/models/reports/hpo/hpo_summary.json`. Supp. table: `r4_S3_hpo_results.tex`.

Best mean macro-F1 over the 3 inner folds, 25 trials each:

| Target | TabNet | XGBoost |
|---|---|---|
| Sodium sensitivity | 0.401 | 0.418 |
| Potassium sensitivity | 0.416 | 0.422 |
| Protein restriction | 0.408 | 0.419 |
| Carbohydrate sensitivity | 0.503 | 0.507 |

TabNet's search was allowed to switch its isotonic monotonic input transform on or off. It kept the
transform **on for sodium and potassium** and turned it **off for protein and carbohydrate**.

### 2.3 Final comparison (tuned TabNet vs tuned XGBoost)
Source: `artifacts/models/reports/hpo/model_comparison_stats.csv` / `.json`. CV fold scores are in
`final_cv_scores.csv`. Supp. table: `r4_model_comparison.tex`.

**Macro-F1** (difference = XGBoost − TabNet, with 95% CI and Holm-adjusted p):

| Target | CV TabNet | CV XGB | CV diff [95% CI] | p_Holm | Test TabNet | Test XGB | Test diff [95% CI] | p_Holm |
|---|---|---|---|---|---|---|---|---|
| Sodium | 0.394 | 0.416 | +0.022 [0.013, 0.031] | **0.005** | 0.389 | 0.420 | +0.032 [0.026, 0.037] | **0.007** |
| Potassium | 0.411 | 0.422 | +0.011 [0.003, 0.019] | 0.083 | 0.414 | 0.424 | +0.010 [0.006, 0.014] | **0.007** |
| Protein | 0.405 | 0.419 | +0.014 [−0.000, 0.028] | 0.323 | 0.405 | 0.414 | +0.010 [0.006, 0.013] | **0.007** |
| Carbohydrate | 0.502 | 0.507 | +0.005 [−0.003, 0.013] | 0.757 | 0.508 | 0.513 | +0.005 [0.001, 0.009] | 0.150 |

**Other metrics, in brief** (test unless stated)
- **AUROC:**
  - Of the 12 per-class DeLong tests, XGBoost is significantly higher on 7, lower on 1, and not
    different on 4.
  - **Protein is the exception:** TabNet is significantly better at separating the high-risk class
    (high-vs-rest 0.657 vs 0.611, diff −0.046 [−0.061, −0.031], p_Holm < 0.001).
  - TabNet's protein CV macro-AUROC is also higher: 0.698 vs 0.678, p_Holm < 0.001.
  - New since the earlier draft: on sodium, XGBoost is also slightly better for the moderate class
    (+0.004 [0.001, 0.006], p_Holm 0.025).
- **Balanced accuracy:**
  - **Protein:** TabNet is significantly better (CV −0.022, p_Holm 0.001; test −0.020, p_Holm 0.007).
  - **Potassium (test):** XGBoost is better (+0.010 [0.004, 0.016], p_Holm 0.007).
  - **Elsewhere:** no difference.

**Suggested reading for the paper.**
- XGBoost has equal or higher macro-F1 on every target.
- The gaps are small (0.005–0.032). They are significant on both CV and test only for sodium, and on
  test also for potassium and protein.
- Protein is a genuine trade-off: XGBoost wins on macro-F1, TabNet on balanced accuracy and high-risk
  detection. State this as a limitation of the deployed model.
- **No target gives TabNet a significant macro-F1 advantage.**

---

## 3. The deployed model on the held-out test set (replaces old Table 6 / Model 1 metrics)
Source: `artifacts/models/reports/evaluation/summary.json`, `metrics_ci.csv` (patient-cluster
bootstrap, 1,000 resamples), `subgroups.csv` and `confusion_matrices.csv`. Reliability plots:
`reliability_*.png`.

| Target | n | XGBoost macro-F1 [95% CI] | Rules macro-F1 | XGBoost − rules [95% CI] | XGBoost bal. acc. | Rules bal. acc. | XGBoost AUROC [95% CI] |
|---|---|---|---|---|---|---|---|
| Sodium | 40,645 | 0.420 [0.413, 0.428] | 0.371 | [0.041, 0.057] | 0.518 | 0.458 | 0.758 [0.750, 0.765] |
| Potassium | 49,803 | 0.424 [0.419, 0.431] | 0.386 | [0.034, 0.043] | 0.488 | 0.464 | 0.732 [0.725, 0.739] |
| Protein | 49,705 | 0.414 [0.409, 0.420] | 0.321 | [0.087, 0.100] | 0.479 | 0.359 | 0.678 [0.671, 0.685] |
| Carbohydrate | 49,530 | 0.513 [0.507, 0.519] | 0.317 | [0.189, 0.202] | 0.538 | 0.425 | 0.780 [0.774, 0.785] |

- **Calibration (ECE), balanced scores → calibrated:** sodium 0.100 → 0.029, potassium 0.162 → 0.010,
  protein 0.155 → 0.022, carbohydrate 0.149 → 0.022.
- **India-weighted macro-F1:** sodium 0.442, potassium 0.428, protein 0.423, carbohydrate 0.507.
- **Revision 3 TabNet, for the letter:** macro-F1 0.390 / 0.413 / 0.379 / 0.486 and AUROC 0.756 /
  0.721 / 0.673 / 0.775. The deployed model is better on every target.
- **README:** it still carries the revision 3 figures, so update it.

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

**Status: DRAFT, pending clinician review.**
- If the clinician changes any cell, the tuning, final CV, statistics, the deployed model and every
  downstream analysis must be rerun. That is about two nights of GPU time plus a few hours.
- The citations in the rationale field still need checking against the reference list.

### 4.2 Empirical monotonicity of the predictions
Script: `clinical-models/monotonicity_check.py`. Reports: `artifacts/models/reports/monotonicity/*.json|csv`.
Supp. table: `r4_S4_violations.tex`.

**Method.**
- **Patients:** 2,000 held-out test patients, sampled with seed 0 after sorting by
  (subject_id, hadm_id), so every machine checks the same patients.
- **Sweep:** each constrained feature is swept over its 1st–99th percentile (25 points), with all
  other features fixed.
- **Violation:** any step against the required direction in the calibrated expected severity
  E[s] = Σ k·p_k.

**% of patients with at least one violation (max violation size in brackets):**

| Target / feature | **Deployed XGBoost** (tuned, ordinal) | Rev. 3 TabNet (shared constraints) | TabNet, per-target constraints | Tuned TabNet |
|---|---|---|---|---|
| Sodium / sbp | **0.0** | 23.6 (0.39) | 46.8 (0.45) | 52.7 (0.42) |
| Sodium / dbp | **0.0** | 77.4 (0.18) | 86.3 (0.36) | 83.2 (0.22) |
| Potassium / serum_potassium | **0.0** | 12.3 (0.25) | 43.2 (0.25) | 34.2 (0.48) |
| Potassium / creatinine | **0.0** | 66.3 (0.46) | 60.4 (0.57) | 81.4 (0.59) |
| Potassium / egfr | **0.0** | 17.0 (0.22) | 12.9 (0.34) | 88.4 (1.02) |
| Protein / creatinine | **0.0** | 80.6 (0.21) | 62.9 (0.26) | 100.0 (0.46) |
| Protein / egfr | **0.0** | 91.8 (0.43) | 99.3 (0.46) | 85.7 (0.64) |
| Carbohydrate / hba1c | **0.0** | 13.6 (0.50) | 19.7 (0.42) | 81.4 (0.69) |
| Carbohydrate / fbs | **0.0** | 21.5 (0.53) | 21.5 (0.58) | 99.9 (0.78) |

The violation size is on the 0–2 expected-severity scale.

**Points for the text**
- TabNet's isotonic transform acts on the **inputs**, so it does not make the **predictions**
  monotone, even with per-target constraints and the transform switched on.
- This is the measured reason the deployed model is the ordinal XGBoost (Section 1).
- **Regression tests:** `tests/test_monotonicity.py` fails if any model's violation rate rises above
  `clinical-models/config/monotonicity_thresholds.json`.
  - Deployed and tuned XGBoost: limit exactly 0.
  - TabNet models: the measured rate + 2 points.
- **Numbers differ slightly from the earlier draft.** That draft sampled patients without sorting, so
  G's machine and the current one checked different patients. The table above is the reproducible
  version.

---

## 5. Downstream results with the deployed XGBoost (all regenerated)
Every analysis below was rerun with `./run_all.sh downstream`. Revision 3 values (deployed TabNet) are
given for the response letter.

### 5.1 Ceiling agreement with the observed-outcome ceilings (Table 9)
Source: `artifacts/models/reports/evaluation/ceiling_sensitivity_summary.json`
(`part_b.scenarios.*.nutrient_bound_pairs`). 3,000 test admissions × 101 ingredients = 190,749
nutrient-bound pairs.

| Scenario | Within ±25% | Too permissive (>25%) | Too restrictive | Same label | "Allowed" where oracle "avoid" |
|---|---|---|---|---|---|
| **XGBoost (deployed)** | **79.3%<!--num:t9_xgboost_within25-->** (rev. 3 TabNet 79.0) | 20.1%<!--num:t9_xgboost_permissive--> (19.6) | 0.6% (1.4) | 89.9%<!--num:t9_xgboost_same_label--> (89.8) | 0% |
| Guideline rules | 50.8%<!--num:t9_rules_within25--> | 8.5% | 40.7% | 77.2% | 0% |
| No personalisation (constant) | 44.1%<!--num:t9_constant_within25--> | 13.1% | 42.9% | 74.0% | 0% |

The rules and constant rows are identical to revision 3, which confirms that only the risk model
changed.

### 5.2 Sigmoid parameter sensitivity (Section 3.6)
Source: `artifacts/models/reports/parameter_sensitivity/summary.json`. L, K and s0 were each varied by
±20%, on 1,000 test admissions. Revision 3 values in brackets.

| Measure | Range |
|---|---|
| Median ceiling factor vs default | 0.80–1.20 (same) |
| Portion label changed | 3.2–12.1% (3.2–11.7) |
| Within ±25% of oracle | 77.3<!--num:sig_within25_min-->–80.7%<!--num:sig_within25_max--> (76.9–80.8) |
| Rules within ±25% | 49.2–52.9% (same) |
| Advantage over rules | +27.0<!--num:sig_adv_rules_min--> to +29.0<!--num:sig_adv_rules_max--> points (+26.6 to +29.1) |

Meal-share part: unchanged (every case over budget at full ceilings for shares 0.25–0.40; 0 infeasible).

### 5.3 Error propagation
Source: `artifacts/models/reports/error_propagation/summary.json`. Revision 3 values in brackets.

**Simulated substitution errors** (240 cases, 1,410 errors):
- **Shown ceiling vs true ceiling:**
  - within ±25%: 58.8% (58.1)
  - more permissive: 21.6% (21.8)
  - more restrictive: 19.6% (20.1)
- **True ceiling 0 g, but a non-zero ceiling shown:** 46.7% of 15 (same).
- **Exclusion leaks:** 7 of 15 (same).
- **Template recipe eaten with the true food:**
  - **over the meal budget in 46.3%<!--num:ep_over_meal_budget--> (46.45)**
  - over the true food's own ceiling in 4.0% (4.4)
  - among the over-budget cases: median overage 6.8%, 90th percentile 29.9%, maximum 103.7%; 15.3%
    are more than 25% over
- **Over budget, by nutrient:** potassium 424, protein 231, phosphorus 88, carbohydrate 75, sodium 0.

**Omission and spurious detections** (maximum change in the other ceilings):
- omission: 83.4 g (83.1)
- spurious: 69.1 g (101.3)

**Missing clinical inputs** (1,000 test admissions; ceilings compared with those from the measured values).
Revision 4 adds an input policy (C4, plan item 5; `clinical-models/config/missing_input_policy.json`):
age, sex and the three condition flags are required, implausible values are refused, and a missing lab gets
a guideline value on the risk side (e.g. eGFR 45, or 30 with CKD) instead of the healthy training median;
the stricter of the two ceilings is used, and the response lists every assumed value.

| Missing | Ceilings >25% more permissive: median (rev 3) | with the policy | >25% more restrictive with the policy | Labels looser: median | with the policy |
|---|---|---|---|---|---|
| eGFR only | 4.74%<!--num:mi_median_egfr_perm--> | 2.24%<!--num:mi_cons_egfr_perm--> | 19.74%<!--num:mi_cons_egfr_restr--> | 1.55%<!--num:mi_median_egfr_looser--> | 0.37%<!--num:mi_cons_egfr_looser--> |
| All nine labs | 6.84%<!--num:mi_median_all_perm--> | 2.48%<!--num:mi_cons_all_perm--> | 21.04%<!--num:mi_cons_all_restr--> | 2.55%<!--num:mi_median_all_looser--> | 0.38%<!--num:mi_cons_all_looser--> |

- All other single inputs: ≥99% within ±25% under both.
- No Avoid → Allowed flips under either.
- Reading: the policy trades looser ceilings for stricter ones. The permissive cases that remain are patients
  whose measured eGFR is below the conservative value. The values need the clinician's sign-off.

### 5.3b Live recipe generation with the whole-recipe verifier (C3; replaces the Revision 3 240-case figures)
Source: `artifacts/models/reports/recipe_verifier_eval_r4/summary.json` (`recipe_verifier_eval_at_scale.py`).
240<!--num:live_n_cases--> synthetic cases (24 profiles × 10 ingredient sets, 72 with exclusions, 30 per
condition stratum), real `openai/gpt-oss-120b` through the unmodified `/api/generate-recipe` route, run over
2026-12-23/24 (two API keys; same model throughout).
- **First draft failed the verifier:** 17<!--num:live_first_fail_n--> of 240, 7.1%<!--num:live_first_fail_pct-->
  (95% CI 4.5<!--num:live_first_fail_ci_lo-->–11.1%<!--num:live_first_fail_ci_hi-->). Causes: a food not in the
  list 13<!--num:live_fail_not_in_list--> (mostly "serve with" items or synonyms of unlisted foods), a quantity not
  attributable to a listed ingredient 3, an addition without a quantity 1. No first-draft quantity exceeded its
  ceiling, and no first draft exceeded the meal budget.
- **Delivered:** 223<!--num:live_verified_first--> verified first time, 17<!--num:live_verified_regen--> after
  regeneration, 0<!--num:live_template--> template fallbacks (95% upper bound 1.6%<!--num:live_template_ci_hi-->).
- **In delivered recipes:** 0<!--num:live_delivered_violations--> of 1389<!--num:live_delivered_quantities-->
  quantities over a ceiling; 0<!--num:live_over_meal_budget--> recipes over the meal budget.
- **Compared with Revision 3** (old ingredient-list-only verifier): 29/240 first drafts failed (12.1%). The new
  verifier is stricter, yet fewer drafts fail, because the prompt now states the whole-recipe rules.
- **Caveat for the text:** delivered recipes pass the verifier by construction, so "0 violations delivered" is
  not independent evidence. The independent evidence is the frozen benchmark, still to come.

### 5.4 Recipe-level budgets
Source: `artifacts/models/reports/recipe_total_budget_eval/summary.json`.
- **Unchanged:** 240/240 cases over a meal budget with every ingredient at its ceiling, and **0/240**
  after jointly feasible scaling.
- **Small changes in the per-nutrient breakdown before scaling** (cases over the meal budget):
  - protein: 227 (224)
  - carbohydrate: 179 (174)
  - phosphorus: 233 (232)

**Conflicting constraints** (C4, plan item 6; Part C of `recipe_total_budget_eval.py`):
11<!--num:conflict_n_scenarios--> scenarios: severe CKD+HTN+DM with only potassium- or phosphorus-dense foods,
a single high-potassium food, hyperkalaemia, sum pressure, all foods excluded, only foods missing from IFCT,
an exclusion that leaves one food, every lab missing, and a required input missing.
**11<!--num:conflict_n_safe--> ended safely:** 8 verified recipes within the meal budget, 2 explained HTTP 422
refusals and 1 explained HTTP 400. `tests/test_input_policy_and_conflicts.py` also covers the "no feasible
combination" 422.

### 5.5 Use case (paper Section 5): rewrite needed
Source: `artifacts/models/reports/usecase_report.json|md`, `usecase_table.tex`.

| Target | Rev. 3 TabNet tier (severity) | **XGBoost tier (severity)** | Guideline rules | Top attributions (XGBoost, TreeSHAP) |
|---|---|---|---|---|
| Sodium | high (0.60) | **moderate (0.47)** | high | sbp 0.45, dbp 0.12, has_htn 0.11 |
| Potassium | moderate (0.61) | **high (0.53)** | high | serum_potassium 0.36, creatinine 0.22, fbs 0.12 |
| Protein | high (0.43) | **moderate (0.22)** | high | has_ckd 0.28, fbs 0.27, creatinine 0.09 |
| Carbohydrate | low (0.13) | **low (0.16)** | moderate | fbs 0.26, hba1c 0.19, has_dm 0.19 |

- The tier is the argmax of the balanced scores, and the severity comes from the calibrated
  probabilities. So a "high" tier can come with a lower severity than a "moderate" one. Explain this
  in the text, as revision 3 did.
- The gram ceilings are in the `.md` and `.tex` files. Phosphorus is the binding constraint for the
  protein foods.
- fbs is the second-ranked attribution for protein restriction. A reader may question it, so note
  that attributions describe the model, not physiology.

---

## 6. TabNet vs XGBoost beyond accuracy (tuned TabNet vs the deployed XGBoost)
Source: `artifacts/models/reports/evaluation/tabnet_vs_xgb_downstream.json`,
`tabnet_vs_xgb_attribution.csv`.
- The XGBoost here is the **deployed artifact, scored as saved** (not refitted).
- The TabNet is the **tuned** TabNet.

**Portion ceilings** (3,000 test patients × 101 ingredients, vs the oracle ceilings): practically
equivalent.

| Measure | Tuned TabNet | Deployed XGBoost |
|---|---|---|
| Within ±25% of oracle | 79.1% | 79.3% |
| Same portion label as oracle | 89.9% | 89.9% |
| "Allowed" where oracle "avoid" | 0% | 0% |

- **XGBoost − TabNet difference in % within ±25%:** +0.16 points [−0.05, 0.35]. **Not significant.**
  The earlier draft had +0.29 [0.08, 0.49].
- **Model vs model:** 98.7% of ceilings within ±25% of each other; 98.6% with the same label.
- **Severity correlation:** 0.82 (protein) to 0.96 (carbohydrate).
- **Patient by patient:** TabNet closer 25.1%, XGBoost 22.7%, tie 52.2%.

**Attribution**
- **Stability:** top-3 overlap (Jaccard) under 5%-SD input noise. TabNet is more stable on all four
  targets.

  | | Sodium | Potassium | Protein | Carbohydrate |
  |---|---|---|---|---|
  | TabNet attention | 0.945 | 0.904 | 0.909 | 0.988 |
  | XGBoost TreeSHAP | 0.904 | 0.876 | 0.863 | 0.851 |

- **Faithfulness:** % of patients for whom deleting the top-3 attributed features moves the
  prediction more than deleting 3 random ones.

  | | Sodium | Potassium | Protein | Carbohydrate |
  |---|---|---|---|---|
  | TabNet | 86.4% | 63.3% | 70.2% | 85.7% |
  | XGBoost | 88.5% | 70.9% | 75.9% | 79.6% |

  **This reversed from the earlier draft**, which used the revision 3 TabNet. XGBoost is now the more
  faithful on 3 of 4 targets; TabNet only on carbohydrate. **Do not claim TabNet is more faithful.**
- **Cost:** one patient, all four targets, one CPU thread, i7-12700H laptop.

  | | Tuned TabNet | Deployed XGBoost |
  |---|---|---|
  | Prediction (median) | 27.2 ms | 21.8 ms |
  | Prediction with attribution (median) | 52.8 ms | 170.8 ms |
  | Model size | 0.99 MB | 63.3 MB (JSON) |

  These timings differ from the earlier draft's because of the machine. Name the CPU in the paper.

**Suggested reading.**
- TabNet's measured advantages are stability of explanations, size and speed with explanations.
- XGBoost's are accuracy, guaranteed monotonicity and more faithful attributions.
- The ceilings are the same.

---

### 6.x Revision 3 analyses now rerun on the deployed XGBoost
Robustness, attribution, footprint and disagreement used to describe the revision 3 TabNet. All four now run on
the deployed model (`run_all.sh` downstream).
- **Measurement-noise sweep** (`reports/robustness/noise_sweep.csv`): prediction flip rate at 1× the assumed
  imprecision SD, by target: sodium 0.105<!--num:rob_noise1_flip_na-->, potassium 0.090<!--num:rob_noise1_flip_k-->, protein 0.094<!--num:rob_noise1_flip_prot-->, carbohydrate 0.070<!--num:rob_noise1_flip_carb-->.
- **Missing data** (`missing_data.csv`): with 3 labs removed, macro-F1 stays 0.383<!--num:rob_miss3_f1_na--> / 0.427<!--num:rob_miss3_f1_k--> / 0.415<!--num:rob_miss3_f1_prot--> / 0.502<!--num:rob_miss3_f1_carb-->
  (sodium / potassium / protein / carbohydrate). The rules cannot fire for up to 18.9%<!--num:rob_miss3_rules_fail_carb--> of patients
  (carbohydrate).
- **Attribution** (TreeSHAP, 5,000 test patients per target): each target's own condition flag or key lab
  ranks first. Sodium: has_htn, then SBP. Potassium: serum K, then creatinine. Protein: has_ckd.
  Carbohydrate: has_dm, then FBS.
- **Footprint** (`reports/deployment_footprint.json`): 61 MB of boosters, median 164 ms per patient for all
  four targets with attributions (p95 177 ms; CPU, 1 thread, WSL on the authors' laptop), model load 6.6 s,
  peak memory 912 MB.
- **Disagreement analysis:** arms are now "deployed" (XGBoost), "tabnet" (tuned) and "rules". See
  `reports/evaluation/disagreement_*`.

## 7. C5 (model side): MIMIC-IV reproducibility
- **Checksums:** `artifacts/mimic_output_checksums.json` holds file and content SHA-256 hashes, row
  counts and column lists for three files:
  - `data/derived/cohort_v3.1.parquet` (545,848 rows)
  - `split_v3.1.parquet` (372,286 rows)
  - `r4_test_predictions.parquet` (189,683 rows; refreshed for the rebuilt XGBoost)
- **No row-level data is released** (PhysioNet DUA). A credentialed user regenerates the files and
  runs `python clinical-models/mimic_checksums.py --verify`.
- **Data-availability statement:** say exactly that. Scripts and checksums are released; MIMIC-IV
  case-level files are not, and are reproducible with credentialed access. Aggregate tables are
  released openly.
- **One-command regeneration:** `run_all.sh`. Stages: `test`, `train`, `hpo`, `final`, `promote`,
  `rescore`, `downstream`, `checksums`; `--skip-mimic` runs without PhysioNet access.
- **What is committed:** the deployed XGBoost in `artifacts/models` and the tuned TabNet in
  `artifacts/models_r4/tabnet_tuned`.
  - `artifacts/models_r4/xgboost_tuned` is an untracked copy of the deployed model, which the
    `rescore` stage reads.
  - `train_r4_models.py --backend xgboost --configs .../best_configs.json --name-suffix _tuned`
    rebuilds it in about a minute.
- **Provenance caveat:** the deployed model's manifest records `clinical_models_dirty: true`. It was
  built while unrelated revision 3 verifier-benchmark edits were uncommitted in `clinical-models/`.
  Before submission, rebuild it from a clean checkout and confirm the hashes match, or disclose this.

---

## 8. Manuscript and letter checklist (model side)

**Decisions to settle first**
- [ ] Clinician sign-off on the constraint table (Section 4.1).
- [x] Title and framing: architecture-independent framework; deployed model XGBoost (Section 1).

**Methods**
- [ ] Equal-budget Optuna search, replacing old Supp. S3 (Section 2.1).
- [ ] The ordinal XGBoost formulation, and why softmax was not used (Section 2.1).
- [ ] Final evaluation and statistical tests (Section 2.1).
- [ ] Model-selection paragraph: the three criteria (monotone predictions, discrimination no worse,
      per-patient explanation), introduced in this revision (Section 1).
- [ ] The per-target constraint table and the ICE-based monotonicity check (Section 4).

**Results**
- [ ] The new comparison table (Section 2.3; full version in the supplement).
- [ ] The deployed-model table replacing old Table 6 / Model 1 metrics (Section 3).
- [ ] Monotonicity results (Section 4.2).
- [ ] Table 9, Section 3.6, error propagation, recipe budgets (Section 5.1–5.4).
- [ ] Rewrite of the use case (Section 5.5).
- [ ] The TabNet-vs-XGBoost beyond-accuracy paragraph (Section 6). The faithfulness claim is reversed.

**Discussion and limitations**
- [ ] Architecture is not the limiting factor. Protein is a trade-off, where TabNet detects
      high-risk patients better.
- [ ] TabNet's input transform does not guarantee monotone outputs. This is the measured reason for
      the switch.
- [ ] Reduced tuning budget (25 trials, 3 inner folds, 3×3 final CV), one tuning run per model.
- [ ] XGBoost explanations are less stable than TabNet's, and slower to compute.

**Supplement** (regenerate with `python clinical-models/export_r4_supplement.py`; the `.tex` files are
git-ignored and `r4_supplement.json` is tracked)
- [ ] `r4_S3_hpo_search_space.tex` and `r4_S3_hpo_results.tex` replace old S3.
- [ ] `r4_S4_constraints.tex` and `r4_S4_violations.tex` replace old S4.
- [ ] `r4_model_comparison.tex` (full statistics).
- [ ] The old TabNet hyperparameter and isotonic-sign tables (`export_supplement_tables.py`) are no
      longer produced for the deployed model.

**Response letter**
- [ ] **C1:**
  - equal budget, same folds, test set untouched;
  - the statistics used;
  - the result (Section 2.3);
  - the deployed model is now XGBoost, and the framework is architecture-independent;
  - the selection criteria;
  - TabNet kept as the evaluated alternative.
- [ ] **C2a:**
  - per-target constraints, with rationale;
  - empirical check of the predictions;
  - the deployed model has 0% violations; TabNet variants violate them, which is reported.
- [ ] **C5:** checksums and regeneration scripts for the MIMIC-derived files.

**Numbers ledger:** the source file for each number is given with each table above.

**If M's changes touch the budgets, the engine or the verifier**, rerun the analyses that use them:
```
./run_all.sh downstream   # rescore, evaluation, sensitivity, error propagation, comparison, recipe budget, use case, supplement
```
