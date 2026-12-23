# Revision 4: Implementation Plan (Reviewer 2, Comments 1–5)

Status: plan with decisions settled, 2026-12-17. Branch: start `revision-4` from `revision-3`
once the uncommitted verifier-benchmark work is committed.

## Decisions (settled 2026-12-17)

Rule for every option: pick the easier one only when it is much easier and costs little quality.

| # | Decision | Choice |
|---|---|---|
| 1 | Title | **Change it.** The framework is presented as architecture-independent (C1). |
| 2 | Clinician time | **Available** for the monotonic table, budget sign-off, benchmark adjudication and recipe ratings. |
| 3 | Compute | **Own laptop GPU.** Use a reduced, resumable HPO budget (see C1). |
| 4 | Images | **No photography. Use public labelled datasets** (see C4). |
| 5 | Protein and potassium budgets | **Relabel only. No engine change.** Weight is not collected anywhere (`app.py` has no weight or height field), so weight-based protein would need a new intake field, frontend, API and tests, plus regenerating everything. The reviewer explicitly accepts "identified as computational design choices". |
| 6 | MIMIC case-level release | **Scripts plus output checksums.** Much easier than a PhysioNet derived-data release, and a credentialed user can still reproduce exactly. |
| 7 | Smaller simplifications | <ul><li>No third baseline model.</li><li>TabNet monotonicity violations are reported, not fixed with a post-hoc layer.</li><li>No real-user study in C4; scripted user models only.</li><li>New verifier benchmark sized at ≥20 cases per category, not 30.</li></ul> |

---

## 0. Bottom line

| Comment | Doable? | Main risk |
|---|---|---|
| C1 Architecture justification | **Yes.** | TabNet is very unlikely to beat XGBoost with a significant difference. Plan for the "architecture-independent" outcome, which means **changing the title**. |
| C2 Assumptions | **Yes**, as justification plus relabelling. | Clinical validity cannot be shown. Each value is either traced to a guideline or labelled a *computational design choice*. Retraining with per-target monotonicity means every downstream number is regenerated. |
| C3 Verifier | **Yes.** | The benchmark must be new and written by someone other than the verifier's developer. Otherwise the reviewer will (rightly) call it tuned to the test. |
| C4 End-to-end and robustness | **Mostly.** | End-to-end evaluation uses public labelled datasets. These overlap only partly with the detector's classes and differ in domain (cooked dishes, Bangladeshi produce). The result is valid only for the overlapping classes, and the paper must say so. |
| C5 Reproducibility | **Yes, with one legal limit.** | The MIMIC-IV data-use agreement forbids redistributing patient-level data, and case-level predictions on MIMIC count. These ship as scripts plus output checksums. Everything non-MIMIC is released openly. |

Deadline: **4 days**; see the 4-day schedule at the end for the cuts.
TabNet tuning (two overnight runs on the laptop GPU) is the critical path.

### Dependency order

```
C2a per-target monotonicity  ─┐
                              ├─> C1 tuning + stats ─> regenerate ALL downstream numbers ─┐
C2b budget traceability ──────┘                                                          │
C3 verifier rebuild ─> new independent benchmark ─> adequacy/feasibility study ──────────┤
C4 confirmation mechanism ─> image set ─> end-to-end eval ───────────────────────────────┤
                                                                                         v
                                        C5 numbers ledger + package + consistency audit ─> manuscript/letter
```

C2a must land **before** C1, because the reviewer will compare models trained with the
corrected constraints. C3 and C4 do not depend on the models and run in parallel.

---

## C1. Systematic hyperparameter search and statistical comparison

**The problem now.** `clinical-models/tune_tabnet.py` changes one setting at a time on CV
fold 0 only (Supp. Table S3). XGBoost was never tuned on an equal footing either.

### Tasks

1. **Equal-budget search for both models.** Write `clinical-models/hpo_search.py` with Optuna (TPE sampler, fixed seed).
   - The search uses the same grouped (by patient) CV folds the paper already uses. The held-out test set is never touched.
   - Both models get the same trial budget, e.g. 60 trials per target per model, with MedianPruner early stopping.
   - The objective is mean macro-F1 over the inner folds. Report AUROC and balanced accuracy as secondary metrics.
   - TabNet space: `n_d=n_a ∈ {8..64}`, `n_steps 3–10`, `gamma 1.0–2.0`, `lambda_sparse 1e-6–1e-2` (log), `lr 1e-3–3e-2` (log), `batch_size {1024,2048,4096}`, `virtual_batch_size {128,256,512}`, `mask_type {sparsemax, entmax}`, class balancing on/off, monotonic transform on/off.
   - XGBoost space: `max_depth 2–10`, `eta`, `min_child_weight`, `subsample`, `colsample_bytree`, `lambda`, `alpha`, `n_estimators` with early stopping, and class weighting on/off. Native `monotone_constraints` come from C2a.
2. **Nested evaluation of the winners.** Retrain each model's best configuration with repeated grouped CV (reuse `repeated_cv.py`: 5 folds × 5 repeats = 25 paired scores), then score once on the held-out test set.
3. **Statistical tests.** Write `clinical-models/model_comparison_stats.py`.
   - **Paired CV scores:** Nadeau–Bengio corrected resampled t-test. Plain t-tests on CV folds are invalid, and the reviewer may know this.
   - **Test set:** DeLong test for AUROC per class, and a paired bootstrap (2,000 resamples by patient) for macro-F1 and balanced accuracy.
   - **Multiple targets:** Holm correction across the 4 targets × metrics.
   - **Effect sizes:** report them with 95% CIs, not just p-values.
   - **Downstream:** rerun `tabnet_vs_xgb_downstream.py` with the tuned models (ceiling agreement within ±25% and portion-label agreement, with CIs).
4. **Decide, and make the decision explicit.**
   - If TabNet is not significantly better on any target (likely), retitle, e.g. *"A Model-Agnostic, Guideline-Constrained Framework for Disease-Based Dietary Portion Recommendation"*. TabNet and XGBoost become interchangeable risk estimators behind one interface. Rewrite the objectives and the contribution list so they credit the framework (risk estimator → bounded portion engine → recipe-level verifier), not TabNet.
   - Keep TabNet's measured advantages (model size, attention stability) as properties, not as the justification.
   - Code: make the risk estimator a pluggable interface in `app.py`, with a config flag `RISK_MODEL=tabnet|xgboost`. Ship both models. A regression test checks that the full pipeline runs with either one.

### Outputs
`artifacts/models/reports/hpo/` with the Optuna studies (SQLite), all trial records, the best configs, the CV score matrices, the test results and the downstream comparison. These replace Supp. S3 with a full table plus search-space figures.

### Effort (laptop GPU)
2 days of code, then compute.
- **Budget:** 40 trials per target per model, 3 inner grouped folds, MedianPruner. Run XGBoost first because it is fast.
- **Fits:** TabNet needs 40 × 3 × 4 = 480 fits. At ~1–2 min per fit on a laptop GPU that is ~8–16 h, i.e. 1–2 overnight runs.
- **Resumable:** the Optuna study is stored in SQLite (`--storage sqlite:///...`), so an interrupted run picks up where it stopped.
- **Thermals:** the laptop must not sleep, and should be plugged in. Run one target per process so a crash loses little.
- Benchmark one fit first and adjust the trial count so the whole search fits in ~2 nights.
- The fold count is the same for both models, so the comparison stays fair.

---

## C2. Justify the mathematical and nutritional assumptions

**The problem now.**
- `build_monotonic_constraints(features)` (`clinical-models/train_model1.py:527`) takes no target argument, so all four targets get identical directions. That is exactly what Supp. S4 shows, and it is indefensible (BMI → hyperkalaemia? serum sodium → hyperglycaemia?).
- For TabNet the "monotonicity" is an isotonic transform of the **inputs**. It does not guarantee that the **predictions** are monotone.

### C2a. Per-target monotonic constraints

1. Write a per-target constraint table, physiology-justified, with one citation per non-zero cell. Draft for the clinician co-author to review:

   | Feature | BP (sodium) | Hyperkalaemia (K) | AKI (protein) | Hyperglycaemia (carb) |
   |---|---|---|---|---|
   | sbp, dbp | + | 0 | 0 | 0 |
   | serum_potassium | 0 | + | 0 | 0 |
   | creatinine | 0 | + | + | 0 |
   | egfr | 0 | − | − | 0 |
   | hba1c, fbs | 0 | 0 | 0 | + |
   | bmi | 0 (or + w/ ref) | 0 | 0 | 0 (or + w/ ref) |
   | serum_sodium | 0 | 0 | 0 | 0 |

   Where the physiology is ambiguous, use **0** (unconstrained) and say why.
2. Change `build_monotonic_constraints(features, target)`. Apply it to the TabNet isotonic transform and to XGBoost's native `monotone_constraints`. Retrain.
3. **Verify monotonicity of the final predictions empirically.** Write `clinical-models/monotonicity_check.py`.
   - For each target and each constrained feature, take ~2,000 test patients, sweep the feature over its observed 1st–99th percentile range with the others held fixed (ICE curves), and compute the expected risk score `E[severity] = Σ k·p_k`.
   - Report the fraction of patients with any violation, and the maximum violation size.
   - Expected: XGBoost has 0 violations by construction. TabNet may not.
   - If TabNet shows violations, report them honestly. No post-hoc fix layer, per decision 7.
4. Add a regression test that fails if the violation rate rises above a stated threshold.

### C2b. Budget traceability

1. Write `clinical-models/config/budget_provenance.json`. For each of the 40 budget cells (8 rows × 5 nutrients), record: value, source guideline, year, section/table/page, the quoted recommendation, and status (`guideline-exact` / `guideline-range-midpoint` / `design-choice`).
   Honest note: several current values will not trace cleanly. Examples:
   - **KDOQI 2020** gives protein in **g/kg/day** (0.55–0.6 for CKD 3–5 non-diabetic, 0.6–0.8 diabetic), not a fixed 42 g.
   - **Potassium:** KDOQI 2020 says "individualise". The 2,000 mg figure is common practice, not a guideline number.
   - **Carbohydrate:** ADA does not set a fixed daily maximum.
2. **Relabel; do not change the engine** (decision 5).
   - Every cell without an exact guideline number is marked `design-choice` in the provenance file, in Supp. Table S5 and in the manuscript.
   - For protein, state the guideline form (g/kg/day) and the body weight the fixed value implies: 42 g ÷ 0.6 g/kg ≈ 70 kg reference adult.
   - Add a limitation paragraph: the budgets ignore body weight, CKD stage within CKD, dialysis status and serum potassium. Individualising them is future work.
   - The clinician co-author signs off on the provenance table.
3. Add a test that every cell has a provenance entry, and that the code values equal the provenance values.

### C2c. Sigmoid, severity thresholds, meal allocation

Add one manuscript table, "Design parameters". For each parameter it gives: the value, its role, its source or rationale, and its status.
- L, K, s0 (sigmoid)
- the 0.05 floor
- the severity tier cut-points
- the 300 g cap
- the one-third meal share
- the 5% tolerance (if still used)

Nearly all of these get the status **"computational design choice; no clinical validity claimed"**.
- The sigmoid's justification is mathematical only: monotone, bounded, smooth, and with an interpretable midpoint.
- The one-third share is the conventional 3-meal split. Also run 25/35/40% splits (breakfast/lunch/dinner) as a sensitivity row. Say explicitly that sensitivity analysis is **not** validity, which is the reviewer's point.

### Cascade

After C2a/C2b, rerun **everything** that depends on the models or budgets:
- `evaluate_model1.py`, `repeated_cv.py`, `baselines_gbm.py`
- `parameter_sensitivity.py`, `ceiling_sensitivity.py`
- `error_propagation_eval.py`, `recipe_total_budget_eval.py`
- `tabnet_vs_xgb_downstream.py`, `usecase_report.py`, `export_supplement_tables.py`

Script it as one `make all` target (see C5).

---

## C3. A verifier that checks the whole recipe

**The problem now.** `recipe_verifier.py` (deployed) parses only the ingredient list. Its own docstring says so. Benchmark: 11 false acceptances (7 of them in `steps_conflict`, 4 in `exclusion`) and 16 false rejections (mostly `synonym` and `units`).

**Already built and unused.** `clinical-models/json_recipe_verifier.py` already checks steps (`quantity_in_steps_over_ceiling`, `unattributed_quantity`, `non_allowed_ingredient_mentioned`, `excluded_term` anywhere, unit conversion, neutral items with caps). It lacks recipe-level totals.

### Tasks

1. **Structural prevention, the main fix.**
   - The LLM must return JSON `{title, ingredients:[{id, name, grams}], steps:[{text, uses:[ingredient ids]}]}` (Groq JSON mode).
   - Steps may refer to ingredients only by listed id.
   - **Any** food word, quantity or unit in step text that is not attributable to a listed ingredient at no more than its listed grams is a rejection.
   - The user sees a recipe **rendered from the verified JSON**, not raw LLM text, so nothing unverified can reach them.
2. **Merge the two verifiers** into one `recipe_verifier.py`:
   - JSON verifier checks;
   - recipe-level totals (existing `check_totals`);
   - jointly feasible ceilings;
   - a contradiction check: the same ingredient with different quantities in the list and the steps → reject;
   - "add more / to taste / as required" for any restricted item → reject;
   - an IFCT-wide food lexicon plus a synonym/regional-name table (Hindi and English) for mention detection;
   - a sound unit table.
   Delete the legacy path from `app.py`.
3. **Completeness, enforced by construction and by test.**
   - The single delivery function returns either a verified recipe object or a 422. The type makes an unverified recipe unrepresentable.
   - A test walks every route that returns a recipe, including the template fallback and the cache, and asserts the verifier ran.
4. **Reliability when recipes are added.** Write `tests/test_verifier_regression.py`, which runs the full benchmark (old 102 + new cases) and fails on any change in a verdict. A new recipe or ingredient added to the system must go through the same path. Add a test that adds a new IFCT ingredient and checks that the verifier picks it up from data, not from hard-coded lists.
5. **Fix false rejections too.** Specificity 0.60 is also a weakness: expand the synonyms and fix unit parsing. Do this only against the **old** 102 cases, which now become the development set.
6. **New independent benchmark (held-out test set).**
   - Written by someone who did not write the verifier: a teammate plus the clinician co-author. Use the case-type spec from `verifier_benchmark_cases.py`, but not its code or its cases.
   - Aim for ≥20 cases per category × ~12 categories ≈ 240 recipes. Make it more realistic by including ~60 real Groq outputs. At n=20 the per-category Wilson CIs are wide (about ±20 points); state that.
   - Ground truth: two independent annotators. Report Cohen's κ. Disagreements are adjudicated by the clinician.
   - Freeze (hash) the benchmark **before** running the verifier on it, and commit the hash first. This proves we did not tune to it.
   - Report per category: n, sensitivity, specificity, false acceptance and false rejection rates with Wilson 95% CIs. Report overall figures too, and list **every** failure case with its reason.
7. **Nutritional adequacy and practical feasibility of jointly scaled recipes.** Write `clinical-models/recipe_adequacy_eval.py`. Over the 240 synthetic cases × 8 comorbidity combinations, report:
   - **Adequacy:** per-meal energy vs a floor (e.g., ≥ 25–30% of estimated daily energy from Mifflin–St Jeor × activity), and protein vs a minimum (not just a maximum).
   - **Feasibility:** every ingredient ≥ a minimum usable amount (e.g., ≥ 10 g, ≥ 30 g for a staple), ≥ 3 non-neutral ingredients, presence of a staple, and the distribution of the scaling factor.
   - **Practicality:** the clinician co-author rates a stratified sample of ~40 generated recipes on a 1–5 scale (cookable, realistic portions, culturally plausible).
   - If adequacy fails in a meaningful share of cases (likely for CKD + HTN + T2DM), report it, and add a minimum-energy check that returns "infeasible: needs dietitian" instead of a starvation recipe.

---

## C4. Ingredient confirmation, error handling, and true end-to-end validation

**The problem now.** `/api/detect` (`app.py:484`) returns Roboflow classes with no confirmation step and no use of the detector's confidence. Simulated substitution errors gave 46.45% of recipes over the meal budget.

### Mechanism (`clinical-models/ingredient_confirmation.py`, plus the UI)

1. **Confidence gating.**
   - Detections ≥ τ_high are pre-filled but must still be ticked by the user.
   - Detections between τ_low and τ_high are shown as "please confirm", with the top-3 alternatives.
   - Detections < τ_low are dropped and listed as "not recognised".
   - **Nothing reaches the portion engine unconfirmed.** The API rejects any request that lacks a `confirmed: true` flag per ingredient.
2. **Confusable-pair rule.** Pre-compute visually confusable IFCT pairs whose nutrient profiles differ a lot (e.g., the dal varieties, potato vs sweet potato, paneer vs tofu). These always require explicit confirmation, whatever the confidence.
3. **Conservative fallback for anything left uncertain.** If the user picks "not sure", the ingredient gets the **minimum ceiling across its top-k candidates**, and the verifier sums nutrients using the **worst-case nutrient vector across those candidates**. This bounds the error whenever the true food is among the candidates.
4. **Unsupported ingredients** (not in IFCT): block them with a message and suggest the nearest supported item, which needs confirmation. They are never silently mapped.
5. **Missing clinical inputs.** A required-field list blocks the request. For optional fields there are explicit conservative defaults (e.g., missing eGFR → treat as CKD stage 3 for budget purposes), and the UI and response show a warning.
6. **Conflicting constraints.** These are already handled by HTTP 422 with an explanation. Add tests and report the cases.

### Evaluation

1. **Simulated errors.** Rerun `error_propagation_eval.py` **with** the mechanism under three user models: the user always corrects flagged items, corrects with probability p ∈ {0.5, 0.8}, or never corrects (worst case, so only the conservative fallback protects). Report the meal-budget violation rate (46.45% → ?), silent propagation (target: 0 unconfirmed ingredients downstream), and exclusion leaks.
2. **Representative errors from the real detector, using public labelled datasets** (decision 4).
   - **Step 0: get the detector's class list.** It is the Roboflow project `ingredient-detection-5uzov` (version 5). Fetch the classes from the project page or API, and map each class to an IFCT item.
   - **Set A, in-distribution:** the held-out test split of the detector's own Roboflow dataset, if public. Report it, but label it as **not independent**.
   - **Set B, independent with boxes:** the *Vegetable Object Detection Dataset from Bangladesh* (Mendeley, 3,534 images, 22 classes, Pascal VOC boxes). This is South Asian produce, the closest match to our use case.
   - **Set C, independent, mixed dishes:** *FoodSeg103* (7,118 images, 103 ingredient classes, pixel masks, Apache 2.0). Convert masks to boxes and present labels. It contains cooked and plated food, so it is a harder, shifted domain.
   - Optional extra: the Mendeley *Vegetable Recognition Dataset* (8 Indian vegetables). It is classification only, so use it for whole-image recall.
   - **Evaluation:**
     - Evaluate only on classes in both the detector and the dataset, and report the coverage (how many of our IFCT items each set covers).
     - Metrics: per-image ingredient-set precision and recall, the real confusion pairs, and the distribution of real confidences, which sets τ_low and τ_high.
     - Check each dataset's licence before release; ship only mapping files and IDs if redistribution is not allowed.
   - This also gives the detector evaluation Revision 3 said was "not done".
3. **Complete-pipeline validation.** Sample images from sets B and C and build a synthetic patient for each. Run image → detection → confirmation (scripted user models only) → risk models → ceilings → LLM → verifier → delivered recipe.
   - Score each delivered recipe against the **ground-truth** ingredients.
   - Report % delivered, % 422, and any delivered recipe violating the truth-based budget (target 0), with and without the confirmation mechanism.
   - State the limits: partial class overlap, domain shift, and no real users.
4. **Keep the reporting separate.** The manuscript gets two clearly separate results subsections and tables: "Complete pipeline (images)" and "Manually provided ingredient lists". Every existing table gets a column or footnote saying which one it is.

---

## C5. Reproducibility package

1. **Numbers ledger.** Write `artifacts/numbers_ledger.yaml`. Every number in the manuscript, supplement and response letter gets an ID → artifact file → JSON key or CSV cell → the generating script and commit.
   - Write `scripts/check_numbers.py`, which extracts each number from the `.tex` and `.md` (tag numbers as `\num{id}{value}` or match by regex) and checks it against the ledger and the artifacts.
   - CI fails on any mismatch. This mechanically fixes "correct all inconsistencies".
2. **One-command regeneration.** A `Makefile` or `run_all.sh` runs every analysis in dependency order with fixed seeds and pinned `requirements-train.txt`, with a `--skip-mimic` mode for people without PhysioNet access.
3. **Package contents** (tagged release `v4.0-revision4` → Zenodo DOI):
   - benchmark recipes (old dev set + new frozen test set, with hashes);
   - both annotators' labels, κ, adjudications;
   - clinician assessments (recipe ratings, the κ subset);
   - synthetic evaluation scenarios;
   - generated recipes (raw LLM output + verified JSON + verdicts);
   - per-recipe nutrient calculations;
   - HPO studies and configs;
   - sensitivity analyses;
   - error-propagation case-level results;
   - the image-set labels and detections (images too, if we own them);
   - evaluation scripts;
   - `pytest` JUnit XML and coverage output;
   - the full ledger.
4. **MIMIC-derived case-level predictions** (decision 6). These cannot go on Zenodo.
   - Ship the scripts that regenerate them from MIMIC-IV v3.1, plus SHA-256 checksums of our output files, so a credentialed user can confirm an exact match.
   - Ship aggregate tables openly.
   - Say so in the data-availability statement.
5. **Supplementary archive.** Rebuild it to include the tables that support every main result, not just the 5 tables we submitted last time. Point each table to the ledger IDs.
6. **Final consistency pass.** Run `check_numbers.py` over the manuscript, the supplement and the response letter. Also diff the released code's constants (budgets, sigmoid params, thresholds) against the manuscript tables.

---

## 4-day schedule (deadline: 4 days)

The workstream sections above describe the full version. Under a 4-day deadline they are cut as follows.

**Cuts to fit 4 days:**
- **C1:**
  - 25 trials per target per model, not 40;
  - final comparison on repeated 3-fold × 3 CV (9 paired scores), not 5 × 5;
  - DeLong + bootstrap on the test set unchanged.
- **C3:**
  - new benchmark at ≥15 cases per category (~180), with wide per-category CIs stated;
  - clinician rates 20 recipes, not 40.
- **C4:**
  - one independent dataset (Bangladesh vegetables, already has boxes) plus the detector's own test split;
  - FoodSeg103 dropped (mask-to-box conversion and domain shift cost a day) and listed as future work.
- **C5:**
  - the numbers ledger covers every number in the abstract, results tables and response letter, not every number in the text;
  - Zenodo DOI through the GitHub release integration.

## Task split: G and M

**G** has the training-heavy work: everything that retrains or re-scores the risk models, and the regeneration of every model-dependent number. **M** has everything else.

- Claude writes most of the code for both.
- The clinician takes 3 short slots. M books them.

### G: models, tuning, statistics, regeneration

| Day | Tasks | Output |
|---|---|---|
| 1 | <ul><li>Commit the pending `revision-3` work; create the `revision-4` branch.</li><li>C2a: per-target `build_monotonic_constraints(features, target)` (draft table above); wire it into the TabNet isotonic transform and XGBoost `monotone_constraints`.</li><li>Retrain both models on the deployed configuration; smoke-test `app.py` with each (`RISK_MODEL=tabnet\|xgboost`). **Hand the retrained models to M by end of day.**</li><li>Write `hpo_search.py` (Optuna, SQLite storage, 3 grouped folds, 25 trials); time one TabNet fit.</li><li>**Start HPO overnight**: XGBoost all 4 targets first, then TabNet.</li></ul> | retrained models; per-target constraint table; running Optuna studies |
| 2 | <ul><li>Check the overnight run; restart anything that died.</li><li>`monotonicity_check.py`: ICE sweeps, violation rate per target and feature, for both models.</li><li>Regression test on the monotonicity violation rate.</li><li>`model_comparison_stats.py`: corrected resampled t-test, DeLong, paired bootstrap, Holm.</li><li>**TabNet HPO, second night.**</li></ul> | monotonicity report; stats script tested on the XGBoost results |
| 3 | <ul><li>Stop HPO by mid-morning; take the best configs.</li><li>Final repeated 3 × 3 CV + held-out test for both models; run the stats.</li><li>Rerun `tabnet_vs_xgb_downstream.py`.</li><li>Write the `Makefile` / `run_all.sh` and **regenerate every model-dependent number**: `evaluate_model1`, `repeated_cv`, `baselines_gbm`, `parameter_sensitivity`, `ceiling_sensitivity`, `error_propagation_eval`, `recipe_total_budget_eval`, `usecase_report`, `export_supplement_tables`.</li><li>**Hand the regenerated artifacts to M by end of day.**</li></ul> | `artifacts/models/reports/hpo/`; stats tables; all regenerated reports |
| 4 | <ul><li>New Supp. tables: S3 (full HPO), S4 (per-target constraints + violation rates), stats table.</li><li>Produce MIMIC output checksums for the package.</li><li>Support M's consistency check on model numbers.</li></ul> | supplement tables; checksums |

### M: verifier, robustness, assumptions, reproducibility, paper

| Day | Tasks | Output |
|---|---|---|
| 1 | <ul><li>C3: merge `json_recipe_verifier.py` with recipe totals into one `recipe_verifier.py`. JSON schema with steps that refer to ingredient ids, a contradiction check, an IFCT lexicon with synonyms, recipes rendered from verified JSON. Remove the legacy path from `app.py`.</li><li>Completeness test (every recipe-returning route goes through the verifier) + regression test harness.</li><li>Send the benchmark case spec to the benchmark author (see exception 1).</li><li>C2b: `budget_provenance.json` (40 cells) + design-parameter table.</li><li>**Clinician slot 1:** review the monotonic table (from G) and budget provenance.</li></ul> | merged verifier + tests; provenance file; case spec sent |
| 2 | <ul><li>Fix verifier false rejections (synonyms, units) against the old 102 cases only.</li><li>C4: fetch the detector class list; download the Bangladesh set; class mapping to IFCT; run the detector on it and on the detector's own test split (precision, recall, confusions, confidences).</li><li>`ingredient_confirmation.py`: confidence gating, confusable pairs, conservative fallback, unsupported-item blocking, missing-input handling; API rejects unconfirmed ingredients.</li><li>**Freeze and hash the new benchmark by end of day.**</li><li>**Clinician slot 2:** adjudicate the benchmark labels.</li></ul> | detector evaluation; confirmation mechanism; frozen benchmark |
| 3 | <ul><li>Run the frozen benchmark: per-category metrics, Wilson CIs, failure list.</li><li>`recipe_adequacy_eval.py` (energy and protein floors, minimum amounts, scaling-factor distribution).</li><li>Using G's day-1 models: simulated-error rerun with the confirmation mechanism (3 user models); end-to-end image runs.</li><li>Ledger + `check_numbers.py`.</li><li>**Clinician slot 3:** rate 20 recipes.</li></ul> | benchmark results; adequacy results; C4 results; ledger |
| 4 | <ul><li>Manuscript: new title, objectives and contributions; C2 tables; C3 and C4 sections, with complete-pipeline and manual-list results kept separate; results sections using G's regenerated numbers.</li><li>Response letter C1–C5.</li><li>`check_numbers.py` passes on the manuscript, the supplement and the letter.</li><li>Package: tag `v4.0-revision4` → Zenodo DOI; rebuilt supplementary archive; final PDF.</li></ul> | submission files |

### Handoffs (G → M)
- **End of day 1:** the retrained models. M's C4 runs and the adequacy evaluation need them.
- **Day 1:** the per-target constraint table, for clinician slot 1.
- **End of day 3:** all regenerated reports, HPO results and statistics. M writes results from them on day 4.

### Two recommended exceptions to the split
1. **Who writes the new benchmark cases.** The reviewer requires an independent benchmark. If M builds the verifier and also writes its test cases, the benchmark is no longer independent. **Recommended:** G writes the cases (~180, from M's spec) during days 1–2, while the models train in the background. The clinician adjudicates. If G cannot, the clinician writes them.
2. **Load balance.** M's list is much longer than G's. G has spare time on day 4. **Recommended:** G drafts the response-letter sections and manuscript paragraphs for C1 and C2a, since G produced those results. M edits and integrates.

**Fallbacks if something slips:**
- **TabNet HPO doesn't finish by day 3 morning:** use the completed trials. Report the trial count honestly. XGBoost is complete, and with the new title the conclusion does not depend on TabNet winning.
- **Benchmark writing falls behind:** freeze whatever exists at the end of day 2. Fewer cases with honest CIs is better than an unfrozen set.
- **End-to-end image runs fail:** report the detector evaluation plus the simulated-error evaluation. Do **not** call it complete-pipeline validation.
- **Regenerated numbers shift a lot after retraining:** this is the biggest manuscript risk. Run `make all` on day 3 at the latest so day 4 is only writing.
