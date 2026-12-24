# Revision 4 status: what is done and what is left

Status on 2026-12-24, branch `revision-4` (5 commits not yet pushed once this one is in). This covers Reviewer 2's comments
C1–C5. Details are in `revision4_plan.md` (the plan) and `revision4_manuscript_handover.md` (numbers for
the manuscript).

**Summary.** All the code, analyses and reproducibility tooling that M can do alone are done. The live
Groq run is complete. What remains is people's work: the independent
benchmark cases, the clinician sign-offs and reviews, four decisions, the manuscript and response letter, and
the release.

## Decisions needed first

| # | Decision | Who | Why it matters |
|---|---|---|---|
| D1 | **Meal adequacy:** in most cases the largest compliant meal falls short of the energy and protein floors (median about 250 kcal; 24–32% of cases reach 25% of daily energy; about 6% with CKD). Add an "infeasible: needs dietitian" response, which would refuse about 75% of requests, or report it as a limitation? | G + clinician | C3 adequacy text; possibly app behaviour |
| D2 | **Potassium 4,700 mg is superseded** (IOM 2004 → NASEM 2019: 3,400 mg men / 2,600 mg women). The plan keeps the engine and relabels only. Confirm, and word it in the paper. | Clinician | C2 traceability |
| D3 | **The Revision 3 letter's claim about the 150 g carbohydrate value** (`ckd_dm`, `ckd_htn_dm`) is inaccurate. Correct it in the new letter. | M + G | Letter accuracy |
| D4 | **Detector framing:** it works on its own data but fails on independent images (precision 0.12, recall 0.006 on the Bangladesh test split). Present the image path as a prototype protected by confirmation, not as a validated input. | G + M | C4 claims |

## C1: architecture justification

**Done**
- Equal-budget tuning (25 trials per target per model) and the statistical comparison: Nadeau–Bengio test, DeLong test and bootstrap, with Holm correction.
- The deployed model is the tuned ordinal XGBoost, monotone by construction. The Revision 3 TabNet is kept in `artifacts/models/_legacy_pre_revision4`; the tuned TabNet in `artifacts/models_r4/tabnet_tuned`.
- Every downstream result regenerated: Table 9, sensitivity, error propagation, use case and recipe budgets.
- Robustness, attribution, footprint and disagreement now run on the deployed XGBoost (disagreement keeps TabNet as the comparison arm; attribution is TreeSHAP on a seeded 5,000-patient sample per target). All in `run_all.sh`.
- Footprint: 61 MB of boosters, median 164 ms per patient for all four targets with attributions (CPU, 1 thread), model load 6.6 s.
- **Clean rebuild:** retrained from commit `0dcde60` with a clean tree. Preprocessing and all eight boosters are byte-identical to the deployed ones; the manifest now records `clinical_models_dirty: false`. No result changed.
- `README.md` describes the deployed model (features, architecture, test table, TabNet comparison, artifacts, verifier, confirmation, input policy).

**Left**
- [ ] New architecture-independent title, plus manuscript and letter text (G).
- [ ] Old Table 6 no longer exists. Restructure it as in handover Sections 2.3 and 3 (G).

## C2: assumptions, monotonicity, budget traceability

**Done**
- Per-target monotonic constraints, checked empirically: 0% violations for the deployed model.
- `config/budget_provenance.json` (status of every budget cell) and `config/design_parameters.json` (19 parameters), with tests and supplement tables S5/S6.
- Phosphorus 1,250 mg comment corrected to "FDA Daily Value (the adult RDA is 700 mg)".

**Left**
- [ ] Clinician sign-off on the constraint table and the budget provenance (clinician slot 1).
- [ ] D2 and D3.
- [ ] Manuscript text (G).

## C3: whole-recipe verifier and independent benchmark

**Done**
- `recipe_verifier.py` checks the whole recipe: steps, notes, serving suggestions, quantities in the text, salt anywhere, synonyms, units and negations. The app prompt is updated.
- Tests: every recipe route goes through the verifier; the 102 development verdicts are pinned; new foods are picked up from data.
- Development set (102 Revision 3 cases): 0 false acceptances and 0 false rejections. These cases were used while building the verifier, so they are not an independent test (supplement table S13 until the benchmark replaces it).
- Benchmark harness `verifier_benchmark_r4.py` (validate → freeze by hash → score with Wilson CIs), `benchmark_r4/AUTHOR_GUIDE.md`, and a blind packet of 20 real model drafts.
- Adequacy and feasibility evaluation (`recipe_adequacy_eval.py`, table S12).

- **Live evaluation with the real Groq model** (`openai/gpt-oss-120b`, 240 cases, `reports/recipe_verifier_eval_r4/`): first drafts failing 17/240 (7.1%, 95% CI 4.5–11.1%; Revision 3: 12.1%); delivered 223 verified first time, 17 after regeneration, 0 templates; 0/1,389 delivered quantities over a ceiling, 0 recipes over the meal budget. In the ledger and handover Section 5.3b.

**Left**
- [ ] **G or the clinician writes the benchmark cases** (at least 15 in each of 11 categories) and labels the 20 live drafts. M then freezes and scores them. This is the main open item for the reviewer.
- [ ] Optional: a second annotator on a blind subset.
- [ ] Optional: the `--audit` pass on the live run (an independent model-mediated re-check; uses quota).
- [ ] D1.
- [ ] Clinician rates 20 recipes (clinician slot 3).
- [ ] Manuscript text (G).

## C4: ingredient confirmation, end-to-end validation, missing inputs, conflicts

**Done**
- `ingredient_confirmation.py`:
  - confidence gating at 0.45 / 0.80;
  - curated look-alike groups plus the confusions the detector actually made;
  - "not sure" uses the strictest limit and the worst-case nutrients among the possible foods;
  - unsupported foods are blocked, never mapped silently.
- The API refuses unconfirmed detector items. Both frontends have the confirmation step.
- Detector class map: 21 of 26 classes map to IFCT, covering 21 of the 101 foods.
- Detector evaluation (`detector_eval.py`, table S7):

  | Set | Ingredient-level precision | Ingredient-level recall |
  |---|---|---|
  | Detector's own test split (not independent) | 0.954 | 0.952 |
  | Bangladesh test split (independent) | 0.123 | 0.006 |

- Simulated errors under scripted user models (`confirmation_error_eval.py`, table S8): recipes over the meal budget fall from 46.3% to 0% (always corrects), 5.0% (corrects 80%, else "not sure") and 25.0% (never corrects, "not sure").
- End-to-end image runs (`end_to_end_eval.py`, table S9), 475 images: no delivered recipe went over a budget except under blind confirmation or without the mechanism. On the independent images 80–87% of runs deliver no recipe.
- **Missing clinical inputs** (`config/missing_input_policy.json`, `app.apply_input_policy`, table S10):
  - Age, sex and the three condition flags are required (HTTP 400); implausible or non-numeric values are refused (400).
  - A missing lab gets a guideline value on the risk side (eGFR 45, or 30 with CKD; K 5.0; HbA1c 6.5, or 8.0 with DM; etc.). The stricter of that and the median is used per ingredient. `input_warnings` is returned and shown in both UIs.
  - On 1,000 MIMIC test admissions with all nine labs missing, ceilings more than 25% looser than with the measured values: 6.84% with median imputation (Revision 3) vs 2.48% with the policy; looser labels 2.55% vs 0.38%. The price: 21.0% of ceilings more than 25% stricter.
- **Conflicting constraints** (`recipe_total_budget_eval.py` Part C, table S11): 11 scenarios (severe CKD+HTN+DM with only potassium- or phosphorus-dense foods, a single high-K food, hyperkalaemia, sum pressure, all excluded, only unsupported foods, an exclusion leaving one food, all labs missing, a required input missing). 11/11 safe: 8 verified within the meal budget, 2 explained 422, 1 explained 400.
- Tests: `tests/test_ingredient_confirmation.py`, `tests/test_input_policy_and_conflicts.py`.

**Left**
- [ ] Clinician sign-off on the conservative lab values and condition overrides (`verify: true` entries in `missing_input_policy.json`).
- [ ] D4, and two separate results subsections in the manuscript ("Complete pipeline (images)" vs "Manually provided ingredient lists"), with every table marked as one or the other (G).
- [ ] State the limits: partial class overlap, domain shift, scripted rather than real users. FoodSeg103 was dropped under the 4-day cut.
- [ ] Optional: end-to-end runs with the real language model instead of the adversarial stand-in.

## C5: reproducibility package

**Done**
- `run_all.sh` regenerates everything in order (`--skip-mimic` for people without PhysioNet access). MIMIC outputs are released as scripts plus checksums only.
- Numbers ledger `artifacts/numbers_ledger.yaml` (202 entries) and `scripts/check_numbers.py`, run by tests and by `run_all.sh`. The handover doc has 44 tagged numbers, all matching.
- Supplement tables S3–S6 (`export_r4_supplement.py`) and S7–S13 (`export_c34_supplement.py`) in `artifacts/models/reports/supplement/`, all compile.
- Licence and attribution notes: `DATA_SOURCES.md` (MIMIC-IV, IFCT 2017, Roboflow project, Bangladesh dataset, Groq model). Images are not redistributed.

**Left**
- [ ] Tag every number in the manuscript, supplement and letter once G has written them: `\lnum{id}{value}` in LaTeX (preamble: `\newcommand{\lnum}[2]{#2}`), `value<!--num:id-->` in Markdown. `check_numbers.py --suggest` lists untagged values.
- [ ] **Decide the two "action needed" items in `DATA_SOURCES.md`** (checked 2026-12-23):
  - MIMIC-trained weights are in the public GitHub repo and the Hugging Face Space, but PhysioNet says derived models should be shared only on PhysioNet under the same agreement. Move them to PhysioNet credentialed access, or get PhysioNet's written OK. Keep them out of Zenodo meanwhile.
  - IFCT 2017 is © NIN, and electronic reproduction needs NIN's written permission; `ifct_database.csv` is public. Request permission, or ship only the extraction script.
  - Groq drafts: low risk (gpt-oss-120b is Apache 2.0); re-check the terms at release.
- [ ] Package the supplementary archive (tables, configs, ledger) once the manuscript numbers are final.
- [ ] **Zenodo release** (public: confirm before publishing).
- [ ] Push `revision-4` from a Windows terminal: `git push origin revision-4`.
- [ ] Check the uncommitted change in the `bitebot-recipe-generator` submodule (yours, untouched).

## Who does what next

| Owner | Next steps |
|---|---|
| **G** | Benchmark cases + live-draft labels; manuscript and letter (C1–C4); title; Table 6 restructure; D1 and D4 with the clinician |
| **Clinician** | Sign-offs: constraint table, budget provenance, missing-input values; D1, D2; rate 20 recipes; optional second annotator |
| **M** | Freeze and score the benchmark when delivered; tag manuscript numbers; `DATA_SOURCES.md` checks; supplement archive; push; Zenodo (after confirmation) |

## How to check everything

```bash
python -m pytest tests -q                  # 100 tests
python scripts/check_numbers.py            # every reported number against its artifact
./run_all.sh downstream                    # regenerate all downstream results
```
