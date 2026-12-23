# Revision 4 status: what is done and what is left

Status on 2026-12-23, branch `revision-4` (4 commits not yet pushed). This covers Reviewer 2's comments
C1–C5. Details are in `revision4_plan.md` (the plan) and `revision4_manuscript_handover.md` (numbers for
the manuscript).

**Summary.** The code, the analyses and the reproducibility tooling are mostly done. What remains is
mainly people's work: writing the independent benchmark cases, the clinician reviews, a few decisions,
and the manuscript and response letter.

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
- The deployed model is the tuned ordinal XGBoost, monotone by construction. The Revision 3 TabNet is kept in `artifacts/models/_legacy_pre_revision4`.
- Every downstream result was regenerated: Table 9, sensitivity, error propagation, use case and recipe budgets.

**Left**
- [ ] New architecture-independent title, plus manuscript and letter text (G).
- [x] Robustness, footprint, attribution and disagreement now run on the deployed XGBoost (disagreement keeps TabNet as the comparison arm; attribution is TreeSHAP on a seeded 5,000-patient sample per target). Wired into `run_all.sh`.
- [ ] Old Table 6 no longer exists. Restructure it as in handover Sections 2.3 and 3.
- [x] Clean rebuild: retrained the tuned XGBoost from commit `0dcde60` (clean tree). Preprocessing and all eight boosters are byte-identical to the deployed ones, so only the manifest changed (`clinical_models_dirty: false`); no downstream result changes.
- [x] `README.md` updated to the deployed ordinal XGBoost (features, architecture, test table, TabNet comparison, artifacts, verifier, confirmation, input policy).

## C2: assumptions, monotonicity, budget traceability

**Done**
- Per-target monotonic constraints, checked empirically: 0% violations for the deployed model.
- `config/budget_provenance.json` (status of every budget cell) and `config/design_parameters.json` (19 parameters), with tests and supplement tables S5/S6.

**Left**
- [ ] Clinician sign-off on the constraint table and the budget provenance (clinician slot 1).
- [ ] D2 and D3.
- [x] Phosphorus 1,250 mg comment corrected to "FDA Daily Value (the adult RDA is 700 mg)".
- [ ] Manuscript text.

## C3: whole-recipe verifier and independent benchmark

**Done**
- `recipe_verifier.py` checks the whole recipe: steps, notes, serving suggestions, quantities in the text, salt anywhere, synonyms, units and negations. The app prompt is updated.
- Tests: every recipe route goes through the verifier; the 102 development verdicts are pinned; new foods are picked up from data.
- Development set (102 Revision 3 cases): 0 false acceptances and 0 false rejections. These cases were used while building the verifier, so they are not an independent test.
- Benchmark harness `verifier_benchmark_r4.py` (validate → freeze by hash → score with Wilson CIs), `benchmark_r4/AUTHOR_GUIDE.md`, and a blind packet of 20 real model drafts.
- Adequacy and feasibility evaluation (`recipe_adequacy_eval.py`).

**Left**
- [ ] **G or the clinician writes the benchmark cases** (at least 15 in each of 11 categories) and labels the 20 live drafts. M freezes them and scores them. This is the main open item for the reviewer.
- [ ] Optional: a second annotator on a blind subset.
- [ ] **Live 240-case evaluation with the real Groq model: running** (`recipe_verifier_eval_at_scale.py --run --out-dir ../artifacts/models/reports/recipe_verifier_eval_r4`). It resumes where it stopped: rerun the same command after a quota stop, then `--summarize --out-dir ...` and add the results to the ledger. No `--audit` pass yet, to save quota.
- [ ] D1.
- [ ] Clinician rates 20 recipes (clinician slot 3).
- [ ] Manuscript text.

## C4: ingredient confirmation and end-to-end validation

**Done**
- `ingredient_confirmation.py`:
  - confidence gating at 0.45 / 0.80;
  - curated look-alike groups plus the confusions the detector actually made;
  - "not sure" uses the strictest limit and the worst-case nutrients among the possible foods;
  - unsupported foods are blocked, never mapped silently.
- The API refuses unconfirmed detector items. Both frontends have the confirmation step.
- Detector class map: 21 of 26 classes map to IFCT, covering 21 of the 101 foods.
- Detector evaluation (`detector_eval.py`):

  | Set | Ingredient-level precision | Ingredient-level recall |
  |---|---|---|
  | Detector's own test split (not independent) | 0.954 | 0.952 |
  | Bangladesh test split (independent) | 0.123 | 0.006 |

- Simulated errors under scripted user models (`confirmation_error_eval.py`): recipes over the meal budget fall from 46.3% to 0% (always corrects), 5.0% (corrects 80%, else "not sure") and 25.0% (never corrects, "not sure").
- End-to-end image runs (`end_to_end_eval.py`), 475 images: no delivered recipe went over a budget except under blind confirmation or without the mechanism. On the independent images 80–87% of runs deliver no recipe.

**Left**
- [x] **Missing clinical inputs (plan item 5):** `config/missing_input_policy.json` + `app.apply_input_policy`. Age, sex and the three condition flags are required (HTTP 400); implausible or non-numeric values are refused (400). A missing lab gets a guideline value on the risk side (eGFR 45, or 30 with CKD; K 5.0; HbA1c 6.5/8.0 with DM; etc.), the stricter of that and the median is used per ingredient, and `input_warnings` is returned and shown in both UIs. MIMIC test admissions (n=1,000), all nine labs missing, ceilings >25% looser than with the measured values: 6.84% with median imputation (revision 3) vs 2.48% with the policy; labels looser 2.55% vs 0.38%; the price is 21.0% of ceilings >25% stricter. Tests: `tests/test_input_policy_and_conflicts.py`.
- [ ] Clinician: sign off the conservative values and condition overrides (`verify: true` entries in `missing_input_policy.json`).
- [x] **Conflicting constraints (plan item 6):** 11 scenarios in `recipe_total_budget_eval.py` Part C (severe CKD+HTN+DM with potassium- or phosphorus-dense foods only, single high-K food, hyperkalaemia, sum pressure, all excluded, only unsupported foods, exclusion leaves one food, all labs missing, required input missing): 11/11 safe (8 verified within the meal budget, 2 explained 422, 1 explained 400). Tests cover the same plus the no-feasible-combination 422.
- [ ] Optional: end-to-end runs with the real language model instead of the adversarial stand-in.
- [ ] D4, and two separate results subsections in the manuscript ("Complete pipeline (images)" vs "Manually provided ingredient lists"), with every table marked as one or the other.
- [ ] State the limits: partial class overlap, domain shift, scripted rather than real users. FoodSeg103 was dropped under the 4-day cut.

## C5: reproducibility package

**Done**
- `run_all.sh` regenerates everything in order (`--skip-mimic` for people without PhysioNet access). MIMIC outputs are released as scripts plus checksums only.
- Numbers ledger `artifacts/numbers_ledger.yaml` (180 entries) and `scripts/check_numbers.py`, run by tests and by `run_all.sh`.

**Left**
- [ ] Tag every number in the manuscript, supplement and letter: `\lnum{id}{value}` in LaTeX (preamble: `\newcommand{\lnum}[2]{#2}`), `value<!--num:id-->` in Markdown. `check_numbers.py --suggest` lists untagged values.
- [x] Supplement tables: S3–S6 (`export_r4_supplement.py`) and S7–S13 (`export_c34_supplement.py`: detector, confirmation, end-to-end, missing inputs, conflicts, adequacy, verifier development set) in `artifacts/models/reports/supplement/`, all compile. S13 is replaced by the frozen benchmark once it exists.
- [ ] Package the supplementary archive (zip of the tables, configs and ledger) once the manuscript numbers are final.
- [x] Attribution and licence notes: `DATA_SOURCES.md` (MIMIC-IV, IFCT 2017, Roboflow project, Bangladesh dataset, Groq model). Images are not redistributed.
- [ ] Resolve the three **to verify** items in `DATA_SOURCES.md` before release: weights trained on MIMIC-IV, the IFCT 101-food extract, and publishing logged LLM drafts.
- [ ] Package and **Zenodo release** (public: confirm before publishing).
- [ ] Push `revision-4` (from a Windows terminal: `git push origin revision-4`).
- [ ] Check the uncommitted change in the `bitebot-recipe-generator` submodule.

## Who does what next

| Owner | Next steps |
|---|---|
| **G** | Benchmark cases + live-draft labels; manuscript and letter (C1–C4); title; D1 and D4 with the clinician |
| **Clinician** | Constraint table and budget provenance sign-off; D1, D2; rate 20 recipes; optional second annotator |
| **M** | Freeze and score the benchmark; missing-inputs and conflicting-constraints items; live Groq rerun; TabNet-only analyses; clean rebuild; tag numbers; supplement archive; Zenodo (after confirmation) |

## How to check everything

```bash
python -m pytest tests -q                  # 91 tests
python scripts/check_numbers.py            # every reported number against its artifact
./run_all.sh downstream                    # regenerate all downstream results
```
