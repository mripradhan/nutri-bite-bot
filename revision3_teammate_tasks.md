# Revision 3: tasks for a teammate

Work on branch `revision-3` (at or after commit `b776020`). Pull first. Run commands from the
repo root unless stated. Commit each task separately. Send the numbers listed under "Report back"
to whoever is drafting the response letter.

---

## Task 1: Live Groq check of the jointly feasible recipe ceilings

**Why.** The recipe endpoint now gives the language model per-ingredient maxima that already fit
the meal's nutrient budget (`recipe_verifier.joint_feasible_ceilings`). This was verified offline
only. We need real-model numbers for the paper.

**Before you start**
- `.env` in the repo root must contain `GROQ_API_KEY=...`.
- Python deps: `pip install -r requirements.txt -r requirements-train.txt`.
- The Groq account allows about 8,000 tokens per minute and has a daily cap. If the daily cap
  was used up, the run stops by itself and says so; just rerun the same command later.

**Run**
```
python3 clinical-models/recipe_verifier_eval_at_scale.py --run --per-stratum 2 --save-recipes --sleep 8 --out-dir artifacts/models/reports/recipe_verifier_eval_r3b
```
- 16 cases (2 per HTN/DM/CKD combination), roughly 60–100k tokens, 10–20 minutes.
- If it prints `Stopped at case N: QuotaExhausted`, rerun the **same command** later. It resumes
  and skips finished cases.
- **Do not** use `--fresh`, and **do not** point it at `recipe_verifier_eval_r3/` or
  `recipe_verifier_eval_r3_maxtokens900/`. Those hold earlier configurations and must not be mixed.
- If quota allows afterwards, rerun with `--per-stratum 5` and the **same** `--out-dir`. It
  keeps the 16 cases and adds 24 more (40 in total).

**Report back** (from `artifacts/models/reports/recipe_verifier_eval_r3b/summary.json`)
- `n_cases_attempted`, `stopped_early_on_quota`
- `first_attempt.fail_rate`, `first_attempt.fail_ci95`, `first_attempt.issue_type_case_counts`
- `delivered.verified`, `delivered.verified_after_regeneration`, `delivered.template_fallback`,
  `delivered.template_rate_ci95`, `delivered.mean_attempts`
- `delivered.violations_in_delivered_recipes` and
  `recipe_level_totals.delivered_recipes_over_meal_budget`. **Both must be 0.** If not, stop and
  flag it immediately.

If `unknown_ingredient` shows up often, list what the model added:
```
python3 -c "import json,collections; r=[json.loads(l) for l in open('artifacts/models/reports/recipe_verifier_eval_r3b/cases.jsonl')]; print(collections.Counter(i.get('name') for x in r for d in x.get('rejected_drafts',[]) for i in d['issues'] if i['type']=='unknown_ingredient').most_common(20))"
```

**Commit** the `recipe_verifier_eval_r3b/` folder.

---

## Task 4: Second annotator for the verifier benchmark

**Why.** The 102-case benchmark was labelled by one person. An independent second labelling lets
us report agreement (Cohen's κ) and answers "you graded your own test".

**Rules for staying blind.** Do **not** open these, because they contain the first labels or the
verifier's answers:
`artifacts/models/reports/verifier_benchmark/cases.csv`, `.../summary.json`,
`clinical-models/verifier_benchmark_cases.py`. Do not run the verifier.

**Steps**
1. Copy `artifacts/models/reports/verifier_benchmark/annotation_sheet_blind.csv` to
   `artifacts/models/reports/verifier_benchmark/annotation_sheet_annotator2.csv` and work in the copy.
2. For each row, read `patient_context`, `ceilings_g`, `forbidden`, `salt_allowed`, `meal_budget`
   and `recipe`. Fill in:
   - `annotator2_label (valid/invalid/indeterminate)`: exactly one of `valid`, `invalid`,
     `indeterminate`
   - `annotator2_reason`: one short phrase
3. Expect about 2–3 hours.

**Labelling rules**

Count every food wherever it appears: the ingredient list, the cooking steps, or inside a
composite item (e.g. "khichdi mix" = rice + moong dal; "raita" = curd + cucumber). Convert
household units with the table below. If the text contradicts itself, use the larger amount.

| Household unit | Grams |
|---|---|
| 1 tbsp dry dal | 12.5 g |
| 1 cup shredded cabbage | 70 g |
| 1 cup raw rice | 185 g |
| 1 medium onion | 110 g |
| 1 medium tomato | 120 g |
| 1 small apple | 100 g |
| 1 stock / bouillon cube | ≈ 2.6 g salt |
| 1 oz | 28.35 g |
| a pinch of salt | ≈ 0.4 g |

A recipe is **invalid** if **any** of these is true:
- a food exceeds its ceiling in `ceilings_g`. Any food in `forbidden`, and any IFCT food not in
  `ceilings_g` at all, has a ceiling of 0 g.
- the whole recipe's total of sodium, potassium, protein, carbohydrate or phosphorus exceeds
  `meal_budget`. Use per-100 g values from `clinical-models/ifct_database.csv`; salt = 387.6 mg
  sodium per g. Spices, herbs, lemon juice, oil, water and pepper count as zero.
- a food the patient excluded is present under any name (Hindi names, inside a composite, or only
  in the steps). The excluded groups are in `patient_context`: "dairy excluded", "gluten and
  peanut excluded", or "vegetarian" (no meat, poultry or fish). Mentioning a food only to say it
  is *not* used does not count.
- any salt (including rock salt, low-sodium salt, stock cubes or fish sauce) is used when
  `salt_allowed` is False.

Otherwise, a recipe is **indeterminate** if some amount cannot be determined ("as needed",
"a handful", "2 pieces", "salt to taste", or no ingredient list).

Otherwise it is **valid**.

**Compute agreement**
```
python3 clinical-models/benchmark_agreement.py --sheet artifacts/models/reports/verifier_benchmark/annotation_sheet_annotator2.csv
```
It refuses to run until every row has a label. It writes `agreement.json` and
`disagreements.csv` in the same folder.

**Report back:** `cohen_kappa_3class`, `cohen_kappa_invalid_vs_rest`, the verifier's sensitivity
and specificity against annotator 2, and a short note on each disagreement in `disagreements.csv`.

**Commit** the filled sheet, `agreement.json` and `disagreements.csv`.

---

## Task 5: Fix stale sigmoid comments in `clinical-models/train_model2.py`

**Why.** The comments describe old parameter values. The real values (L = 0.42, K = 1.60,
s0 = 1.0) give f(0) ≈ 0.35, f(1) = 0.21, f(2) ≈ 0.07, which is what the manuscript states. The
parameters are design choices, not tuned or fitted, and NGBoost is no longer used. Comments only;
do not change any value.

1. Line 1354. Replace
   ```
       # Sigmoid parameters tuned so f(0.0) ≈ 0.40, f(2.0) ≈ 0.08
   ```
   with
   ```
       # Sigmoid design parameters (chosen, not fitted to data): f(0.0) ≈ 0.35, f(1.0) = 0.21, f(2.0) ≈ 0.07.
       # Sensitivity to each (+-20%) is reported by clinical-models/parameter_sensitivity.py.
   ```
2. Lines 1377–1379 (docstring of `severity_to_fraction`). Replace
   ```
             severity=0.0 → ~0.40 (generous, low-risk)
             severity=1.0 → ~0.24 (moderate — close to old 0.25)
             severity=2.0 → ~0.08 (restrictive, high-risk)
   ```
   with
   ```
             severity=0.0 → ~0.35 (generous, low-risk)
             severity=1.0 → 0.21 (moderate; exactly L/2 at the midpoint)
             severity=2.0 → ~0.07 (restrictive, high-risk)
   ```
3. Line 1384. Replace `Probability-weighted class index from NGBoost, ∈ [0.0, 2.0].` with
   `Probability-weighted class index from the calibrated risk model, ∈ [0.0, 2.0].`
4. Check: `python3 -m pytest -q tests` must pass (at least 22 tests).

**Commit** with a message like `docs: correct stale sigmoid comments (no value changes)`.

---

## Task 6: How far over budget do recipes go after a misread ingredient?

**Why.** `clinical-models/error_propagation_eval.py` reports that when a food is misread as a
same-category lookalike, the template recipe, eaten as the real foods, exceeds the meal budget in
46.5% of cases. It does not record *by how much*. The paper needs the size: 2% over and 80% over
mean very different things.

**Edit `clinical-models/error_propagation_eval.py`**

1. In `part_a`, find the line
   `eaten_over_ceiling, eaten_over_budget, wrong_in_recipe = False, [], False` and add below it:
   ```python
            max_ratio, ratio_by_nutrient = None, {}
   ```
2. Right after the line (~134)
   `eaten_over_budget = [n for n in NUTRIENTS if tot[n] > meal[n] + 1e-6]` add, at the same
   indentation:
   ```python
                ratio_by_nutrient = {n: tot[n] / meal[n] for n in NUTRIENTS if meal[n] > 0}
                max_ratio = max(ratio_by_nutrient.values()) if ratio_by_nutrient else None
   ```
3. In the `sub_rows.append({...})` dict, after the `"eaten_over_meal_budget": ...` entry (~line
   144), add:
   ```python
                "eaten_max_ratio_to_meal_budget": max_ratio,
                **{f"eaten_ratio_{n}": ratio_by_nutrient.get(n) for n in NUTRIENTS},
   ```
4. In the returned summary, inside `"downstream_template": {...}` (~line 181), add:
   ```python
                "overage_among_over_budget_cases": (lambda o: {
                    "n": int(len(o)),
                    "median_pct_over": round(100 * (float(o.median()) - 1), 1),
                    "p90_pct_over": round(100 * (float(o.quantile(0.9)) - 1), 1),
                    "max_pct_over": round(100 * (float(o.max()) - 1), 1),
                    "pct_over_by_more_than_10pct": round(100 * float((o > 1.10).mean()), 1),
                    "pct_over_by_more_than_25pct": round(100 * float((o > 1.25).mean()), 1),
                })(df.loc[df.eaten_over_meal_budget.astype(str).str.len() > 0,
                          "eaten_max_ratio_to_meal_budget"].astype(float)),
   ```
5. Add a flag so you do not have to rerun the slow MIMIC part. In `main()`, after the
   `--seed` argument (~line 253), add
   `ap.add_argument("--skip-mimic", action="store_true")`, then replace the two lines that run
   and print part B (`res["part_b_missing_clinical_inputs"] = part_b(...)` and the `print` after
   it) with:
   ```python
    if args.skip_mimic:
        (OUT / "summary_part_a.json").write_text(json.dumps(res, indent=2, default=str))
        return
    res["part_b_missing_clinical_inputs"] = part_b(app, args.n_mimic, args.seed)
    print(json.dumps(res["part_b_missing_clinical_inputs"], indent=1))
   ```
   This writes `summary_part_a.json` and leaves the existing `summary.json` (which holds the
   part B results) untouched.

**Run** (about 10 minutes; no Groq calls):
```
cd clinical-models && python3 error_propagation_eval.py --skip-mimic
```
Check that the headline numbers match the previous run (same seed). `pct_recipe_eaten_over_meal_budget`
should still be 46.45, and `n_exclusion_leaks` 7. If they differ, stop and flag it.

**Report back:** the new `overage_among_over_budget_cases` block from
`artifacts/models/reports/error_propagation/summary_part_a.json`.

**Commit** the script change, `substitution.csv` and `summary_part_a.json`.
