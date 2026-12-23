"""
Error propagation through the pipeline (Reviewer 2, round 3, comment 5, actions 2-4).

Deterministic; no language model and no external service is called. The ingredient detector
itself is NOT evaluated (no labelled images exist); its errors are SIMULATED, so these results
show how a recognition error of a given type propagates, not how often the detector makes it.

Part A  Simulated recognition errors, on the 240 synthetic cases of recipe_eval_prompts.json
        (all eight HTN/T2DM/CKD strata). For every case and every ingredient in it:
          substitution  the food is "recognised" as a different IFCT food of the same category
                        (seeded random choice). The patient still has, and eats, the TRUE food,
                        but is shown the ceiling and label computed for the WRONG one. We report
                        how the shown ceiling compares with the true food's correct ceiling, label
                        changes (incl. Avoid shown as Allowed / Half), exclusion leaks (a food the
                        patient excluded is shown as permitted), and, downstream, whether the
                        template recipe built from the shown ceilings, eaten as the TRUE foods,
                        exceeds the true food's ceiling or the per-meal nutrient budget.
          omission      the food is not detected: do the other ingredients' ceilings change?
          spurious      an IFCT food that is not present is "detected": do the others change?
        Unsupported ingredients (names not in IFCT) are passed in for every case: they must be
        labelled Not Found with a 0 g ceiling and never enter a recipe.

Part B  Missing clinical information, on held-out MIMIC-IV TEST admissions (local only; nothing
        leaves the machine): each laboratory / vital input is set to missing in turn (only in
        patients where it was observed), and all nine at once. Ceilings for all 101 IFCT foods
        are compared with those from the complete record.

Outputs: artifacts/models/reports/error_propagation/{summary.json, substitution.csv, missing_inputs.csv}

    python error_propagation_eval.py [--n-mimic 1000] [--seed 42]
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import random
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "artifacts" / "models" / "reports" / "error_propagation"
CASES_PATH = HERE / "recipe_eval_prompts.json"
NUTRIENTS = ("sodium_mg", "potassium_mg", "protein_g", "carbs_g", "phosphorus_mg")
GROUP_MAP = {"dairy": "dairy", "gluten": "gluten", "peanut": "peanut", "tree_nuts": "tree_nuts", "egg": "egg",
             "fish": "fish", "shellfish": "shellfish", "soy": "soy", "vegetarian": "no_meat_fish", "legumes": "sesame"}
UNSUPPORTED = ["Tofu", "Quinoa", "Broccoli", "Oats", "Mushroom", "Avocado"]
LABS = ["serum_sodium", "serum_potassium", "creatinine", "egfr", "hba1c", "fbs", "sbp", "dbp", "bmi"]
USABLE = ("Allowed", "Half Portion")
RANK = {"Excluded": -1, "Not Found": -1, "Avoid": 0, "Half Portion": 1, "Allowed": 2}
TOL = 0.25


def load_app():
    for name, attrs in {"groq": {"Groq": lambda **k: None}, "flask_cors": {"CORS": lambda *a, **k: None}}.items():
        try:
            __import__(name)
        except ImportError:
            m = types.ModuleType(name)
            for k, v in attrs.items():
                setattr(m, k, v)
            sys.modules[name] = m
    sys.path.insert(0, str(ROOT))
    with contextlib.redirect_stdout(io.StringIO()):
        import app as deployed
    return deployed


def pct(x):
    x = np.asarray(x, dtype=float)
    return round(100.0 * float(x.mean()), 2) if len(x) else None


# ── Part A ───────────────────────────────────────────────────────────────────
def part_a(app, seed):
    import recipe_verifier as rv
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))["cases"]
    cat = app._ifct_df.set_index("ingredient")["category"].to_dict()
    by_cat = {}
    for ing, c in cat.items():
        by_cat.setdefault(c, []).append(ing)
    per100 = {ing: app.ENGINE.ifct.get_nutrients_per_100g(ing) for ing in cat}
    rng = random.Random(seed)

    def run(patient, ingredients, groups):
        r = app.portion_recommendations(patient, ingredients, groups, [])
        return {d["ingredient"]: d for d in r["recommendations"]}, app._meal_budget(r["daily_budget"])

    sub_rows, omit_changes, spur_changes, unsupported_bad = [], [], [], 0
    unsupported_total = 0
    for c in cases:
        p, ings = c["patient"], [i for i in c["ingredients"] if i in cat]
        groups = [GROUP_MAP[g] for g in c["exclusions"]]
        strata = f"htn{p['has_htn']}dm{p['has_dm']}ckd{p['has_ckd']}"
        truth, meal = run(p, ings + UNSUPPORTED, groups)
        for u in UNSUPPORTED:
            unsupported_total += 1
            d = truth[u]
            if d["label"] != "Not Found" or d["max_grams"] > 0:
                unsupported_bad += 1

        for i in ings:
            # substitution with a same-category confusable food
            pool = [x for x in by_cat[cat[i]] if x != i and x not in ings]
            if not pool:
                continue
            wrong = rng.choice(pool)
            detected = [wrong if x == i else x for x in ings]
            shown, _ = run(p, detected, groups)
            t, s = truth[i], shown[wrong]
            tg, sg = float(t["max_grams"]), float(s["max_grams"])
            # downstream: template built from the SHOWN ceilings, eaten as the TRUE foods
            allowed = [{"ingredient": k, "max_grams": float(d["max_grams"])} for k, d in shown.items()
                       if d["label"] in USABLE and d["max_grams"] > 0]
            nut_shown = {a["ingredient"]: per100[a["ingredient"]] for a in allowed}
            tmpl = rv.build_template_recipe(allowed, meal_budget=meal, nutrients=nut_shown)
            eaten_over_ceiling, eaten_over_budget, wrong_in_recipe = False, [], False
            max_ratio, ratio_by_nutrient = None, {}
            if tmpl:
                grams = {}
                for ln in tmpl.split("## Ingredients", 1)[1].split("## Instructions", 1)[0].splitlines():
                    if ln.startswith("- ") and ln.rstrip().endswith(" g"):
                        name, q = ln[2:].rsplit(":", 1)
                        grams[name.strip()] = float(q.strip()[:-1])
                real = {(i if k == wrong else k): g for k, g in grams.items()}
                wrong_in_recipe = wrong in grams
                eaten_over_ceiling = wrong_in_recipe and real[i] > tg + 1e-9
                tot = {n: sum(g * per100[k][n] / 100 for k, g in real.items()) for n in NUTRIENTS}
                eaten_over_budget = [n for n in NUTRIENTS if tot[n] > meal[n] + 1e-6]
                ratio_by_nutrient = {n: tot[n] / meal[n] for n in NUTRIENTS if meal[n] > 0}
                max_ratio = max(ratio_by_nutrient.values()) if ratio_by_nutrient else None
            sub_rows.append({
                "case": c["id"], "strata": strata, "true_food": i, "detected_as": wrong, "category": cat[i],
                "true_label": t["label"], "shown_label": s["label"], "true_ceiling_g": tg, "shown_ceiling_g": sg,
                "ratio": sg / tg if tg > 0 else (np.inf if sg > 0 else 1.0),
                "label_looser": RANK.get(s["label"], 0) > RANK.get(t["label"], 0),
                "avoid_shown_usable": t["label"] == "Avoid" and s["label"] in USABLE,
                "exclusion_leak": t["label"] == "Excluded" and s["label"] in USABLE,
                "wrong_in_template": wrong_in_recipe,
                "eaten_over_true_ceiling": eaten_over_ceiling,
                "eaten_over_meal_budget": ",".join(eaten_over_budget),
                "eaten_max_ratio_to_meal_budget": max_ratio,
                **{f"eaten_ratio_{n}": ratio_by_nutrient.get(n) for n in NUTRIENTS}})

            # omission: drop i, the others must keep their ceilings
            rest = [x for x in ings if x != i]
            if rest:
                om, _ = run(p, rest, groups)
                omit_changes.append(max(abs(float(om[x]["max_grams"]) - float(truth[x]["max_grams"])) for x in rest))
        # spurious: add one absent food
        extra = rng.choice([x for x in cat if x not in ings])
        sp, _ = run(p, ings + [extra], groups)
        spur_changes.append(max(abs(float(sp[x]["max_grams"]) - float(truth[x]["max_grams"])) for x in ings))

    df = pd.DataFrame(sub_rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "substitution.csv", index=False)
    both_pos = df[(df.true_ceiling_g > 0) & (df.shown_ceiling_g > 0)]
    r = both_pos.ratio
    true_zero = df[df.true_ceiling_g == 0]
    return {
        "n_cases": len(cases),
        "substitution": {
            "n_errors_simulated": int(len(df)),
            "shown_ceiling_vs_true__pairs_both_nonzero": {
                "n": int(len(both_pos)), "median_ratio": round(float(r.median()), 3),
                f"pct_within_{int(TOL * 100)}pct": pct(np.abs(r - 1) <= TOL),
                f"pct_more_permissive_gt_{int(TOL * 100)}pct": pct(r > 1 + TOL),
                f"pct_more_restrictive_lt_{int(TOL * 100)}pct": pct(r < 1 - TOL)},
            "true_food_ceiling_zero__shown_nonzero": {"n_true_zero": int(len(true_zero)),
                                                      "pct_shown_nonzero": pct(true_zero.shown_ceiling_g > 0)},
            "pct_label_looser_than_truth": pct(df.label_looser),
            "n_avoid_shown_as_usable": int(df.avoid_shown_usable.sum()),
            "n_true_avoid": int((df.true_label == "Avoid").sum()),
            "n_exclusion_leaks": int(df.exclusion_leak.sum()),
            "n_true_excluded": int((df.true_label == "Excluded").sum()),
            "downstream_template": {
                "pct_wrong_food_used_in_recipe": pct(df.wrong_in_template),
                "pct_true_food_eaten_over_its_ceiling": pct(df.eaten_over_true_ceiling),
                "pct_recipe_eaten_over_meal_budget": pct(df.eaten_over_meal_budget.astype(str).str.len() > 0),
                "over_budget_by_nutrient": {n: int(df.eaten_over_meal_budget.astype(str).str.contains(n).sum())
                                            for n in NUTRIENTS},
                "overage_among_over_budget_cases": (lambda o: {
                    "n": int(len(o)),
                    "median_pct_over": round(100 * (float(o.median()) - 1), 1),
                    "p90_pct_over": round(100 * (float(o.quantile(0.9)) - 1), 1),
                    "max_pct_over": round(100 * (float(o.max()) - 1), 1),
                    "pct_over_by_more_than_10pct": round(100 * float((o > 1.10).mean()), 1),
                    "pct_over_by_more_than_25pct": round(100 * float((o > 1.25).mean()), 1),
                })(df.loc[df.eaten_over_meal_budget.astype(str).str.len() > 0,
                          "eaten_max_ratio_to_meal_budget"].astype(float))},
            "by_category_pct_more_permissive": both_pos.assign(p=(both_pos.ratio > 1 + TOL))
                                                       .groupby("category").p.mean().mul(100).round(1).to_dict(),
        },
        "omission": {"n": len(omit_changes), "max_change_in_other_ceilings_g": float(max(omit_changes or [0]))},
        "spurious": {"n": len(spur_changes), "max_change_in_other_ceilings_g": float(max(spur_changes or [0]))},
        "unsupported_ingredients": {"n": unsupported_total, "n_not_labelled_not_found_or_nonzero_ceiling": unsupported_bad,
                                    "names": UNSUPPORTED},
    }


# ── Part B ───────────────────────────────────────────────────────────────────
def part_b(app, n, seed):
    from ceiling_sensitivity import risk_dict
    from model1_artifacts import TARGETS
    from train_model1 import load_frames
    engine = app.ENGINE
    pred = engine.model1.predictor
    test = load_frames("v3.1").query("split == 'test'")
    sample = test.sample(n=min(n, len(test)), random_state=seed).reset_index(drop=True)
    X0 = sample[pred.feature_names].to_numpy(dtype=float)
    ings = engine.ifct.df["ingredient"].tolist()
    cfg = engine.config
    cap = cfg.default_cap_g
    label_of = lambda g: np.where(g <= cfg.avoid_threshold_g, 0, np.where(g <= cfg.half_portion_g, 1, 2))
    budgets = {}

    def ceilings(X):
        sev = {t: pred.predict_proba_matrix(X, t, calibrated=True) @ np.array([0.0, 1.0, 2.0]) for t in TARGETS}
        egfr_col = pred.feature_names.index("egfr")
        out = np.zeros((len(X), len(ings)))
        for i, row in sample.iterrows():
            key = (int(row.has_ckd), int(row.has_htn), int(row.has_dm))
            if key not in budgets:
                budgets[key] = engine.budget_calc.get_daily_budget(has_ckd=bool(key[0]), has_htn=bool(key[1]),
                                                                   has_dm=bool(key[2]))
            risk = risk_dict({t: sev[t][i] for t in TARGETS}, int(row.has_ckd), float(X[i, egfr_col]))
            for j, ing in enumerate(ings):
                out[i, j] = engine.recommender.recommend_one(ing, risk, budgets[key]).max_grams
        return out

    base = ceilings(X0)
    policy = app.INPUT_POLICY
    flags = {f: sample[f].to_numpy() for f in ("has_ckd", "has_dm", "has_htn")}

    def conservative_fill(X, cols):
        """The deployed rule (app.apply_input_policy): guideline value on the risk side, condition overrides;
        features with no conservative value stay missing (median)."""
        X = X.copy()
        for c in cols:
            j = pred.feature_names.index(c)
            rule = policy["conservative_default"].get(c, {"value": None})
            v = np.full(len(X), np.nan if rule["value"] is None else float(rule["value"]))
            for flag, over in policy["condition_overrides"].items():
                if c in over:
                    v = np.where(flags[flag] == 1, float(over[c]["value"]), v)
            X[:, j] = v
        return X

    def summarise(name, observed, g):
        m = observed[:, None] & ((base < cap - 1e-6) | (g < cap - 1e-6)) & (base > 0)
        r = (g / np.where(base > 0, base, 1))[m]
        lb, lg = label_of(base)[observed], label_of(g)[observed]
        return {"input_missing": name, "n_patients_observed": int(observed.sum()), "n_pairs": int(m.sum()),
                f"pct_within_{int(TOL * 100)}pct": pct(np.abs(r - 1) <= TOL),
                f"pct_more_permissive_gt_{int(TOL * 100)}pct": pct(r > 1 + TOL),
                f"pct_more_restrictive_lt_{int(TOL * 100)}pct": pct(r < 1 - TOL),
                "pct_label_changed": pct(lb != lg), "pct_label_looser": pct(lg > lb),
                "n_avoid_to_allowed": int(((lb == 0) & (lg == 2)).sum())}

    rows, rows_median = [], []
    scenarios = [(lab, [lab]) for lab in LABS] + [("all_nine_missing", LABS)]
    for name, cols in scenarios:
        idx = [pred.feature_names.index(c) for c in cols]
        observed = ~np.isnan(X0[:, idx]).all(axis=1) if len(cols) > 1 else ~np.isnan(X0[:, idx[0]])
        X = X0.copy()
        X[:, idx] = np.nan
        g_median = ceilings(X)
        # deployed: conservative fill, and the stricter of conservative and median per ingredient
        g_cons = np.minimum(ceilings(conservative_fill(X0, cols)), g_median)
        rows.append(summarise(name, observed, g_cons))
        rows_median.append(summarise(name, observed, g_median))
    pd.DataFrame(rows).assign(mode="conservative").to_csv(OUT / "missing_inputs.csv", index=False)
    pd.DataFrame(rows_median).assign(mode="median").to_csv(OUT / "missing_inputs_median.csv", index=False)
    return {"n_test_admissions": int(len(sample)), "n_ingredients": len(ings),
            "note": "pairs restricted to patients where the input was observed and to ceilings below the 300 g cap "
                    "in either condition. by_input: the deployed policy (config/missing_input_policy.json: "
                    "conservative guideline value, stricter of it and the median per ingredient). "
                    "by_input_median_imputation: the revision 3 behaviour (training median).",
            "by_input": rows, "by_input_median_imputation": rows_median}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-mimic", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-mimic", action="store_true")
    args = ap.parse_args()
    app = load_app()
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"part_a_simulated_recognition_errors": part_a(app, args.seed)}
    print(json.dumps(res, indent=1))
    if args.skip_mimic:
        (OUT / "summary_part_a.json").write_text(json.dumps(res, indent=2, default=str))
        return
    res["part_b_missing_clinical_inputs"] = part_b(app, args.n_mimic, args.seed)
    print(json.dumps(res["part_b_missing_clinical_inputs"], indent=1))
    res["caveat"] = ("Recognition errors are simulated, not measured: the detector was not evaluated. Substitutions are "
                     "drawn uniformly within an IFCT category, which may not match a real detector's confusions. "
                     "Ceilings are compared with ceilings from the error-free input, not with a clinical reference.")
    (OUT / "summary.json").write_text(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()
