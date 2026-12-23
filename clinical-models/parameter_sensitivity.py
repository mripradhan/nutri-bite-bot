"""
Sensitivity of the outputs to the portion engine's design parameters
(Reviewer 2, round 3, comment 1, action 2).

The sigmoid f(s) = max(f_min, L / (1 + exp(K (s - s0)))) has L = 0.42, K = 1.60, s0 = 1.0, and
the recipe-level check uses MEAL_BUDGET_SHARE = 1/3. None of these is fitted to data. Each is
moved by -20% and +20% in turn (others at their defaults), on the engine instance only; the
deployed code is not changed.

Part 1  Held-out MIMIC-IV TEST admissions with all four outcomes observed (seed 42, all 101
        IFCT foods; same design as Table 9). For each setting:
          - how far the TabNet-based ceilings move from the default-parameter ceilings;
          - the Table 9 comparison redone under that setting: % of nutrient-bound pairs whose
            ceiling is within +-25% of the observed-outcome ("oracle") ceiling, for TabNet and
            for the guideline rules, i.e. whether the paper's conclusion depends on the values.
Part 2  The 240 synthetic recipe cases, for MEAL_BUDGET_SHARE in {0.25, 1/3, 0.40}: how often
        every-ingredient-at-ceiling would exceed the meal budget, how much of the budget the
        verified template uses, how many permitted foods the template keeps, and how often no
        recipe is feasible.

Outputs: artifacts/models/reports/parameter_sensitivity/{summary.json, sigmoid.csv, meal_share.csv}

    python parameter_sensitivity.py [--n-patients 1000] [--seed 42]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from error_propagation_eval import GROUP_MAP, load_app

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "artifacts" / "models" / "reports" / "parameter_sensitivity"
NUTRIENTS = ("sodium_mg", "potassium_mg", "protein_g", "carbs_g", "phosphorus_mg")
WITHIN = 0.25
DEFAULTS = {"L": 0.42, "K": 1.60, "s0": 1.0}
ATTR = {"L": "_SIGMOID_L", "K": "_SIGMOID_K", "s0": "_SIGMOID_S0"}


def settings():
    out = [("default", dict(DEFAULTS))]
    for p, v in DEFAULTS.items():
        for f in (0.8, 1.2):
            out.append((f"{p} x{f}", {**DEFAULTS, p: round(v * f, 4)}))
    return out


def f_of(s, prm, floor=0.05):
    return max(floor, prm["L"] / (1 + math.exp(prm["K"] * (s - prm["s0"]))))


# ── Part 1 ───────────────────────────────────────────────────────────────────
def part1(app, n, seed):
    from ceiling_sensitivity import risk_dict
    from model1_artifacts import TARGETS
    from train_model1 import LabelGenerator, load_frames
    eng = app.ENGINE
    rec, pred, cfg = eng.recommender, eng.model1.predictor, eng.config
    M = pred.backend  # result key: the deployed risk model (M or "xgboost")
    test = load_frames("v3.1").query("split == 'test'")
    full = test.dropna(subset=list(TARGETS)).reset_index(drop=True)
    sample = full.sample(n=min(n, len(full)), random_state=seed).reset_index(drop=True)
    X = sample[pred.feature_names].to_numpy(dtype=float)
    rules = LabelGenerator.predict(sample)
    sev = {M: {t: pred.predict_proba_matrix(X, t, calibrated=True) @ np.array([0.0, 1.0, 2.0]) for t in TARGETS},
           "rules": {t: rules[t].to_numpy(dtype=float) for t in TARGETS},
           "oracle": {t: sample[t].to_numpy(dtype=float) for t in TARGETS}}
    risks = {k: [risk_dict({t: v[t][i] for t in TARGETS}, int(sample.has_ckd[i]), float(sample.egfr[i]))
                 for i in range(len(sample))] for k, v in sev.items()}
    budgets = [eng.budget_calc.get_daily_budget(has_ckd=bool(r.has_ckd), has_htn=bool(r.has_htn), has_dm=bool(r.has_dm))
               for r in sample.itertuples()]
    ings = eng.ifct.df["ingredient"].tolist()
    cap = cfg.default_cap_g
    label_of = lambda g: np.where(g <= cfg.avoid_threshold_g, 0, np.where(g <= cfg.half_portion_g, 1, 2))

    def grid(kind):
        g = np.zeros((len(sample), len(ings)))
        for i in range(len(sample)):
            for j, ing in enumerate(ings):
                g[i, j] = rec.recommend_one(ing, risks[kind][i], budgets[i]).max_grams
        return g

    def within(g, oracle):
        m = (oracle > 0) & (oracle < cap - 1e-6)
        r = (g / np.where(oracle > 0, oracle, 1))[m]
        return {"n_pairs": int(m.sum()), "pct_within": round(100 * float(np.mean(np.abs(r - 1) <= WITHIN)), 1),
                "pct_more_permissive": round(100 * float(np.mean(r > 1 + WITHIN)), 1),
                "pct_more_restrictive": round(100 * float(np.mean(r < 1 - WITHIN)), 1)}

    rows, base_tab = [], None
    for name, prm in settings():
        for p, a in ATTR.items():
            setattr(rec, a, prm[p])
        g = {k: grid(k) for k in (M, "rules", "oracle")}
        if base_tab is None:
            base_tab = g[M]
        m = (base_tab < cap - 1e-6) | (g[M] < cap - 1e-6)
        r = (g[M] / np.where(base_tab > 0, base_tab, 1))[m & (base_tab > 0)]
        tw, rw = within(g[M], g["oracle"]), within(g["rules"], g["oracle"])
        rows.append({"setting": name, **{p: prm[p] for p in DEFAULTS},
                     "f(0)": round(f_of(0, prm), 3), "f(1)": round(f_of(1, prm), 3), "f(2)": round(f_of(2, prm), 3),
                     f"{M}_median_ratio_to_default": round(float(np.median(r)), 3),
                     f"{M}_pct_within25_of_default": round(100 * float(np.mean(np.abs(r - 1) <= WITHIN)), 1),
                     f"{M}_pct_label_changed_vs_default": round(100 * float(np.mean(label_of(g[M]) != label_of(base_tab))), 1),
                     f"{M}_pct_within25_of_oracle": tw["pct_within"], f"{M}_pct_more_permissive": tw["pct_more_permissive"],
                     "rules_pct_within25_of_oracle": rw["pct_within"], "rules_pct_more_restrictive": rw["pct_more_restrictive"],
                     f"{M}_minus_rules_within25": round(tw["pct_within"] - rw["pct_within"], 1),
                     "n_pairs_vs_oracle": tw["n_pairs"]})
        print(rows[-1])
    for p, a in ATTR.items():
        setattr(rec, a, DEFAULTS[p])
    return {"risk_model": M, "n_test_admissions": int(len(sample)), "n_ingredients": len(ings), "rows": rows}


# ── Part 2 ───────────────────────────────────────────────────────────────────
def part2(app):
    import recipe_verifier as rv
    cases = json.loads((HERE / "recipe_eval_prompts.json").read_text(encoding="utf-8"))["cases"]
    per100 = {}
    pre = []
    for c in cases:
        groups = [GROUP_MAP[g] for g in c["exclusions"]]
        r = app.portion_recommendations(c["patient"], c["ingredients"], groups, [])
        usable = [d for d in r["recommendations"] if d["label"] in ("Allowed", "Half Portion") and d["max_grams"] > 0]
        for d in usable:
            per100.setdefault(d["ingredient"], app.ENGINE.ifct.get_nutrients_per_100g(d["ingredient"]))
        pre.append((usable, {n: float(r["daily_budget"][n]) for n in NUTRIENTS}))

    rows = []
    for share in (0.25, 1 / 3, 0.40):
        over, util, kept, infeasible = [], [], [], 0
        for usable, daily in pre:
            meal = {n: daily[n] * share for n in NUTRIENTS}
            worst = {n: sum(float(d["max_grams"]) * per100[d["ingredient"]][n] / 100 for d in usable) for n in NUTRIENTS}
            over.append(any(worst[n] > meal[n] + 1e-9 for n in NUTRIENTS))
            allowed = [{"ingredient": d["ingredient"], "max_grams": float(d["max_grams"])} for d in usable]
            t = rv.build_template_recipe(allowed, meal_budget=meal, nutrients={a["ingredient"]: per100[a["ingredient"]] for a in allowed})
            if t is None:
                infeasible += 1
                continue
            lines = [l for l in t.split("## Ingredients", 1)[1].split("## Instructions", 1)[0].splitlines()
                     if l.startswith("- ") and l.rstrip().endswith(" g")]
            grams = {l[2:].rsplit(":", 1)[0].strip(): float(l.rsplit(":", 1)[1].strip()[:-1]) for l in lines}
            tot = {n: sum(g * per100[k][n] / 100 for k, g in grams.items()) for n in NUTRIENTS}
            util.append(max(tot[n] / meal[n] for n in NUTRIENTS if meal[n] > 0))
            kept.append(len(grams) / max(1, len(usable)))
        rows.append({"meal_budget_share": round(share, 3),
                     "pct_all_at_ceiling_over_meal_budget": round(100 * float(np.mean(over)), 1),
                     "template_median_max_utilisation": round(float(np.median(util)), 3) if util else None,
                     "template_median_share_of_permitted_foods_kept": round(float(np.median(kept)), 3) if kept else None,
                     "n_infeasible_no_recipe": infeasible, "n_cases": len(pre)})
        print(rows[-1])
    return {"rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-patients", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    app = load_app()
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"part2_meal_share": part2(app)}
    pd.DataFrame(res["part2_meal_share"]["rows"]).to_csv(OUT / "meal_share.csv", index=False)
    res["part1_sigmoid"] = part1(app, args.n_patients, args.seed)
    pd.DataFrame(res["part1_sigmoid"]["rows"]).to_csv(OUT / "sigmoid.csv", index=False)
    res["caveat"] = ("Sensitivity to design parameters, not validation: the oracle is the observed proxy outcome, "
                     "not a clinical reference. Parameters were varied one at a time.")
    (OUT / "summary.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
