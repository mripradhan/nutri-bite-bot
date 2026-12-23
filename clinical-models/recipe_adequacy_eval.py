"""
Revision 4 (Reviewer 2, comment 3): nutritional adequacy and practical feasibility of the jointly
scaled recipes. Deterministic; no language model is called.

Cases: the 240 synthetic cases of recipe_eval_prompts.json (24 profiles x 10 ingredient sets), run
(a) as given and (b) with every case's comorbidity flags set to each of the 8 HTN/DM/CKD
combinations (1,920 runs), through the deployed portion engine and joint scaling (app.py,
recipe_verifier.joint_feasible_ceilings).

Two recipes per run:
  upper bound   every permitted ingredient at its jointly scaled maximum: the most energy and protein any
                compliant recipe can contain (a language model can only use less)
  template      recipe_verifier.build_template_recipe, what is delivered when every draft fails

Adequacy (per meal; the meal budget is MEAL_BUDGET_SHARE of the daily budget):
  energy   >= 25% (also 30%) of estimated daily energy: Mifflin-St Jeor x 1.4 (sedentary/light).
           Weight = BMI x height^2 with a REFERENCE height (1.65 m men, 1.52 m women; assumption, the
           synthetic profiles have BMI but no height). Reported with the food alone and with 10 g of
           oil (90 kcal; the prompt allows oil, which carries none of the five tracked nutrients).
  protein  >= one third of a daily minimum: 0.6 g/kg (CKD; KDOQI 2020 0.55-0.6 g/kg) or
           0.8 g/kg (others; adult RDA), with the same weight.
Feasibility:
  >= 3 ingredients whose scaled maximum is >= 10 g; a staple (Cereals) with a scaled maximum >= 30 g;
  the share of permitted ingredients whose scaled maximum is below 10 g; the scale factor distribution.

Outputs: artifacts/models/reports/recipe_adequacy_eval/{summary.json, runs.csv}
"""
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(HERE)]
from recipe_total_budget_eval import load_app, GROUP_MAP  # noqa: E402

CASES_PATH = HERE / "recipe_eval_prompts.json"
OUT = ROOT / "artifacts" / "models" / "reports" / "recipe_adequacy_eval"
REF_HEIGHT_M = {1: 1.65, 0: 1.52}
ACTIVITY = 1.4
OIL_KCAL_10G = 90.0
MIN_USABLE_G, MIN_STAPLE_G, MIN_INGREDIENTS = 10.0, 30.0, 3
STRATA = [(h, d, c) for h in (0, 1) for d in (0, 1) for c in (0, 1)]


def energy_need_kcal(p: dict) -> tuple:
    h = REF_HEIGHT_M[int(p["sex_male"])]
    w = float(p["bmi"]) * h * h
    bmr = 10 * w + 6.25 * h * 100 - 5 * float(p["age"]) + (5 if int(p["sex_male"]) else -161)
    return bmr * ACTIVITY, w


def main():
    deployed = load_app()
    import recipe_verifier as rv
    ifct = pd.read_csv(HERE / "ifct_database.csv").set_index("ingredient")
    kcal = (ifct.energy_kj_per_100g / 4.184).to_dict()
    prot = ifct.protein_g_per_100g.to_dict()
    cat = ifct.category.to_dict()
    share = deployed.MEAL_BUDGET_SHARE
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))["cases"]
    OUT.mkdir(parents=True, exist_ok=True)

    rows = []
    for arm in ("as_given", "all_strata"):
        for c in cases:
            combos = [None] if arm == "as_given" else STRATA
            for combo in combos:
                p = dict(c["patient"])
                if combo is not None:
                    p.update(has_htn=combo[0], has_dm=combo[1], has_ckd=combo[2])
                groups = [GROUP_MAP[g] for g in c["exclusions"]]
                pr = deployed.portion_recommendations(p, c["ingredients"], groups, [])
                usable = [r for r in pr["recommendations"]
                          if r["label"] in ("Allowed", "Half Portion") and r["max_grams"] > 0]
                need, w = energy_need_kcal(p)
                prot_min_day = (0.6 if p["has_ckd"] else 0.8) * w
                row = {"arm": arm, "id": c["id"], "strata": f"htn{p['has_htn']}dm{p['has_dm']}ckd{p['has_ckd']}",
                       "n_usable": len(usable), "energy_need_day": need, "weight_kg": w,
                       "protein_min_meal": prot_min_day / 3}
                if not usable:
                    row.update(scale_factor=None, no_usable=True)
                    rows.append(row)
                    continue
                allowed = [{"ingredient": r["ingredient"], "max_grams": r["max_grams"]} for r in usable]
                meal = deployed._meal_budget(pr["daily_budget"])
                nut = deployed._nutrient_table([a["ingredient"] for a in allowed])
                joint = rv.joint_feasible_ceilings(allowed, meal, nut)
                ub = {a["ingredient"]: a["max_grams"] for a in joint}
                tmpl_text = rv.build_template_recipe(allowed, meal_budget=meal, nutrients=nut)
                tmpl = {}
                if tmpl_text:
                    for rec in rv.verify_recipe(tmpl_text, allowed)["records"]:
                        if rec["stated_grams"]:
                            tmpl[rec["ingredient"]] = rec["stated_grams"]
                for tag, g in (("ub", ub), ("tmpl", tmpl)):
                    e = sum(kcal[k] * v / 100 for k, v in g.items())
                    pg = sum(prot[k] * v / 100 for k, v in g.items())
                    row[f"{tag}_kcal"] = e
                    row[f"{tag}_protein_g"] = pg
                    row[f"{tag}_energy_ok25"] = e >= 0.25 * need
                    row[f"{tag}_energy_ok25_oil"] = e + OIL_KCAL_10G >= 0.25 * need
                    row[f"{tag}_energy_ok30_oil"] = e + OIL_KCAL_10G >= 0.30 * need
                    row[f"{tag}_protein_ok"] = pg >= prot_min_day / 3
                full = rv.recipe_totals({a["ingredient"]: float(a["max_grams"]) for a in allowed}, nut)
                ratios = {n: full[n] / float(meal[n]) for n in meal if n in full and float(meal[n]) > 0}
                row["binding_nutrient"] = max(ratios, key=ratios.get) if ratios else None
                row["template_delivered"] = bool(tmpl_text)
                row["scale_factor"] = joint[0]["scale_factor"]
                row["n_ge_10g"] = sum(v >= MIN_USABLE_G for v in ub.values())
                row["share_lt_10g"] = sum(v < MIN_USABLE_G for v in ub.values()) / len(ub)
                row["staple_ge_30g"] = any(cat.get(k) == "Cereals" and v >= MIN_STAPLE_G for k, v in ub.items())
                row["staple_offered"] = any(cat.get(k) == "Cereals" for k in ub)
                row["feasible_practical"] = row["n_ge_10g"] >= MIN_INGREDIENTS
                rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "runs.csv", index=False)

    def pct(s):
        s = s.dropna().astype(bool)
        return {"n": int(s.sum()), "of": int(len(s)), "pct": round(100 * s.mean(), 1) if len(s) else None}

    def block(d):
        d_ok = d[d.scale_factor.notna()]
        out = {"runs": int(len(d)), "no_usable_ingredient": int(d.scale_factor.isna().sum()),
               "scale_factor": {q: round(float(d_ok.scale_factor.quantile(x)), 3)
                                for q, x in (("p10", .1), ("median", .5), ("p90", .9))},
               "scale_factor_below_0.5": pct(d_ok.scale_factor < 0.5),
               "feasible_ge3_ingredients_ge10g": pct(d_ok.feasible_practical),
               "staple_ge30g_when_offered": pct(d_ok[d_ok.staple_offered].staple_ge_30g),
               "median_share_ingredients_lt10g": round(float(d_ok.share_lt_10g.median()), 3),
               "binding_nutrient": d_ok.binding_nutrient.value_counts().to_dict()}
        for tag, name in (("ub", "upper_bound"), ("tmpl", "template")):
            out[name] = {"median_kcal": round(float(d_ok[f"{tag}_kcal"].median()), 0),
                         "median_protein_g": round(float(d_ok[f"{tag}_protein_g"].median()), 1),
                         "energy_ge25pct_food_only": pct(d_ok[f"{tag}_energy_ok25"]),
                         "energy_ge25pct_with_10g_oil": pct(d_ok[f"{tag}_energy_ok25_oil"]),
                         "energy_ge30pct_with_10g_oil": pct(d_ok[f"{tag}_energy_ok30_oil"]),
                         "protein_ge_minimum": pct(d_ok[f"{tag}_protein_ok"])}
        return out

    summary = {"meal_budget_share": share, "assumptions": {
        "reference_height_m": REF_HEIGHT_M, "activity_factor": ACTIVITY, "oil_kcal_10g": OIL_KCAL_10G,
        "protein_min_g_per_kg_day": {"ckd": 0.6, "other": 0.8}, "min_usable_g": MIN_USABLE_G,
        "min_staple_g": MIN_STAPLE_G, "min_ingredients": MIN_INGREDIENTS},
        "as_given": block(df[df.arm == "as_given"]),
        "all_strata": block(df[df.arm == "all_strata"]),
        "all_strata_by_stratum": {s: block(d) for s, d in df[df.arm == "all_strata"].groupby("strata")},
        "caveat": ("Synthetic profiles with a reference height; the upper bound is a ceiling on what a "
                   "compliant recipe can contain, not what a language model writes. Energy from IFCT 2017 "
                   "energy values of the listed foods; cooking losses ignored. The thresholds are design "
                   "choices for this analysis, not clinical targets.")}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("as_given", "all_strata")}, indent=1))
    for s, b in summary["all_strata_by_stratum"].items():
        print(s, "UB energy>=25%+oil", b["upper_bound"]["energy_ge25pct_with_10g_oil"]["pct"],
              "protein", b["upper_bound"]["protein_ge_minimum"]["pct"], "feasible", b["feasible_ge3_ingredients_ge10g"]["pct"],
              "scale median", b["scale_factor"]["median"])


if __name__ == "__main__":
    main()
