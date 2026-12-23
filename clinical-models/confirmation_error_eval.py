"""
Revision 4 (Reviewer 2, comment 4): simulated recognition errors WITH the confirmation mechanism
(ingredient_confirmation.py). Deterministic; no language model, no detector, no external service.

Errors: exactly the substitution errors of error_propagation_eval.py (read from its substitution.csv: each
ingredient of each of the 240 synthetic cases "recognised" as a different IFCT food of the same category).
Under the mechanism every detected item must be answered by the user before it is used (the API refuses
unconfirmed detector items), so there is no silent propagation by construction; what remains depends on the
user's answer:
  corrects        the user replaces the wrong food by the true one -> the true food's ceiling
  not sure        the user marks the item "not sure" -> the most restrictive ceiling and the worst-case nutrient
                  vector over the candidates (the detected food and its curated look-alikes). Protective only if
                  the true food is among the candidates.
  blind confirm   the user confirms the wrong food -> the same as no mechanism
User models (expected values over the errors, exact, no sampling):
  always          corrects every flagged error
  p = 0.8, 0.5    corrects with probability p; otherwise "not sure" (A) or blind confirm (B)
  never           never corrects: "not sure" (A, the fallback alone) or blind confirm (B, no protection)
Outcome per error, as in error_propagation_eval.py: the template recipe built from the SHOWN ceilings (and, for
"not sure", the worst-case nutrients), eaten as the TRUE foods; over the per-meal budget? true food eaten over
its own ceiling? an Avoid or excluded food shown as usable?

Outputs: artifacts/models/reports/confirmation_error_eval/{summary.json, errors.csv}
"""
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(HERE)]
from error_propagation_eval import load_app, CASES_PATH, GROUP_MAP, NUTRIENTS, USABLE  # noqa: E402

SUBS = ROOT / "artifacts" / "models" / "reports" / "error_propagation" / "substitution.csv"
OUT = ROOT / "artifacts" / "models" / "reports" / "confirmation_error_eval"


def template_outcome(rv, shown, meal, per100, true_food, wrong, true_ceiling, nutrients_override=None):
    """Template from the shown ceilings, eaten as the true foods: (over meal budget, true food over its ceiling)."""
    allowed = [{"ingredient": k, "max_grams": float(d["max_grams"])} for k, d in shown.items()
               if d["label"] in USABLE and d["max_grams"] > 0]
    nut = {a["ingredient"]: per100[a["ingredient"]] for a in allowed}
    nut.update({k: v for k, v in (nutrients_override or {}).items() if k in nut})
    tmpl = rv.build_template_recipe(allowed, meal_budget=meal, nutrients=nut)
    if not tmpl:
        return False, False, False
    grams = {}
    for ln in tmpl.split("## Ingredients", 1)[1].split("## Instructions", 1)[0].splitlines():
        if ln.startswith("- ") and ln.rstrip().endswith(" g"):
            name, q = ln[2:].rsplit(":", 1)
            grams[name.strip()] = float(q.strip()[:-1])
    real = {(true_food if k == wrong else k): g for k, g in grams.items()}
    tot = {n: sum(g * per100[k][n] / 100 for k, g in real.items()) for n in NUTRIENTS}
    over_budget = any(tot[n] > meal[n] + 1e-6 for n in NUTRIENTS)
    over_ceiling = wrong in grams and real[true_food] > true_ceiling + 1e-9
    return over_budget, over_ceiling, True


def main():
    app = load_app()
    import recipe_verifier as rv
    import ingredient_confirmation as ic
    cases = {c["id"]: c for c in json.loads(CASES_PATH.read_text(encoding="utf-8"))["cases"]}
    cat = app._ifct_df.set_index("ingredient")["category"].to_dict()
    per100 = {ing: app.ENGINE.ifct.get_nutrients_per_100g(ing) for ing in cat}
    subs = pd.read_csv(SUBS)
    look = ic.lookalike_map()

    rows, cache = [], {}
    for s in subs.itertuples():
        c = cases[s.case]
        p, groups = c["patient"], [GROUP_MAP[g] for g in c["exclusions"]]
        ings = [i for i in c["ingredients"] if i in cat]
        key = s.case
        if key not in cache:
            r = app.portion_recommendations(p, ings, groups, [])
            cache[key] = ({d["ingredient"]: d for d in r["recommendations"]}, app._meal_budget(r["daily_budget"]))
        truth, meal = cache[key]
        t = truth[s.true_food]
        detected = [s.detected_as if x == s.true_food else x for x in ings]

        # "not sure": candidates = the detected food + its look-alikes (what triage offers)
        cands = list(dict.fromkeys([s.detected_as, *look.get(s.detected_as, [])]))
        unc = {s.detected_as: cands}
        names = list(dict.fromkeys([x for x in detected if x != s.detected_as] + cands))
        r = app.portion_recommendations(p, names, groups, [], unc)
        shown_ns = {d["ingredient"]: d for d in r["recommendations"]}
        worst = ic.worst_case_nutrients(unc, {k: per100[k] for k in cands})
        ns_budget, ns_ceiling, _ = template_outcome(rv, shown_ns, meal, per100, s.true_food, s.detected_as,
                                                    float(t["max_grams"]), worst)
        m = shown_ns[s.detected_as]
        rows.append({
            "case": s.case, "strata": s.strata, "true_food": s.true_food, "detected_as": s.detected_as,
            "true_in_candidates": s.true_food in cands, "n_candidates": len(cands),
            "true_label": t["label"], "true_ceiling_g": float(t["max_grams"]),
            "notsure_label": m["label"], "notsure_ceiling_g": float(m["max_grams"]),
            "notsure_ceiling_le_true": float(m["max_grams"]) <= float(t["max_grams"]) + 1e-9,
            "notsure_over_meal_budget": ns_budget, "notsure_true_over_ceiling": ns_ceiling,
            "notsure_avoid_shown_usable": t["label"] == "Avoid" and m["label"] in USABLE,
            "notsure_exclusion_leak": t["label"] == "Excluded" and m["label"] in USABLE,
            # blind confirm = the no-mechanism outcome recorded by error_propagation_eval
            "blind_over_meal_budget": isinstance(s.eaten_over_meal_budget, str) and len(s.eaten_over_meal_budget) > 0,
            "blind_true_over_ceiling": bool(s.eaten_over_true_ceiling),
            "blind_avoid_shown_usable": bool(s.avoid_shown_usable), "blind_exclusion_leak": bool(s.exclusion_leak),
        })
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "errors.csv", index=False)

    def rate(col):
        return float(df[col].mean())

    outcomes = {k: {"not_sure": rate(f"notsure_{k}"), "blind_confirm": rate(f"blind_{k}"), "correct": 0.0}
                for k in ("over_meal_budget", "true_over_ceiling", "avoid_shown_usable", "exclusion_leak")}

    def user_model(p_correct, fallback):
        return {k: round(100 * ((1 - p_correct) * v[fallback] + p_correct * v["correct"]), 2)
                for k, v in outcomes.items()}

    summary = {
        "n_errors": int(len(df)), "n_cases": int(df.case.nunique()),
        "silent_propagation": "0 by construction: the API refuses unconfirmed detector items "
                              "(tests/test_ingredient_confirmation.py)",
        "no_mechanism_pct": {k: round(100 * v["blind_confirm"], 2) for k, v in outcomes.items()},
        "user_models_pct": {
            "always_corrects": user_model(1.0, "not_sure"),
            "p0.8_else_not_sure": user_model(0.8, "not_sure"), "p0.8_else_blind_confirm": user_model(0.8, "blind_confirm"),
            "p0.5_else_not_sure": user_model(0.5, "not_sure"), "p0.5_else_blind_confirm": user_model(0.5, "blind_confirm"),
            "never_not_sure": user_model(0.0, "not_sure"), "never_blind_confirm": user_model(0.0, "blind_confirm")},
        "fallback_coverage": {
            "pct_true_food_among_candidates": round(100 * df.true_in_candidates.mean(), 2),
            "median_n_candidates": float(df.n_candidates.median()),
            "not_sure_when_true_among_candidates_pct": {
                k: round(100 * float(df.loc[df.true_in_candidates, f"notsure_{k}"].mean()), 2)
                for k in ("over_meal_budget", "true_over_ceiling", "avoid_shown_usable", "exclusion_leak")},
            "not_sure_ceiling_never_above_true_when_covered":
                bool(df.loc[df.true_in_candidates, "notsure_ceiling_le_true"].all())},
        "caveat": ("Substitution errors are simulated as a random same-category food, which is often not a visual "
                   "look-alike, so the curated look-alike candidates cover only part of them; real detector "
                   "confusions are measured separately on labelled images. User behaviour is modelled, not "
                   "observed (no user study)."),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
