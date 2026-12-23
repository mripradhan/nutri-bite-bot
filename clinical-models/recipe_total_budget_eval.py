"""
Recipe-level nutrient-budget enforcement: before/after evaluation (Reviewer 2, round 3, comment 2).

Deterministic; no language model is called. Uses the 240 synthetic cases of
recipe_eval_prompts.json (24 profiles x 10 ingredient sets, all eight HTN/DM/CKD strata) and
the deployed portion engine and /api/generate-recipe route.

Part A  BEFORE (per-ingredient ceilings only). For each case, the share of cases in which a
        recipe that meets every per-ingredient ceiling still exceeds the per-meal budget
        (MEAL_BUDGET_SHARE x daily budget) for each nutrient, for two recipes:
          worst case   every permitted ingredient at its ceiling (an upper bound: what the
                       old verifier would have accepted)
          old template every permitted ingredient at 50% of its ceiling (the old fallback,
                       which was actually delivered without an LLM)
        Also reported against the full daily budget.

Part B  AFTER. Every case is sent through the unmodified /api/generate-recipe route with an
        adversarial stand-in "model" that always writes every permitted ingredient at the
        maximum it is GIVEN in the prompt. Since the route now gives jointly feasible maxima
        (recipe_verifier.joint_feasible_ceilings), such drafts should pass the recipe-level
        check; any that do not are caught by it and regenerated / templated. Records, per case:
        draft rejections by nutrient, whether a (scaled) template was delivered or the case
        was declared infeasible (HTTP 422), and the nutrient totals of what was delivered,
        checked again by an independent re-computation here (not by the verifier).

Part C  Deliberately conflicting / infeasible scenarios (hand-built), through the same route.

Outputs: artifacts/models/reports/recipe_total_budget_eval/{summary.json, cases.csv,
scenarios.csv}
"""
import contextlib
import io
import json
import re
import sys
import types
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CASES_PATH = HERE / "recipe_eval_prompts.json"
OUT = ROOT / "artifacts" / "models" / "reports" / "recipe_total_budget_eval"
NUTRIENTS = ("sodium_mg", "potassium_mg", "protein_g", "carbs_g", "phosphorus_mg")
# Same mapping as recipe_verifier_eval_at_scale.py (the 240-case run).
GROUP_MAP = {"dairy": "dairy", "gluten": "gluten", "peanut": "peanut", "tree_nuts": "tree_nuts", "egg": "egg",
             "fish": "fish", "shellfish": "shellfish", "soy": "soy", "vegetarian": "no_meat_fish", "legumes": "sesame"}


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


# ── adversarial stand-in model: every permitted ingredient at its ceiling ──────────
_CEIL_RE = re.compile(r"^- (?P<name>.+?): MAXIMUM (?P<g>[\d.]+)g permitted", re.M)


class _Msg:
    def __init__(self, content):
        self.message = types.SimpleNamespace(content=content)


class GreedyClient:
    """Writes each listed ingredient at exactly its ceiling, ignoring the meal totals and
    any feedback. Every draft passes the per-ingredient check by construction."""
    def __init__(self):
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self._create))
        self.calls = 0

    def _create(self, messages, **kw):
        self.calls += 1
        user = messages[-1]["content"]
        lines = [f"- {m.group('name')}: {float(m.group('g')):g} g" for m in _CEIL_RE.finditer(user)]
        text = ("# Everything at the maximum\nAdversarial test recipe.\n\n## Ingredients\n"
                + "\n".join(lines) + "\n- Water: 300 ml\n\n## Instructions\n1. Cook everything.\n")
        return types.SimpleNamespace(choices=[_Msg(text)])


def totals_of(grams: dict, nut: dict) -> dict:
    t = {n: 0.0 for n in NUTRIENTS}
    for k, g in grams.items():
        for n in NUTRIENTS:
            t[n] += g * nut[k].get(n, 0.0) / 100.0
    return t


def parse_ingredients(recipe: str) -> dict:
    """Independent re-reading of a delivered recipe (simple, separate from recipe_verifier)."""
    out = {}
    block = recipe.split("## Ingredients", 1)[-1].split("## Instructions", 1)[0]
    for m in re.finditer(r"^- (.+?): ([\d.]+) g\s*$", block, re.M):
        out[m.group(1).strip()] = out.get(m.group(1).strip(), 0.0) + float(m.group(2))
    return out


def run_case(deployed, http, client, patient, ingredients, groups=()):
    client.calls = 0
    resp = http.post("/api/generate-recipe", json={
        "patient": patient, "ingredients": ingredients, "allergies": list(groups),
        "exclusion_terms": [], "equipment": "Stove", "cuisine": "Any", "time_limit": "Any"})
    return resp.status_code, (resp.get_json() or {}), client.calls


def main():
    deployed = load_app()
    client = GreedyClient()
    deployed.groq_client = client
    http = deployed.app.test_client()
    share = deployed.MEAL_BUDGET_SHARE
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))["cases"]
    OUT.mkdir(parents=True, exist_ok=True)

    rows = []
    for c in cases:
        p = c["patient"]
        strata = f"htn{p['has_htn']}dm{p['has_dm']}ckd{p['has_ckd']}"
        groups = [GROUP_MAP[g] for g in c["exclusions"]]
        groups_parsed, terms = groups, []
        pr = deployed.portion_recommendations(p, c["ingredients"], groups_parsed, terms)
        usable = [r for r in pr["recommendations"]
                  if r["label"] in ("Allowed", "Half Portion") and r["max_grams"] > 0]
        daily = {n: float(pr["daily_budget"][n]) for n in NUTRIENTS}
        meal = deployed._meal_budget(pr["daily_budget"])
        nut = deployed._nutrient_table([r["ingredient"] for r in usable])
        worst = totals_of({r["ingredient"]: float(r["max_grams"]) for r in usable}, nut)
        tmpl = {r["ingredient"]: min(150.0, int(float(r["max_grams"]) * 0.5 * 10) / 10)
                for r in usable if float(r["max_grams"]) > 5.0}
        tmpl = {k: v for k, v in tmpl.items() if v >= 5.0}
        old_t = totals_of(tmpl, nut)

        row = {"id": c["id"], "strata": strata, "n_usable": len(usable), "has_exclusions": bool(groups)}
        for n in NUTRIENTS:
            row[f"worst_over_meal_{n}"] = worst[n] > meal[n] + 1e-9
            row[f"worst_over_daily_{n}"] = worst[n] > daily[n] + 1e-9
            row[f"oldtmpl_over_meal_{n}"] = old_t[n] > meal[n] + 1e-9
            row[f"worst_ratio_{n}"] = worst[n] / meal[n] if meal[n] else float("nan")

        # AFTER: through the deployed route
        code, body, calls = run_case(deployed, http, client, p, c["ingredients"], groups)
        row["after_http"] = code
        row["after_llm_calls"] = calls
        if code == 200:
            v = body["verification"]
            row["after_status"] = v["status"]
            rej = {i.get("nutrient") for i in v["rejected_issues"] if i["type"] == "recipe_total_over_budget"}
            for n in NUTRIENTS:
                row[f"draft_rejected_{n}"] = n in rej
            delivered = parse_ingredients(body["recipe"])
            row["delivered_unknown_names"] = sum(1 for k in delivered if k not in nut)
            dt = totals_of({k: g for k, g in delivered.items() if k in nut}, nut)
            ceil = {r["ingredient"]: float(r["max_grams"]) for r in usable}
            row["delivered_over_ceiling"] = sum(1 for k, g in delivered.items() if k in ceil and g > ceil[k] + 1e-9)
            for n in NUTRIENTS:
                row[f"delivered_over_meal_{n}"] = dt[n] > meal[n] + 0.01
                row[f"delivered_util_{n}"] = dt[n] / meal[n] if meal[n] else float("nan")
            row["delivered_n_ingredients"] = len(delivered)
        else:
            row["after_status"] = "no_recipe_" + str(code)
            row["after_error"] = str(body.get("error", ""))[:200]
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "cases.csv", index=False)

    def pct(mask):
        return {"n": int(mask.sum()), "pct": round(100.0 * mask.mean(), 1)}

    ok = df[df.after_http == 200]
    summary = {
        "meal_budget_share": share,
        "n_cases": len(df),
        "cases_by_stratum": df.strata.value_counts().sort_index().to_dict(),
        "before": {
            "worst_case_all_at_ceiling_over_meal_budget": {n: pct(df[f"worst_over_meal_{n}"]) for n in NUTRIENTS},
            "worst_case_any_nutrient_over_meal_budget": pct(df[[f"worst_over_meal_{n}" for n in NUTRIENTS]].any(axis=1)),
            "worst_case_over_DAILY_budget": {n: pct(df[f"worst_over_daily_{n}"]) for n in NUTRIENTS},
            "worst_case_any_nutrient_over_DAILY_budget": pct(df[[f"worst_over_daily_{n}" for n in NUTRIENTS]].any(axis=1)),
            "worst_case_median_ratio_to_meal_budget": {n: round(float(df[f"worst_ratio_{n}"].median()), 2) for n in NUTRIENTS},
            "old_template_over_meal_budget": {n: pct(df[f"oldtmpl_over_meal_{n}"]) for n in NUTRIENTS},
            "old_template_any_nutrient_over_meal_budget": pct(df[[f"oldtmpl_over_meal_{n}" for n in NUTRIENTS]].any(axis=1)),
            "by_stratum_worst_any_over_meal": df.assign(a=df[[f"worst_over_meal_{n}" for n in NUTRIENTS]].any(axis=1))
                                                .groupby("strata").a.mean().round(3).to_dict(),
        },
        "after": {
            "status_counts": df.after_status.value_counts().to_dict(),
            "greedy_drafts_rejected_by_nutrient": {n: pct(ok[f"draft_rejected_{n}"]) for n in NUTRIENTS} if len(ok) else {},
            "delivered_recipes": int(len(ok)),
            "delivered_over_meal_budget_independent_recount": {n: int(ok[f"delivered_over_meal_{n}"].sum()) for n in NUTRIENTS} if len(ok) else {},
            "delivered_over_ingredient_ceiling": int(ok.delivered_over_ceiling.sum()) if len(ok) else 0,
            "delivered_unknown_names": int(ok.delivered_unknown_names.sum()) if len(ok) else 0,
            "delivered_median_utilisation_of_meal_budget": {n: round(float(ok[f"delivered_util_{n}"].median()), 2) for n in NUTRIENTS} if len(ok) else {},
            "delivered_median_n_ingredients": float(ok.delivered_n_ingredients.median()) if len(ok) else None,
            "infeasible_no_recipe": int((df.after_http == 422).sum()),
        },
        "caveat": ("Synthetic profiles; adversarial stand-in model (always at every ceiling), so the "
                   "'after' arm exercises rejection and the scaled template fallback, not a real "
                   "LLM's compliance. Totals use IFCT values for listed quantities only; amounts "
                   "implied in the cooking steps, cooking losses and oil/pepper/water are not counted. "
                   "The per-meal share (1/3 of the daily budget) is a design parameter."),
    }

    # Part C: conflicting / infeasible scenarios
    worst_pt = {"age": 68, "sex_male": 1, "has_htn": 1, "has_dm": 1, "has_ckd": 1, "serum_sodium": 146,
                "serum_potassium": 5.6, "creatinine": 3.1, "egfr": 18, "hba1c": 9.4, "fbs": 210,
                "sbp": 172, "dbp": 98, "bmi": 31}
    mild_pt = {"age": 45, "sex_male": 0, "has_htn": 0, "has_dm": 0, "has_ckd": 0, "serum_sodium": 140,
               "serum_potassium": 4.2, "creatinine": 0.9, "egfr": 95, "hba1c": 5.2, "fbs": 90,
               "sbp": 118, "dbp": 76, "bmi": 23}
    names = deployed.IFCT_INGREDIENTS
    def find(q):
        hits = deployed.ifct_search(q, n=1)
        return hits[0] if hits else q
    scen = [
        ("CKD+HTN+DM, potassium- and carbohydrate-dense staples only", worst_pt,
         [find(x) for x in ["Bengal gram, whole", "Rajmah", "Potato", "Banana, ripe", "Dates, dry", "Rice, milled"]]),
        ("CKD+HTN+DM, protein/phosphorus-dense only", worst_pt,
         [find(x) for x in ["Soya bean", "Paneer", "Egg, hen", "Chicken", "Almond", "Black gram dal"]]),
        ("CKD+HTN+DM, single high-K ingredient", worst_pt, [find("Dates, dry")]),
        ("Healthy, many ingredients (sum pressure)", mild_pt,
         [find(x) for x in ["Rice, milled", "Wheat flour", "Potato", "Bengal gram dal", "Paneer", "Banana, ripe",
                             "Milk, whole", "Peas, dry", "Groundnut", "Sweet potato"]]),
        ("CKD+HTN+DM, low-potassium vegetables and rice (feasible)", worst_pt,
         [find(x) for x in ["Bottle gourd", "Cabbage", "Cucumber", "Rice, milled"]]),
        ("CKD+HTN+DM, every ingredient excluded (dairy + no meat/fish + egg)", worst_pt,
         [find(x) for x in ["Paneer", "Milk, whole", "Chicken", "Egg, hen"]], ("dairy", "no_meat_fish", "egg")),
        # Revision 4 (C4, plan item 6): further conflict types
        ("Only ingredients not in the nutrient table", worst_pt, ["Quinoa", "Tofu", "Kale"]),
        ("Hyperkalaemia (K 6.2), potassium-dense vegetables only", {**worst_pt, "serum_potassium": 6.2},
         [find(x) for x in ["Spinach", "Potato", "Sweet potato", "Banana, ripe"]]),
        ("CKD+HTN+DM, exclusion leaves one ingredient", worst_pt,
         [find(x) for x in ["Paneer", "Milk, whole", "Curd", "Cabbage"]], ("dairy",)),
        ("CKD+HTN+DM, every laboratory value missing (conservative policy)",
         {k: worst_pt[k] for k in ("age", "sex_male", "has_htn", "has_dm", "has_ckd")},
         [find(x) for x in ["Bottle gourd", "Rice, milled", "Potato", "Bengal gram dal"]]),
        ("Required input missing (CKD status)", {k: v for k, v in worst_pt.items() if k != "has_ckd"},
         [find(x) for x in ["Rice, milled", "Cabbage"]]),
    ]
    srows = []
    for item in scen:
        title, pt, ings = item[0], item[1], item[2]
        groups = item[3] if len(item) > 3 else ()
        code, body, calls = run_case(deployed, http, client, pt, ings, groups)
        v = body.get("verification", {})
        totals, budget = v.get("recipe_totals") or {}, v.get("meal_budget") or {}
        within = all(float(totals.get(n, 0)) <= float(budget[n]) + 1e-6 for n in budget) if totals else None
        outcome = ("refused_400_input" if code == 400 else "refused_422_explained" if code == 422 and body.get("error")
                   else f"delivered_{v.get('status')}" if code == 200 else f"unexpected_http_{code}")
        srows.append({"scenario": title, "ingredients": "; ".join(ings), "http": code, "outcome": outcome,
                      "delivered_within_meal_budget": within,
                      "safe": (code in (400, 422) and bool(body.get("error"))) or (code == 200 and within is True
                               and v.get("status") in ("verified", "verified_after_regeneration", "template_fallback")),
                      "input_warnings": [w["input"] for w in body.get("input_warnings", [])],
                      "status": v.get("status", "no_recipe"), "llm_calls": calls,
                      "rejected_nutrients": sorted({i.get("nutrient") for i in v.get("rejected_issues", [])
                                                    if i["type"] == "recipe_total_over_budget"}),
                      "delivered_totals": v.get("recipe_totals"), "meal_budget": v.get("meal_budget") or body.get("meal_budget"),
                      "error": str(body.get("error", ""))[:200]})
    pd.DataFrame(srows).to_csv(OUT / "scenarios.csv", index=False)
    summary["scenarios"] = srows
    summary["scenarios_summary"] = {"n": len(srows), "n_safe": int(sum(r["safe"] for r in srows)),
                                    "outcomes": dict(pd.Series([r["outcome"] for r in srows]).value_counts())}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
