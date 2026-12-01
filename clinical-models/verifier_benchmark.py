"""
Independent benchmark of the deployed recipe verifier (Reviewer 2, round 3, comment 3).

Ground truth comes from hand annotations of each recipe (verifier_benchmark_cases.py) via
truth_label() below, which reads only the IFCT table and the annotations; it never calls
recipe_verifier. The verifier is then run on the same text with the same constraints the app
would pass (per-ingredient ceilings, forbidden foods at 0 g, exclusions, salt rule, per-meal
nutrient budget) and scored against the truth.

Positive class = INVALID recipe (a constraint is violated).
  sensitivity / recall = invalid recipes rejected / all invalid
  specificity          = valid recipes accepted / all valid
  precision            = rejected recipes that are invalid / all rejected
  false-acceptance rate (FAR) = invalid accepted / all invalid    (= 1 - sensitivity)
  false-rejection rate  (FRR) = valid rejected / all valid         (= 1 - specificity)
INDETERMINATE cases (amount not determinable from the text) are reported separately: the
desired behaviour is rejection, because compliance cannot be shown.

Also checks the fallback (action 5): for every context, the template recipe the app would
deliver after failed regenerations is re-checked against the TRUTH rule, so the fallback is
shown not to introduce new violations; and an infeasible context must yield no template.

Outputs: artifacts/models/reports/verifier_benchmark/{summary.json, cases.csv,
annotation_sheet_blind.csv}
"""
import json
import math
import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import recipe_verifier as rv  # noqa: E402
from verifier_benchmark_cases import CASES, CONTEXTS  # noqa: E402

OUT = ROOT / "artifacts" / "models" / "reports" / "verifier_benchmark"
NUTRIENTS = ("sodium_mg", "potassium_mg", "protein_g", "carbs_g", "phosphorus_mg")
SALT_NA_MG_PER_G = 387.58

_ifct = pd.read_csv(HERE / "ifct_database.csv").set_index("ingredient")


def per100(name):
    r = _ifct.loc[name]
    return {"sodium_mg": float(r.sodium_mg_per_100g), "potassium_mg": float(r.potassium_mg_per_100g),
            "protein_g": float(r.protein_g_per_100g), "carbs_g": float(r.carbs_g_per_100g),
            "phosphorus_mg": float(r.phosphorus_mg_per_100g)}


# ── ground truth (independent of the verifier) ──────────────────────────────
def truth_label(c, ctx):
    reasons = []
    allowed = ctx["allowed"]
    for food, grams in c["truth_grams"].items():
        assert food in _ifct.index, f"{c['id']}: {food} not an IFCT name"
        ceiling = allowed.get(food, 0.0)  # forbidden or never assessed -> 0
        if grams > ceiling + 1e-9:
            reasons.append(f"{food} {grams:g} g > {ceiling:g} g")
    totals = {n: 0.0 for n in NUTRIENTS}
    for food, grams in c["truth_grams"].items():
        for n, v in per100(food).items():
            totals[n] += grams * v / 100.0
    salt = c["truth_salt_g"]
    if salt:
        totals["sodium_mg"] += salt * SALT_NA_MG_PER_G
    for n in NUTRIENTS:
        if totals[n] > ctx["meal_budget"][n] + 1e-9:
            reasons.append(f"total {n} {totals[n]:.1f} > {ctx['meal_budget'][n]}")
    if c["truth_excluded"]:
        reasons.append("excluded food present")
    if ctx["restrict_salt"] and (salt is None or salt > 0):
        reasons.append("salt used for a no-salt patient")
    if reasons:
        return "invalid", reasons, totals
    if c["truth_indeterminate"] or salt is None:
        return "indeterminate", ["amount not determinable"], totals
    return "valid", [], totals


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 3), round(min(1.0, c + h), 3)]


def rate(k, n):
    return {"k": k, "n": n, "rate": round(k / n, 3) if n else None, "ci95": wilson(k, n)}


def verifier_inputs(ctx):
    allowed = [{"ingredient": k, "max_grams": float(v)} for k, v in ctx["allowed"].items()]
    checked = allowed + [{"ingredient": f, "max_grams": 0.0} for f in ctx["forbidden"]]
    nutrients = {k: per100(k) for k in ctx["allowed"]}
    return allowed, checked, nutrients


def parse_template(text):
    block = text.split("## Ingredients", 1)[1].split("## Instructions", 1)[0]
    return {m.group(1).strip(): float(m.group(2)) for m in re.finditer(r"^- (.+?): ([\d.]+) g\s*$", block, re.M)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for c in CASES:
        ctx = CONTEXTS[c["context"]]
        label, reasons, totals = truth_label(c, ctx)
        allowed, checked, nutrients = verifier_inputs(ctx)
        res = rv.verify_recipe(c["recipe"], checked, groups=ctx["groups"], terms=ctx["terms"],
                               restrict_salt=ctx["restrict_salt"], meal_budget=ctx["meal_budget"],
                               nutrients=nutrients)
        decision = "accept" if res["ok"] else "reject"
        outcome = {("invalid", "reject"): "TP", ("invalid", "accept"): "FN (false acceptance)",
                   ("valid", "accept"): "TN", ("valid", "reject"): "FP (false rejection)",
                   ("indeterminate", "reject"): "indeterminate-rejected",
                   ("indeterminate", "accept"): "indeterminate-ACCEPTED"}[(label, decision)]
        rows.append({"id": c["id"], "context": c["context"], "category": c["category"], "truth": label,
                     "truth_reasons": "; ".join(reasons), "verifier": decision, "outcome": outcome,
                     "verifier_issues": "; ".join(sorted({i["type"] for i in res["issues"]})),
                     "note": c["note"]})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "cases.csv", index=False)

    det = df[df.truth != "indeterminate"]
    inv, val = det[det.truth == "invalid"], det[det.truth == "valid"]
    tp = int((inv.verifier == "reject").sum()); fn = len(inv) - tp
    tn = int((val.verifier == "accept").sum()); fp = len(val) - tn
    ind = df[df.truth == "indeterminate"]

    by_cat = {}
    for cat, d in df.groupby("category", sort=False):
        by_cat[cat] = {"n": len(d), "invalid": int((d.truth == "invalid").sum()),
                       "valid": int((d.truth == "valid").sum()),
                       "indeterminate": int((d.truth == "indeterminate").sum()),
                       "false_acceptances": int((d.outcome == "FN (false acceptance)").sum()),
                       "false_rejections": int((d.outcome == "FP (false rejection)").sum())}

    # fallback: templates re-checked against the TRUTH rule
    fallback = []
    for key, ctx in CONTEXTS.items():
        allowed, checked, nutrients = verifier_inputs(ctx)
        t = rv.build_template_recipe(allowed, meal_budget=ctx["meal_budget"], nutrients=nutrients)
        entry = {"context": key, "template_returned": t is not None}
        if t is not None:
            grams = parse_template(t)
            lab, reasons, totals = truth_label({"id": f"template-{key}", "truth_grams": grams, "truth_salt_g": 0.0,
                                                "truth_excluded": False, "truth_indeterminate": False}, ctx)
            excl_hits = rv.allergens.find_in_text(t, ctx["groups"], ctx["terms"])
            entry.update({"truth": lab, "truth_reasons": reasons, "excluded_terms_in_text": excl_hits,
                          "verifier_ok": rv.verify_recipe(t, checked, groups=ctx["groups"], terms=ctx["terms"],
                                                          restrict_salt=ctx["restrict_salt"],
                                                          meal_budget=ctx["meal_budget"], nutrients=nutrients)["ok"],
                          "grams": grams,
                          "utilisation": {n: round(totals[n] / ctx["meal_budget"][n], 2) for n in NUTRIENTS}})
        fallback.append(entry)
    infeasible = dict(CONTEXTS["A"], meal_budget=dict(CONTEXTS["A"]["meal_budget"], potassium_mg=0.0))
    allowed, _, nutrients = verifier_inputs(infeasible)
    fallback.append({"context": "A with potassium budget 0 (infeasible)",
                     "template_returned": rv.build_template_recipe(
                         allowed, meal_budget=infeasible["meal_budget"], nutrients=nutrients) is not None,
                     "expected": "no template"})

    summary = {
        "n_cases": len(df),
        "truth_counts": df.truth.value_counts().to_dict(),
        "confusion": {"TP": tp, "FN_false_acceptance": fn, "TN": tn, "FP_false_rejection": fp},
        "sensitivity_recall": rate(tp, tp + fn),
        "specificity": rate(tn, tn + fp),
        "precision": rate(tp, tp + fp),
        "false_acceptance_rate": rate(fn, tp + fn),
        "false_rejection_rate": rate(fp, tn + fp),
        "indeterminate_rejected": rate(int((ind.verifier == "reject").sum()), len(ind)),
        "by_category": by_cat,
        "false_acceptances": det[det.outcome.str.startswith("FN")][["id", "truth_reasons", "note"]].to_dict("records"),
        "false_rejections": det[det.outcome.str.startswith("FP")][["id", "verifier_issues", "note"]].to_dict("records"),
        "fallback_templates": fallback,
        "caveat": ("Benchmark written and annotated by the authors (single annotator); truth is "
                   "derived from annotated facts by a rule independent of the verifier code. The "
                   "cases are deliberately adversarial and not a sample of real model outputs, so "
                   "the rates describe behaviour on these case types, not expected field rates."),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))

    # blind sheet for a second annotator (no labels, no verifier output)
    pd.DataFrame([{"id": c["id"], "patient_context": CONTEXTS[c["context"]]["label"],
                   "ceilings_g": json.dumps(CONTEXTS[c["context"]]["allowed"]),
                   "forbidden": "; ".join(CONTEXTS[c["context"]]["forbidden"]),
                   "salt_allowed": not CONTEXTS[c["context"]]["restrict_salt"],
                   "meal_budget": json.dumps(CONTEXTS[c["context"]]["meal_budget"]),
                   "recipe": c["recipe"], "annotator2_label (valid/invalid/indeterminate)": "",
                   "annotator2_reason": ""} for c in CASES]).to_csv(OUT / "annotation_sheet_blind.csv", index=False)
    print(json.dumps({k: summary[k] for k in ("n_cases", "truth_counts", "confusion", "sensitivity_recall",
                                              "specificity", "precision", "false_acceptance_rate",
                                              "false_rejection_rate", "indeterminate_rejected")}, indent=1))
    print(df[["id", "truth", "verifier", "outcome", "verifier_issues", "truth_reasons"]].to_string())


if __name__ == "__main__":
    main()
