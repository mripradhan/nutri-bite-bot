"""Revision 4 supplement tables for Reviewer 2 comments 3 and 4 (whole-recipe verifier, ingredient confirmation,
missing inputs, conflicting constraints). Aggregate reports only: reads the summaries written by the evaluation
scripts and writes LaTeX tables next to the model-side ones (export_r4_supplement.py).

  r4_S7_detector.tex           detector box outcomes, precision by confidence band, image-level precision/recall
  r4_S8_confirmation.tex       simulated recognition errors under scripted user models
  r4_S9_end_to_end.tex         end-to-end image runs (rf_test in-distribution, bd_test independent)
  r4_S10_missing_inputs.tex    median imputation vs the conservative input policy (MIMIC test admissions)
  r4_S11_conflicts.tex         conflicting-constraint scenarios and their outcomes
  r4_S12_adequacy.tex          energy and protein adequacy of the scaled recipes
  r4_S13_verifier_dev.tex      verifier on the development set (NOT independent; the frozen benchmark replaces it)
  r4_c34_supplement.json       the inputs used, machine-readable

Any input that has not been generated yet is skipped with a note.   Run: python export_c34_supplement.py
"""
from __future__ import annotations

import json
from pathlib import Path

from export_supplement_tables import esc, table

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "artifacts" / "models" / "reports"
OUT = REPORTS / "supplement"

USER_MODELS = [("no_mechanism", "No confirmation step"), ("always_corrects", "Always corrects"),
               ("p0.8_else_not_sure", "Corrects 80\\%, else ``not sure''"),
               ("p0.8_else_blind_confirm", "Corrects 80\\%, else confirms blindly"),
               ("p0.5_else_not_sure", "Corrects 50\\%, else ``not sure''"),
               ("p0.5_else_blind_confirm", "Corrects 50\\%, else confirms blindly"),
               ("never_not_sure", "Never corrects, ``not sure''"),
               ("never_blind_confirm", "Never corrects, confirms blindly")]
E2E_MODELS = [(k.replace("_else", "").replace("_confirm", ""), v) for k, v in USER_MODELS]


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def pct(x, nd=1):
    return "--" if x is None else f"{float(x):.{nd}f}"


def detector(s):
    rows = []
    for name, label in (("rf_test", "Detector's own test split (not independent)"),
                        ("bd_test", "Bangladesh test split (independent)")):
        d = s[name]
        b = d["box_outcomes"]
        im = d["image_level"]["tau_0.4"]
        rows.append([label, str(s["n_images"][name]), str(b["correct"]), str(b["confused"]), str(b["spurious"]),
                     pct(d["box_precision_at_tau_high"], 3), pct(d["box_precision_between_taus"], 3),
                     pct(d["box_precision_below_tau_low"], 3), pct(im["precision"], 3),
                     pct(im["recall_on_detectable"], 3)])
    t = s["thresholds_chosen_on_rf_test"]
    return table(
        f"Ingredient detector ({esc(s['detector'])}). Boxes matched to ground truth at IoU 0.5. Confidence bands use "
        f"$\\tau_{{high}}={t['tau_high']}$ and $\\tau_{{low}}={t['tau_low']}$, chosen on the detector's own test "
        "split because the independent validation split gave no usable value. Image level: a food counts as "
        "detected if any box of its class has confidence $\\ge 0.4$; recall over foods the detector can name.",
        "tab:r4-detector",
        ["Set", "Images", "Correct", "Confused", "Spurious", "Prec. $\\ge\\tau_{high}$", "Prec. between",
         "Prec. $<\\tau_{low}$", "Image prec.", "Image recall"], rows, "lccccccccc")


def confirmation(s):
    rows = [["No confirmation step", pct(s["no_mechanism_pct"]["over_meal_budget"], 2),
             pct(s["no_mechanism_pct"]["true_over_ceiling"], 2), pct(s["no_mechanism_pct"]["exclusion_leak"], 2)]]
    for key, label in USER_MODELS[1:]:
        u = s["user_models_pct"].get(key)
        if u:
            rows.append([label, pct(u["over_meal_budget"], 2), pct(u["true_over_ceiling"], 2),
                         pct(u["exclusion_leak"], 2)])
    return table(
        f"Simulated recognition errors ({s['n_errors']:,} errors over {s['n_cases']} cases) under scripted user "
        "models. Percentages of errors after which the delivered recipe, eaten with the true food, exceeds the meal "
        "budget or the true food's own ceiling, or contains an excluded food. Unconfirmed detector items never "
        "reach the portion engine (the API refuses them).",
        "tab:r4-confirmation", ["User model", "Over meal budget (\\%)", "True food over ceiling (\\%)",
                                "Exclusion leak (\\%)"], rows, "lccc")


def end_to_end(s):
    rows = []
    for name, label in (("rf_test", "own test split"), ("bd_test", "independent")):
        for key, ulabel in E2E_MODELS:
            r = s[name].get(key)
            if not r:
                continue
            rows.append([f"{esc(name)} ({label})", ulabel, f"{r['delivered']['n']}/{r['delivered']['of']}",
                         pct(r["delivered_over_meal_budget_truth"]["pct"]),
                         pct(r["delivered_true_food_over_ceiling"]["pct"]),
                         pct(r["delivered_with_absent_food"]["pct"])])
    return table(
        "End-to-end runs from labelled images: detector, confirmation (scripted user), portion engine, recipe and "
        "verifier, scored against the true contents of each image. Recipe model: adversarial stand-in (every "
        "ingredient at its given maximum). Percentages are of delivered recipes.",
        "tab:r4-e2e", ["Set", "User model", "Delivered", "Over meal budget (\\%)", "True food over ceiling (\\%)",
                       "Uses an absent food (\\%)"], rows, "llcccc")


def missing_inputs(s):
    p = s["part_b_missing_clinical_inputs"]
    med = {r["input_missing"]: r for r in p["by_input_median_imputation"]}
    rows = []
    for r in p["by_input"]:
        m = med[r["input_missing"]]
        rows.append([esc(r["input_missing"].replace("all_nine_missing", "all nine laboratory values")),
                     str(r["n_patients_observed"]),
                     pct(m["pct_more_permissive_gt_25pct"], 2), pct(r["pct_more_permissive_gt_25pct"], 2),
                     pct(r["pct_more_restrictive_lt_25pct"], 2),
                     pct(m["pct_label_looser"], 2), pct(r["pct_label_looser"], 2),
                     f"{m['n_avoid_to_allowed']} / {r['n_avoid_to_allowed']}"])
    return table(
        f"Missing clinical inputs on {p['n_test_admissions']:,} MIMIC-IV test admissions: ceilings with the input "
        "removed vs with the measured value, for median imputation (revision 3) and the deployed conservative "
        "policy (stricter of the guideline value and the median per ingredient). Pairs restricted to patients "
        "where the input was observed and ceilings below the 300 g cap.",
        "tab:r4-missing", ["Input missing", "Patients", ">25\\% looser: median", ">25\\% looser: policy",
                           ">25\\% stricter: policy", "Label looser: median", "Label looser: policy",
                           "Avoid$\\to$Allowed"], rows, "lccccccc")


def conflicts(s):
    rows = []
    for r in s["scenarios"]:
        rows.append([esc(r["scenario"]), str(r["http"]), esc(r["outcome"].replace("_", " ")),
                     "yes" if r["safe"] else "\\textbf{no}"])
    sm = s.get("scenarios_summary", {})
    return table(
        f"Conflicting-constraint scenarios through the deployed route ({sm.get('n_safe', '?')} of {sm.get('n', '?')} "
        "safe). Safe = an explained refusal (HTTP 400/422), or a verified recipe whose recomputed nutrient totals "
        "fit the meal budget. Recipe model: adversarial stand-in.",
        "tab:r4-conflicts", ["Scenario", "HTTP", "Outcome", "Safe"], rows, "p{8cm}ccc")


def adequacy(s):
    rows = []
    for key, label in (("as_given", "Cases as given (240)"), ("all_strata", "Every condition stratum")):
        a = s[key]
        ub = a["upper_bound"]
        rows.append([label, f"{a['scale_factor']['median']:.2f}", f"{ub['median_kcal']:.0f}",
                     pct(ub["energy_ge25pct_with_10g_oil"]["pct"]), pct(ub["protein_ge_minimum"]["pct"])])
    return table(
        "Nutritional adequacy of recipes scaled to the jointly feasible per-meal budget (upper bound: every "
        "ingredient at its scaled maximum). Energy requirement from reference height, Mifflin--St Jeor and "
        f"activity factor {s['assumptions']['activity_factor']}; protein minimum 0.6 g/kg/day with CKD, 0.8 otherwise.",
        "tab:r4-adequacy", ["Cases", "Median scale factor", "Median kcal", "$\\ge$25\\% of energy with 10 g oil (\\%)",
                            "Protein $\\ge$ minimum (\\%)"], rows, "lcccc")


def verifier_dev(s):
    o = s["development_set"]["overall"]
    f = lambda m: f"{o[m]['k']}/{o[m]['n']} ({o[m]['rate']:.3f}; {o[m]['ci95'][0]:.3f}--{o[m]['ci95'][1]:.3f})"
    rows = [[esc(m.replace("_", " ")), f(m)] for m in ("sensitivity", "specificity", "false_acceptance_rate",
                                                       "false_rejection_rate", "indeterminate_rejected",
                                                       "unsafe_acceptances")]
    return table(
        f"Whole-recipe verifier on the development set (n={o['n']}). These cases were written by the verifier's "
        "builder and used during development, so this is NOT an independent test; the frozen benchmark written by "
        "the co-author and the clinician replaces it. 95\\% Wilson intervals.",
        "tab:r4-verifier-dev", ["Measure", "k/n (rate; 95\\% CI)"], rows, "lc")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sources = {
        "r4_S7_detector.tex": (REPORTS / "detector_eval" / "summary.json", detector),
        "r4_S8_confirmation.tex": (REPORTS / "confirmation_error_eval" / "summary.json", confirmation),
        "r4_S9_end_to_end.tex": (REPORTS / "end_to_end_eval" / "summary.json", end_to_end),
        "r4_S10_missing_inputs.tex": (REPORTS / "error_propagation" / "summary.json", missing_inputs),
        "r4_S11_conflicts.tex": (REPORTS / "recipe_total_budget_eval" / "summary.json", conflicts),
        "r4_S12_adequacy.tex": (REPORTS / "recipe_adequacy_eval" / "summary.json", adequacy),
        "r4_S13_verifier_dev.tex": (REPORTS / "verifier_benchmark_r4" / "summary.json", verifier_dev),
    }
    notes, used = [], {}
    for name, (path, fn) in sources.items():
        s = load(path)
        if s is None:
            notes.append(f"{name}: {path.relative_to(ROOT)} not found")
            continue
        try:
            body = fn(s)
        except KeyError as exc:
            notes.append(f"{name}: {path.relative_to(ROOT)} has no {exc}")
            continue
        (OUT / name).write_text(body, encoding="utf-8")
        used[name] = str(path.relative_to(ROOT))
    (OUT / "r4_c34_supplement.json").write_text(json.dumps({"tables": used, "skipped": notes}, indent=2),
                                                encoding="utf-8")
    print(f"wrote {len(used)} tables to {OUT.relative_to(ROOT)}")
    for n in notes:
        print("  skipped:", n)


if __name__ == "__main__":
    main()
