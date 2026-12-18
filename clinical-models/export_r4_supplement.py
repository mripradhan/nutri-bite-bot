"""Revision 4 supplement tables (Reviewer 2, comments 1 and 2a). Aggregate reports only (no MIMIC, no torch).

  r4_S3_hpo_search_space.tex   search spaces, budget, folds, objective (both models)
  r4_S3_hpo_results.tex        best configuration and CV score per model x target (equal budget)
  r4_S4_constraints.tex        per-target monotonic directions (config/monotonic_constraints.json)
  r4_S4_violations.tex         empirical violation rates of the final predictions (monotonicity_check.py)
  r4_model_comparison.tex      corrected t-test / DeLong / bootstrap with Holm (model_comparison_stats.py)
  r4_supplement.json           everything above, machine-readable

Any input that has not been generated yet is skipped with a note.   Run: python export_r4_supplement.py
"""
from __future__ import annotations

import json
from pathlib import Path

from export_supplement_tables import TARGET_LABEL, esc, table

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "artifacts" / "models" / "reports"
HPO = REPORTS / "hpo"
MONO = REPORTS / "monotonicity"
OUT = REPORTS / "supplement"
CONSTRAINTS = Path(__file__).resolve().parent / "config" / "monotonic_constraints.json"
TARGETS = list(TARGET_LABEL)
FEATURES = ["sbp", "dbp", "serum_potassium", "creatinine", "egfr", "hba1c", "fbs", "bmi", "serum_sodium"]

SPACE_ROWS = [
    ("TabNet", "$n_d = n_a$", "\\{8, 16, 24, 32, 48, 64\\}"), ("TabNet", "n\\_steps", "3--10"),
    ("TabNet", "$\\gamma$", "1.0--2.0"), ("TabNet", "$\\lambda_{sparse}$", "$10^{-6}$--$10^{-2}$ (log)"),
    ("TabNet", "learning rate", "$10^{-3}$--$3\\times10^{-2}$ (log)"), ("TabNet", "batch size", "\\{1024, 2048, 4096\\}"),
    ("TabNet", "virtual batch size", "\\{128, 256, 512\\}"), ("TabNet", "mask", "\\{sparsemax, entmax\\}"),
    ("TabNet", "class balancing", "on / off"), ("TabNet", "isotonic monotonic input transform", "on / off"),
    ("XGBoost", "max depth", "2--10"), ("XGBoost", "learning rate", "0.01--0.3 (log)"),
    ("XGBoost", "min child weight", "1--100 (log)"), ("XGBoost", "subsample", "0.5--1.0"),
    ("XGBoost", "colsample by tree", "0.5--1.0"), ("XGBoost", "$\\lambda$ (L2)", "$10^{-3}$--10 (log)"),
    ("XGBoost", "$\\alpha$ (L1)", "$10^{-3}$--10 (log)"),
    ("XGBoost", "trees", "up to 2000, early stopping 30 rounds"), ("XGBoost", "class weighting", "on / off"),
    ("XGBoost", "monotone constraints", "native, per target (fixed on)"),
]


def load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def fmt(x, nd=3):
    return "--" if x is None or x != x else f"{x:.{nd}f}"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    files, data, notes = {}, {}, []

    files["r4_S3_hpo_search_space.tex"] = table(
        "Hyperparameter search (Revision 4). Optuna TPE sampler (fixed seed) with median pruning; the same trial "
        "budget, the same three patient-grouped folds of the training patients (seed 2000, distinct from the "
        "evaluation folds) and the same objective (mean macro-F1) for both models. The held-out test set was not used. "
        "Per-target monotonic constraints (Table S4a) were fixed for both models.",
        "tab:r4-hpo-space", ["Model", "Hyperparameter", "Range"], [list(r) for r in SPACE_ROWS], "lll")

    summary = load(HPO / "hpo_summary.json")
    if summary:
        rows = []
        for model in ("tabnet", "xgboost"):
            for t in TARGETS:
                s = summary.get(f"{model}/{t}")
                if not s:
                    continue
                p = s["params"]
                cfg = ", ".join(f"{esc(k)}={v:.3g}" if isinstance(v, float) else f"{esc(k)}={v}" for k, v in p.items())
                rows.append([{"tabnet": "TabNet", "xgboost": "XGBoost"}[model], esc(TARGET_LABEL[t]),
                             str(s.get("equal_budget_n_trials") or s["n_finished"]), str(s["n_finished"]),
                             fmt(s["best_mean_macro_f1"]), fmt(s.get("mean_balanced_accuracy")),
                             fmt(s.get("mean_auroc_ovr_macro")), "\\scriptsize " + cfg])
        files["r4_S3_hpo_results.tex"] = table(
            "Best configuration per model and target (mean over the three inner folds). Winners are chosen from the "
            "same number of trials for both models (\\emph{budget}); \\emph{run} is the number of trials completed.",
            "tab:r4-hpo-results", ["Model", "Target", "Budget", "Run", "Macro-F1", "Bal. acc.", "AUROC", "Configuration"],
            rows, "llcccccp{6cm}")
        data["hpo"] = summary
    else:
        notes.append("hpo_summary.json not found (run hpo_search.py --export)")

    cons = load(CONSTRAINTS)
    sym = {1: "$+$", -1: "$-$", 0: "0"}
    rows = [[esc(f)] + [sym[cons["targets"][t]["constraints"].get(f, 0)] for t in TARGETS] for f in FEATURES]
    files["r4_S4_constraints.tex"] = table(
        "Per-target monotonic constraint directions (Revision 4): $+$ a higher value may only raise the predicted "
        "risk of that target's outcome, $-$ only lower it, 0 unconstrained (physiology ambiguous or indirect). "
        "Rationale and source for every non-zero cell in the supplementary file monotonic\\_constraints.json. "
        "Revisions 1--3 applied one shared direction vector to all four targets.",
        "tab:r4-constraints", ["Feature"] + [esc(TARGET_LABEL[t]) for t in TARGETS], rows, "l" + "c" * len(TARGETS))
    data["constraints"] = {t: cons["targets"][t]["constraints"] for t in TARGETS}
    data["constraints_status"] = cons.get("status")

    reports = sorted(MONO.glob("*.json")) if MONO.exists() else []
    if reports:
        rows, data["monotonicity"] = [], {}
        for rp in reports:
            r = json.loads(rp.read_text())
            data["monotonicity"][r["label"]] = r["results"]
            for t, feats in r["results"].items():
                for f, e in feats.items():
                    c, d = e["calibrated"], e["decision"]
                    rows.append([esc(r["label"]), esc(TARGET_LABEL[t]), esc(f), sym[e["direction"]],
                                 f"{c['pct_patients_with_violation']:.1f}", fmt(c["max_violation"], 4),
                                 f"{d['pct_patients_with_violation']:.1f}"])
        n = json.loads(reports[0].read_text())
        files["r4_S4_violations.tex"] = table(
            f"Empirical monotonicity of the final predictions: individual conditional expectation sweeps of each "
            f"constrained feature over its 1st--99th percentile ({n['n_grid']} points) for {n['n_patients']:,} held-out "
            f"test admissions, other features fixed. A violation is any step against the required direction "
            f"(tolerance {n['tol']:g}) in the expected severity $E[s]=\\sum_k k\\,p_k$ (0--2 scale); \\emph{{max}} is the "
            f"largest drop below the running maximum. Calibrated: the probabilities the portion engine uses; decision: the "
            f"class-balanced scores behind the label.",
            "tab:r4-violations", ["Model", "Target", "Feature", "Dir.", "\\% pts (cal.)", "Max (cal.)", "\\% pts (dec.)"],
            rows, "lllcccc")
    else:
        notes.append("no monotonicity reports (run monotonicity_check.py)")

    stats = load(HPO / "model_comparison_stats.json")
    if stats:
        rows = [[r["family"], esc(TARGET_LABEL.get(r["target"], r["target"])), esc(r["metric"]), esc(r["test"]),
                 fmt(r["tabnet"]), fmt(r["xgboost"]), fmt(r["diff_xgb_minus_tabnet"]),
                 f"[{fmt(r['ci95_low'])}, {fmt(r['ci95_high'])}]", fmt(r["p_holm"], 4)] for r in stats["rows"]]
        files["r4_model_comparison.tex"] = table(
            "TabNet vs XGBoost after equal-budget tuning. CV: Nadeau--Bengio corrected resampled $t$-test over the "
            "repeated patient-grouped folds. Test: DeLong test (AUROC, one-vs-rest per class) and paired bootstrap "
            "over patients (2,000 draws; macro-F1, balanced accuracy). Differences are XGBoost $-$ TabNet with 95\\% CI; "
            "$p$ Holm-adjusted within each family.",
            "tab:r4-comparison", ["Family", "Target", "Metric", "Test", "TabNet", "XGBoost", "Diff.", "95\\% CI", "$p_{Holm}$"],
            rows, "lllllcccc")
        data["comparison"] = stats
    else:
        notes.append("model_comparison_stats.json not found (run model_comparison_stats.py)")

    for name, body in files.items():
        (OUT / name).write_text(body, encoding="utf-8")
    (OUT / "r4_supplement.json").write_text(json.dumps({**data, "missing_inputs": notes}, indent=2), encoding="utf-8")
    print(f"wrote {len(files) + 1} files to {OUT}")
    for n_ in notes:
        print(f"  note: {n_}")


if __name__ == "__main__":
    main()
