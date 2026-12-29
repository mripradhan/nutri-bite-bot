"""
Revision 4: repeated patient-grouped CV of the deployed model's configuration against the guideline rules.

The deployed model is the tuned ordinal XGBoost. hpo_final_eval.py (stage cv) already refits its tuned
configuration on 3 repeats x 3 patient-grouped folds of the TRAINING patients (repeated_cv.repeated_folds,
seeds 1000+r) and stores the held-out fold scores in reports/hpo/final_cv_scores.csv. The rules need no
fitting, so this script scores LabelGenerator.predict on exactly the same held-out folds and pairs the two.
The test set is never loaded.

Reported per target and metric:
  - mean and t-distribution 95% CI over the 9 fold estimates, for the model, the rules and the paired
    difference (the same summary as the revision 3 repeated-CV table, repeated_cv.summarize);
  - the Nadeau-Bengio corrected resampled t-test on the paired difference (model_comparison_stats),
    which accounts for the overlap between training sets.
Rules produce no probabilities, so AUROC is model-only.

    python clinical-models/deployed_vs_rules_cv.py [--tag v3.1]
Outputs: reports/hpo/deployed_vs_rules_cv_scores.csv, reports/hpo/deployed_vs_rules_cv.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch  # noqa: F401  -- before sklearn/xgboost, or torch's DLL init fails on Windows
import numpy as np
import pandas as pd

from evaluate_model1 import metrics
from model1_artifacts import TARGETS
from model_comparison_stats import corrected_resampled_ttest
from repeated_cv import METRIC_KEYS, _ci, repeated_folds
from train_model1 import LabelGenerator, load_frames

ROOT = Path(__file__).resolve().parent.parent
HPO_DIR = ROOT / "artifacts" / "models" / "reports" / "hpo"
MODEL_ARM = "xgboost"


def score_rules(train_df: pd.DataFrame, n_repeats: int, n_folds: int) -> pd.DataFrame:
    rows = []
    for r, fold, _tr, va in repeated_folds(train_df, n_repeats, n_folds):
        pred = LabelGenerator.predict(va)
        for target in TARGETS:
            mask = va[target].notna().to_numpy()
            y = va.loc[mask, target].astype(int).to_numpy()
            m = metrics(y, pred.loc[mask, target].to_numpy())
            rows.append({"repeat": r, "fold": fold, "target": target, "arm": "rules", "n_val": int(mask.sum()),
                         **{k: float(m[k]) for k in METRIC_KEYS if k in m}})
    return pd.DataFrame(rows)


def _ci_f(vals) -> dict:
    """repeated_cv._ci with plain floats, so the JSON and the console print cleanly."""
    c = _ci(vals)
    return {"n": int(c["n"]), "mean": float(c["mean"]), "sd": float(c["sd"]), "ci95": [float(x) for x in c["ci95"]]}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tag", default="v3.1")
    ap.add_argument("--cv-scores", type=Path, default=HPO_DIR / "final_cv_scores.csv")
    args = ap.parse_args()

    cv = pd.read_csv(args.cv_scores)
    model = cv[cv.arm == MODEL_ARM].copy()
    n_repeats, n_folds = int(model.repeat.nunique()), int(model.fold.nunique())
    df = load_frames(args.tag)
    train_df = df[df.split == "train"].reset_index(drop=True)  # same frame hpo_final_eval.stage_cv folds
    rules = score_rules(train_df, n_repeats, n_folds)

    # the folds must be the ones the model was scored on: same validation sizes per (repeat, fold, target)
    key = ["repeat", "fold", "target"]
    chk = model[key + ["n_val"]].merge(rules[key + ["n_val"]], on=key, suffixes=("_model", "_rules"))
    if len(chk) != len(model) or (chk.n_val_model != chk.n_val_rules).any():
        raise SystemExit("fold mismatch between final_cv_scores.csv and the regenerated folds")

    cols = key + ["arm"] + [k for k in METRIC_KEYS if k in model] + ["n_train", "n_val"]
    both = pd.concat([model[cols], rules.reindex(columns=cols)], ignore_index=True)
    both.to_csv(HPO_DIR / "deployed_vs_rules_cv_scores.csv", index=False)

    out = {"_about": "Deployed model configuration (tuned ordinal XGBoost) vs guideline rules, "
                     f"{n_repeats}x{n_folds} repeated patient-grouped CV on training patients "
                     "(same folds as final_cv_scores.csv). Test set not used.",
           "n_repeats": n_repeats, "n_folds": n_folds, "targets": {}}
    for target in TARGETS:
        m = model[model.target == target].sort_values(["repeat", "fold"]).reset_index(drop=True)
        r = rules[rules.target == target].sort_values(["repeat", "fold"]).reset_index(drop=True)
        n_train, n_val = float(m.n_train.mean()), float(m.n_val.mean())
        entry = {}
        for metric in METRIC_KEYS:
            if metric not in m:
                continue
            e = {"model": _ci_f(m[metric].to_numpy())}
            if metric in r and r[metric].notna().all():
                d = (m[metric] - r[metric]).to_numpy()
                e["rules"] = _ci_f(r[metric].to_numpy())
                e["diff"] = _ci_f(d)
                nb = corrected_resampled_ttest(d, n_train, n_val)
                e["diff_nadeau_bengio"] = {k: (round(float(v), 6) if isinstance(v, float) else
                                               [round(float(x), 4) for x in v] if isinstance(v, list) else v)
                                           for k, v in nb.items()}
            entry[metric] = e
        out["targets"][target] = entry
    (HPO_DIR / "deployed_vs_rules_cv.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

    print(f"{n_repeats}x{n_folds} CV, macro-F1: model vs rules, paired diff [t CI] / Nadeau-Bengio [CI], p")
    for target, e in out["targets"].items():
        f = e["f1_macro"]
        nb = f["diff_nadeau_bengio"]
        print(f"  {target:<24} {f['model']['mean']:.3f} {f['model']['ci95']}  {f['rules']['mean']:.3f} "
              f"{f['rules']['ci95']}  diff {f['diff']['mean']:+.3f} {f['diff']['ci95']}  NB {nb.get('ci95')} "
              f"p={nb.get('p')}")


if __name__ == "__main__":
    main()
