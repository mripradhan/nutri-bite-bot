"""
Empirical monotonicity of the FINAL predictions (Revision 4, Reviewer 2 comment 2a).

For TabNet the constraint is an isotonic transform of the INPUTS, and for XGBoost multi-class
models monotone_constraints act on each class's raw score; neither guarantees by itself that the
expected risk score E[severity] = sum_k k * p_k (what the portion engine consumes) is monotone.
This script measures it.

For each target and each feature with a non-zero direction in config/monotonic_constraints.json:
take n held-out test patients, sweep the feature over its observed 1st-99th percentile range on
an even grid with every other feature held at the patient's own value (ICE curves; missing values
are imputed by the predictor exactly as in deployment), and compute E[severity] from the
calibrated probabilities ("calibrated") and from the balanced-training decision scores that drive
the label ("decision").

A violation is a step along the grid where the score moves against the required direction by
more than --tol. Reported per (target, feature): share of patients with any violation, share of
grid steps that violate, and the largest violation (the largest drop below the running maximum,
in severity units on the 0-2 scale).

Works for either backend (model1_artifacts.load_predictor). Output is aggregate only:
artifacts/models/reports/monotonicity/<label>.json and .csv

    python monotonicity_check.py --model-dir ../artifacts/models --label deployed_tabnet_legacy
    python monotonicity_check.py --model-dir ../artifacts/models_r4/tabnet --label r4_tabnet
    python monotonicity_check.py --model-dir ../artifacts/models_r4/xgboost --label r4_xgboost
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch  # noqa: F401  -- must be imported before sklearn on Windows
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "artifacts" / "models" / "reports" / "monotonicity"
SEV = np.array([0.0, 1.0, 2.0])


def ice_violations(score_fn, X: np.ndarray, feat_idx: int, grid: np.ndarray, direction: int, tol: float) -> dict:
    """score_fn: (m, d) raw rows -> (m,) score. Returns violation statistics for one feature.
    direction +1: the score must not fall as the feature rises; -1: must not rise."""
    n, G = len(X), len(grid)
    rows = np.repeat(X, G, axis=0)
    rows[:, feat_idx] = np.tile(grid, n)
    curves = score_fn(rows).reshape(n, G) * direction  # oriented so it must be non-decreasing
    steps = np.diff(curves, axis=1)
    bad_step = steps < -tol
    drop = np.maximum.accumulate(curves, axis=1) - curves  # how far below its running max
    max_drop = drop.max(axis=1)
    viol = max_drop > tol
    return {"n_patients": int(n), "n_grid": int(G),
            "pct_patients_with_violation": round(100 * float(viol.mean()), 2),
            "pct_steps_violating": round(100 * float(bad_step.mean()), 3),
            "max_violation": round(float(max_drop.max()), 5),
            "mean_violation_among_violators": round(float(max_drop[viol].mean()), 5) if viol.any() else 0.0,
            "p95_violation": round(float(np.quantile(max_drop, 0.95)), 5),
            "mean_range_of_score": round(float((curves.max(1) - curves.min(1)).mean()), 4)}


def main():
    ap = argparse.ArgumentParser(description="ICE-based monotonicity check of final risk predictions")
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--tag", default="v3.1")
    ap.add_argument("--n-patients", type=int, default=2000)
    ap.add_argument("--n-grid", type=int, default=25)
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from model1_artifacts import TARGETS, load_predictor
    from train_model1 import load_constraint_table, load_frames

    predictor = load_predictor(args.model_dir.resolve())
    table = load_constraint_table()
    df = load_frames(args.tag)
    # Sort by a unique key first: DataFrame.sample depends on row order, and the cohort file's row order
    # differs between machines, so without this two machines with the same seed check different patients.
    test = df[df.split == "test"].sort_values(["subject_id", "hadm_id"], kind="mergesort").reset_index(drop=True)
    sample = test.sample(n=min(args.n_patients, len(test)), random_state=args.seed)
    names = predictor.feature_names
    X = sample[names].to_numpy(dtype=float)

    results, rows = {}, []
    for target in TARGETS:
        results[target] = {}
        for feat, direction in table[target].items():
            if direction == 0:
                continue
            j = names.index(feat)
            observed = test[feat].dropna().to_numpy(dtype=float)
            grid = np.linspace(np.quantile(observed, 0.01), np.quantile(observed, 0.99), args.n_grid)
            entry = {"direction": int(direction), "grid_range": [round(float(grid[0]), 3), round(float(grid[-1]), 3)]}
            for kind, calibrated in (("calibrated", True), ("decision", False)):
                fn = lambda R, c=calibrated: predictor.predict_proba_matrix(R, target, calibrated=c) @ SEV
                entry[kind] = ice_violations(fn, X, j, grid, int(direction), args.tol)
                rows.append({"label": args.label, "target": target, "feature": feat, "direction": int(direction),
                             "score": kind, **entry[kind]})
            results[target][feat] = entry
            c = entry["calibrated"]
            print(f"{target:<24} {feat:<16} dir {direction:+d}: {c['pct_patients_with_violation']:6.2f}% patients "
                  f"violate, max {c['max_violation']:.4f} (decision: {entry['decision']['pct_patients_with_violation']:.2f}%)")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta = {"label": args.label, "model_dir": str(args.model_dir), "backend": predictor.backend,
            "constraint_set_of_model": predictor.manifest.get("config", {}).get("constraint_set", "legacy"),
            "directions_checked": "config/monotonic_constraints.json (per_target)",
            "n_patients": int(len(sample)), "n_grid": args.n_grid, "tol": args.tol, "seed": args.seed,
            "population": "held-out test admissions (random sample)", "results": results}
    (OUT_DIR / f"{args.label}.json").write_text(json.dumps(meta, indent=2))
    pd.DataFrame(rows).to_csv(OUT_DIR / f"{args.label}.csv", index=False)
    print(f"wrote {OUT_DIR / args.label}.json/.csv")


if __name__ == "__main__":
    main()
