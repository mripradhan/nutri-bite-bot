"""
Aggregate the deployed model's feature attributions over the held-out test patients (manuscript
attribution table). Per patient the attribution vector is normalised to sum to 1 and averaged per
target, overall and within each predicted risk tier.
  TabNet:  explain() mask.
  XGBoost (revision 4 deployed): TreeSHAP |contribution| (pred_contribs, bias dropped); for the ordinal
           model the two cumulative boosters' |contributions| are summed.

Output: artifacts/models/reports/evaluation/attribution_summary.{csv,json} (aggregates only)

    python attribution_summary.py --tag v3.1
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from model1_artifacts import LABELS, TARGETS, apply_monotonic, load_predictor
from train_model1 import load_frames

ROOT = Path(__file__).resolve().parent.parent


def attributions(predictor, X: np.ndarray, target: str) -> np.ndarray:
    """Unnormalised per-patient attribution matrix (n_patients x n_features)."""
    if predictor.backend == "tabnet":
        masks, _ = predictor.models[target].explain(X)
        return masks
    import xgboost as xgb
    dm, n_feat = xgb.DMatrix(X), len(predictor.feature_names)
    models = predictor.models[target]
    models = models if isinstance(models, tuple) else (models,)
    total = np.zeros((len(X), n_feat))
    for b in models:
        b.set_param({"nthread": os.cpu_count() or 1})
        c = np.abs(np.asarray(b.predict(dm, pred_contribs=True)))
        c = c.reshape(len(X), -1, n_feat + 1).sum(axis=1)   # multiclass: sum over classes
        total += c[:, :-1]
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v3.1")
    ap.add_argument("--model-dir", type=Path, default=ROOT / "artifacts" / "models")
    ap.add_argument("--max-patients", type=int, default=5000,
                    help="seeded random sample per target (TreeSHAP on all test admissions is slow); 0 = all")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    predictor = load_predictor(args.model_dir)
    feats = predictor.feature_names
    test = load_frames(args.tag).query("split == 'test'")
    out_dir = args.model_dir / "reports" / "evaluation"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, summary = [], {}
    for target in TARGETS:
        part = test[test[target].notna()]
        if args.max_patients and len(part) > args.max_patients:
            part = part.sample(n=args.max_patients, random_state=args.seed)
        X_raw = part[feats].to_numpy(dtype=float)
        X = np.where(np.isnan(X_raw), predictor.medians, X_raw)
        X = apply_monotonic((X - predictor.mean) / predictor.scale, feats, predictor.monotonic[target]).astype(np.float32)
        masks = attributions(predictor, X, target)
        totals = masks.sum(axis=1, keepdims=True)
        masks = np.divide(masks, totals, out=np.zeros_like(masks), where=totals > 0)
        tier = predictor.predict_proba_matrix(X_raw, target).argmax(axis=1)

        groups = {"all": np.ones(len(X), bool), **{f"predicted_{LABELS[k]}": tier == k for k in range(3)}}
        summary[target] = {}
        for gname, gmask in groups.items():
            if gmask.sum() < 10:
                continue
            mean = masks[gmask].mean(axis=0)
            order = np.argsort(mean)[::-1]
            summary[target][gname] = {"n": int(gmask.sum()),
                                      "top5": {feats[i]: round(float(mean[i]), 4) for i in order[:5]}}
            for i in range(len(feats)):
                rows.append({"target": target, "group": gname, "n": int(gmask.sum()),
                             "feature": feats[i], "mean_attribution": round(float(mean[i]), 4)})
        top = summary[target]["all"]["top5"]
        print(f"{target:<24} " + ", ".join(f"{f} {w:.3f}" for f, w in top.items()))

    pd.DataFrame(rows).to_csv(out_dir / "attribution_summary.csv", index=False)
    (out_dir / "attribution_summary.json").write_text(json.dumps({"risk_model": predictor.backend,
                                                                      "max_patients_per_target": args.max_patients,
                                                                      "seed": args.seed, **summary}, indent=2))
    print(f"  ✓ Wrote {out_dir.relative_to(ROOT)}/attribution_summary.csv/.json")


if __name__ == "__main__":
    main()
