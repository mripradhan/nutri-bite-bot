"""
Final evaluation of the HPO winners (Revision 4, Reviewer 2 comment 1). Day-3 step, after
hpo_search.py --export has written artifacts/models/reports/hpo/best_configs.json.

Stage cv     repeated patient-grouped CV on TRAINING patients (repeated_cv.repeated_folds, seeds
             1000+r -- different from the HPO folds, seed 2000), both models' best configurations
             fitted on the SAME folds so the scores are paired. Default 3 repeats x 3 folds = 9
             paired scores per target (the 4-day cut; use --n-repeats 5 --n-folds 5 for the full
             design). Resumable: finished (repeat, fold, target, arm) rows in the CSV are skipped.
             -> artifacts/models/reports/hpo/final_cv_scores.csv (aggregate metrics per fold)
Stage preds  per-admission test predictions of the two tuned artifact sets written by
             train_r4_models.py --configs best_configs.json --name-suffix _tuned --evaluate-test
             -> data/derived/r4_test_predictions.parquet (row-level MIMIC: gitignored, never released)

Then: python model_comparison_stats.py

    python hpo_final_eval.py --stage cv
    python hpo_final_eval.py --stage preds
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
import numpy as np
import pandas as pd

from baselines_gbm import GBMStratifier
from evaluate_model1 import metrics
from model1_artifacts import TARGETS, load_predictor
from repeated_cv import repeated_folds
from train_model1 import ClinicalModelConfig, ClinicalRiskStratifier, load_frames
from train_r4_models import TABNET_FIELDS, default_tabnet_config, default_xgb_params

ROOT = Path(__file__).resolve().parent.parent
HPO_DIR = ROOT / "artifacts" / "models" / "reports" / "hpo"
CV_OUT = HPO_DIR / "final_cv_scores.csv"
PRED_OUT = ROOT / "data" / "derived" / "r4_test_predictions.parquet"
R4 = ROOT / "artifacts" / "models_r4"


def fit_score(arm: str, params: dict, target: str, tr, va, tag: str, xgb_device: str) -> dict:
    t0 = time.time()
    if arm == "tabnet":
        p = {**default_tabnet_config(), "constraint_set": "per_target", **params}
        cfg = ClinicalModelConfig(tag=tag, **{k: v for k, v in p.items() if k in TABNET_FIELDS and k != "tag"})
        cfg.targets = (target,)
        strat = ClinicalRiskStratifier(cfg).fit(tr, va, verbose=False)
        _, y_true, y_pred, y_proba = strat.evaluate(va)
    else:
        p = {**default_xgb_params(), **params}
        cb = bool(p.pop("class_balance", True))
        p.pop("constraint_set", None)
        strat = GBMStratifier("xgb_raw", p, targets=[target], constraint_set="per_target", native_monotone=True,
                              class_balance=cb, device=xgb_device, ordinal=True).fit(tr, va)
        y_true, y_pred, y_proba = strat.evaluate(va)
    m = metrics(y_true[target], y_pred[target], y_proba[target])
    n_train = int(tr[target].notna().sum())
    return {**{k: float(v) for k, v in m.items()}, "n_train": n_train, "n_val": int(len(y_true[target])),
            "fit_seconds": round(time.time() - t0, 1)}


def stage_cv(args):
    best = json.loads(args.configs.read_text())
    missing = [(a, t) for a in ("tabnet", "xgboost") for t in args.targets if t not in best.get(a, {})]
    if missing:
        print(f"WARNING: no HPO winner for {missing}; those fall back to the default configuration")
    df = load_frames(args.tag)
    train_df = df[df.split == "train"].reset_index(drop=True)  # test set never loaded into the CV
    done = pd.read_csv(CV_OUT) if CV_OUT.exists() else pd.DataFrame(columns=["repeat", "fold", "target", "arm"])
    if "f1_macro" in done:  # a row torn by a crash mid-write is dropped (that fit is redone)
        done = done.dropna(subset=["f1_macro"]).reset_index(drop=True)
    have = set(map(tuple, done[["repeat", "fold", "target", "arm"]].astype(str).to_numpy()))
    t0 = time.time()
    for r, fold, tr, va in repeated_folds(train_df, args.n_repeats, args.n_folds):
        for target in args.targets:
            for arm in ("xgboost", "tabnet"):
                if (str(r), str(fold), target, arm) in have:
                    continue
                res = fit_score(arm, best.get(arm, {}).get(target, {}), target, tr, va, args.tag, args.xgb_device)
                row = pd.DataFrame([{"repeat": r, "fold": fold, "target": target, "arm": arm, **res}])
                # checkpoint every fit, atomically: write a temp file and swap it in, so a crash or power
                # loss leaves either the previous file or the new one, never a torn row
                done = pd.concat([done, row], ignore_index=True) if len(done) else row
                tmp = CV_OUT.with_suffix(".csv.tmp")
                done.to_csv(tmp, index=False)
                os.replace(tmp, CV_OUT)
                print(f"  r{r} f{fold} {target:<24} {arm:<8} macro-F1 {res['f1_macro']:.4f} "
                      f"({res['fit_seconds']:.0f}s, elapsed {(time.time() - t0) / 60:.1f} min)", flush=True)
    res = pd.read_csv(CV_OUT)
    print(res.groupby(["target", "arm"])[["f1_macro", "balanced_accuracy", "auroc_ovr_macro"]].mean().round(4))


def stage_preds(args):
    df = load_frames(args.tag)
    test = df[df.split == "test"].reset_index(drop=True)
    def model_dir(a):
        d = R4 / f"{a}{args.suffix}"
        # revision 4 promoted the tuned XGBoost, byte-identical, to artifacts/models (run_all.sh promote)
        if not d.exists() and a == "xgboost" and args.suffix == "_tuned":
            d = ROOT / "artifacts" / "models"
        return d
    preds = {a: load_predictor(model_dir(a)) for a in ("tabnet", "xgboost")}
    for a, p in preds.items():
        if not (p.manifest.get("metrics") or {}).get("test"):
            print(f"note: {a}{args.suffix} manifest has no test metrics (trained without --evaluate-test)")
    out = []
    for target in TARGETS:
        part = test[test[target].notna()]
        frame = {"target": target, "hadm_id": part["hadm_id"].to_numpy(), "subject_id": part["subject_id"].to_numpy(),
                 "y": part[target].astype(int).to_numpy()}
        for a, p in preds.items():
            X = part[p.feature_names].to_numpy(dtype=float)
            dec = p.predict_proba_matrix(X, target)
            cal = p.predict_proba_matrix(X, target, calibrated=True)
            for k in range(3):
                frame[f"{a}_dec_{k}"], frame[f"{a}_cal_{k}"] = dec[:, k], cal[:, k]
        out.append(pd.DataFrame(frame))
        print(f"  {target}: {len(part):,} test admissions")
    PRED_OUT.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(out, ignore_index=True).to_parquet(PRED_OUT, index=False)
    print(f"wrote {PRED_OUT} (row-level MIMIC-derived; gitignored, not for release)")


def main():
    ap = argparse.ArgumentParser(description="Final paired CV + test predictions for the HPO winners")
    ap.add_argument("--stage", choices=["cv", "preds"], required=True)
    ap.add_argument("--tag", default="v3.1")
    ap.add_argument("--configs", type=Path, default=HPO_DIR / "best_configs.json")
    ap.add_argument("--targets", nargs="+", default=list(TARGETS))
    ap.add_argument("--n-repeats", type=int, default=3)
    ap.add_argument("--n-folds", type=int, default=3)
    ap.add_argument("--suffix", default="_tuned", help="artifact dirs artifacts/models_r4/{tabnet,xgboost}<suffix>")
    ap.add_argument("--xgb-device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    HPO_DIR.mkdir(parents=True, exist_ok=True)
    (stage_cv if args.stage == "cv" else stage_preds)(args)


if __name__ == "__main__":
    main()
