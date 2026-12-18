"""
Conventional gradient-boosting baseline under the SAME protocol as TabNet (Reviewer 2, item 5).

Same cohort, same fixed patient-level split, same four observed-outcome targets, same
imputer + scaler, same class-balanced training + prior-correction calibration, same
metrics and patient-cluster bootstrap / repeated grouped CV code paths as the TabNet and
rules arms. Two input variants are run so the comparison is not hostage to preprocessing:

  xgb_matched  XGBoost on the identical inputs TabNet sees (median-imputed, scaled,
               per-target isotonic monotonic transform)
  xgb_raw      XGBoost on median-imputed features only (trees do not need the transform)

Modes
  --mode test   fit on training patients (CV folds != 0, early stopping on fold 0, exactly as the
                deployed TabNet), score the held-out test patients once, bootstrap 95% CIs,
                paired differences vs TabNet (deployed artifacts) and vs the guideline rules.
  --mode cv     5x5 repeated patient-grouped CV on TRAINING patients using repeated_cv.repeated_folds
                (same seeds/folds as the TabNet run), paired differences vs the TabNet rows already in
                reports/evaluation/repeated_cv_results.csv.

Hyperparameters are fixed defaults unless --tune is given, which picks from a small grid on CV fold 0
only (the same budget the TabNet tuning had) and writes gbm_params.json for later runs.

    python baselines_gbm.py --mode test --tune
    python baselines_gbm.py --mode cv --params gbm_params.json
    python baselines_gbm.py --mode test --targets carb_sensitivity --n-boot 50    # smoke test
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
import warnings
from pathlib import Path

import torch  # noqa: F401  -- must be imported before sklearn (see repeated_cv.py)
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

import cohort_data
from evaluate_model1 import ece, metrics
from mimic_extract import FEATURES
from model1_artifacts import LABELS, TARGETS, Model1Predictor, prior_correct
from repeated_cv import BASE_SEED, METRIC_KEYS, _ci, repeated_folds
from train_model1 import (LabelGenerator, MonotonicFeatureTransformer, build_monotonic_constraints,
                          load_frames)

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "artifacts" / "models" / "reports" / "evaluation"
VARIANTS = ("xgb_matched", "xgb_raw")

DEFAULT_PARAMS = {"learning_rate": 0.05, "max_depth": 5, "min_child_weight": 10, "subsample": 0.8,
                  "colsample_bytree": 0.8, "reg_lambda": 1.0, "n_estimators": 600}
TUNE_GRID = [{"max_depth": d, "learning_rate": lr, "min_child_weight": mcw}
             for d, lr, mcw in itertools.product((3, 5, 7), (0.05,), (10, 50))]
EARLY_STOP = 30
GBM_OPTS: dict = {}  # revision-4 GBMStratifier options set from the CLI; empty = revision-3 behaviour


class GBMStratifier:
    """One XGBoost classifier per target; mirrors ClinicalRiskStratifier's preprocessing and calibration."""

    def __init__(self, variant: str, params: dict, seed: int = 42, targets=TARGETS, n_jobs: int = -1,
                 constraint_set: str = "legacy", native_monotone: bool = False, class_balance: bool = True,
                 device: str = "cpu", ordinal: bool = False):
        """Defaults reproduce the revision-3 baseline exactly. Revision 4 options:
        constraint_set   'legacy' (one shared direction vector) or 'per_target' (config/monotonic_constraints.json);
                         used by the xgb_matched isotonic transform and by native_monotone
        native_monotone  pass XGBoost's own monotone_constraints (per class score; see monotonicity_check.py
                         for what this does and does not guarantee for the expected severity)
        class_balance    inverse-frequency sample weights (False: unweighted, prior correction is then identity)
        device           'cpu' or 'cuda'
        ordinal          two binary models per target, P(y>=1) and P(y>=2) (cumulative-logit style), instead of one
                         3-class softmax model. With native_monotone each binary probability is monotone, so the
                         expected severity P(y>=1) + min(P(y>=2), P(y>=1)) is monotone by construction; calibration
                         is a per-model logit prior shift (also monotone). A 3-class softmax with monotone_constraints
                         is NOT monotone in its class probabilities (all class scores are pushed the same way)."""
        assert variant in VARIANTS
        assert constraint_set in ("legacy", "per_target"), constraint_set
        self.variant, self.params, self.seed, self.targets, self.n_jobs = variant, params, seed, tuple(targets), n_jobs
        self.constraint_set, self.native_monotone, self.class_balance, self.device = (
            constraint_set, native_monotone, class_balance, device)
        self.ordinal = ordinal
        self.models, self.mono, self.class_prior, self.best_iter = {}, {}, {}, {}
        self.ordinal_shift = {}  # target -> (logit shift for P(y>=1), for P(y>=2)); ordinal only

    def constraints(self, target):
        return build_monotonic_constraints(list(FEATURES), target if self.constraint_set == "per_target" else None)

    def xgb_monotone(self, target):
        """Direction of each model INPUT column. xgb_raw inputs are scaled raw features (direction as in the table);
        xgb_matched inputs of constrained features are isotonic fits of the outcome, which rise with risk
        whatever the raw direction, so every constrained column becomes +1."""
        c = self.constraints(target)
        return tuple(abs(v) for v in c) if self.variant == "xgb_matched" else tuple(c)

    def _base(self, df):
        return self.scaler.transform(self.imputer.transform(df[list(FEATURES)]))

    def _x(self, df, target):
        base = self._base(df)
        return self.mono[target].transform(base).astype(np.float32) if self.variant == "xgb_matched" else base.astype(np.float32)

    def fit(self, train_df, val_df):
        assert not set(train_df.subject_id) & set(val_df.subject_id), "patient overlap between train and validation"
        self.imputer = SimpleImputer(strategy="median").fit(train_df[list(FEATURES)])
        self.scaler = StandardScaler().fit(self.imputer.transform(train_df[list(FEATURES)]))
        for target in self.targets:
            tr, va = train_df[train_df[target].notna()], val_df[val_df[target].notna()]
            y = tr[target].astype(int).to_numpy()
            y_val = va[target].astype(int).to_numpy()
            self.mono[target] = MonotonicFeatureTransformer(list(FEATURES), self.constraints(target)).fit(self._base(tr), y)

            # inverse-frequency weights -> balanced training, same idea as TabNet's sampler; the
            # calibration factor is derived exactly as in ClinicalRiskStratifier.fit
            counts = np.bincount(y, minlength=3).astype(float)
            if self.class_balance:
                w = (1.0 / counts)[y] * len(y) / 3
                w_val = (1.0 / np.bincount(y_val, minlength=3).clip(1))[y_val]
            else:
                w, w_val = np.ones(len(y)), np.ones(len(y_val))
            true_prior = counts / counts.sum()
            effective = np.bincount(y, weights=w, minlength=3)
            effective = effective / effective.sum()
            factor = np.divide(true_prior, effective, out=np.zeros(3), where=effective > 0)
            self.class_prior[target] = factor / factor.sum()

            extra = {"monotone_constraints": self.xgb_monotone(target)} if self.native_monotone else {}
            if self.device != "cpu":
                extra["device"] = self.device
            if self.ordinal:
                self._fit_ordinal(target, tr, va, y, y_val, w, w_val, extra)
                continue
            model = XGBClassifier(objective="multi:softprob", num_class=3, tree_method="hist",
                                  eval_metric="mlogloss", early_stopping_rounds=EARLY_STOP,
                                  random_state=self.seed, n_jobs=self.n_jobs, **extra, **self.params)
            model.fit(self._x(tr, target), y, sample_weight=w,
                      eval_set=[(self._x(va, target), y_val)], sample_weight_eval_set=[w_val], verbose=False)
            self.models[target] = model
            self.best_iter[target] = int(model.best_iteration)
        return self

    def _fit_ordinal(self, target, tr, va, y, y_val, w, w_val, extra):
        models, shifts, iters = [], [], []
        for k in (1, 2):
            z, z_val = (y >= k).astype(int), (y_val >= k).astype(int)
            m = XGBClassifier(objective="binary:logistic", tree_method="hist", eval_metric="logloss",
                              early_stopping_rounds=EARLY_STOP, random_state=self.seed, n_jobs=self.n_jobs,
                              **extra, **self.params)
            m.fit(self._x(tr, target), z, sample_weight=w,
                  eval_set=[(self._x(va, target), z_val)], sample_weight_eval_set=[w_val], verbose=False)
            # prior shift: the model learned P(z) under the weighted class mix; move its logit to the true base rate
            true = float(np.clip(z.mean(), 1e-6, 1 - 1e-6))
            eff = float(np.clip(np.sum(w * z) / np.sum(w), 1e-6, 1 - 1e-6))
            shifts.append(float(np.log(true / (1 - true)) - np.log(eff / (1 - eff))))
            models.append(m)
            iters.append(int(m.best_iteration))
        self.models[target] = tuple(models)
        self.ordinal_shift[target] = tuple(shifts)
        self.best_iter[target] = iters

    def _cumulative(self, X, target, calibrated):
        """P(y>=1), P(y>=2) for model-input rows X (ordinal only)."""
        out = []
        for m, shift in zip(self.models[target], self.ordinal_shift[target]):
            z = m.predict(X, output_margin=True) + (shift if calibrated else 0.0)
            out.append(1.0 / (1.0 + np.exp(-z)))
        return out

    def decision(self, df, target):
        if self.ordinal:
            return cumulative_to_classes(*self._cumulative(self._x(df, target), target, calibrated=False))
        return self.models[target].predict_proba(self._x(df, target))

    def calibrated(self, df, target):
        """Calibrated outcome probabilities (what the portion engine uses)."""
        if self.ordinal:
            return cumulative_to_classes(*self._cumulative(self._x(df, target), target, calibrated=True))
        return prior_correct(self.decision(df, target), self.class_prior[target])

    def contribs(self, df, target):
        """TreeSHAP contributions, shape (n, 3, n_features + 1). Ordinal: class 0 <- |P(y>=1) model|,
        class 2 <- |P(y>=2) model|, class 1 <- both (sum of absolute contributions)."""
        import xgboost as xgb

        X = xgb.DMatrix(self._x(df, target))
        if not self.ordinal:
            return self.models[target].get_booster().predict(X, pred_contribs=True)
        c1, c2 = (np.abs(m.get_booster().predict(X, pred_contribs=True)) for m in self.models[target])
        return np.stack([c1, c1 + c2, c2], axis=1)

    def n_trees(self, target):
        if self.ordinal:
            return int(sum(i + 1 for i in self.best_iter[target]))
        return int(self.best_iter[target] + 1) * 3

    def boosters(self, target):
        return list(self.models[target]) if self.ordinal else [self.models[target]]

    def save(self, model_dir: Path, manifest: dict, check_df: pd.DataFrame) -> None:
        """Write the portable artifact set (model1_artifacts layout, backend 'xgboost'), reload it
        with XGBoostPredictor and check it reproduces in-memory predictions. xgb_raw only: the
        deployed predictor applies the isotonic maps of preprocessing.json, which xgb_raw does not use."""
        from model1_artifacts import ARTIFACT_SCHEMA_VERSION, XGBoostPredictor, save_xgboost, save_xgboost_ordinal

        if self.variant != "xgb_raw":
            raise ValueError("only the xgb_raw variant is deployable")
        model_dir = Path(model_dir)
        model_dir.mkdir(parents=True, exist_ok=True)
        prep = {"feature_names": list(FEATURES),
                "imputer_median": self.imputer.statistics_.tolist(),
                "scaler_mean": self.scaler.mean_.tolist(),
                "scaler_scale": self.scaler.scale_.tolist(),
                "monotonic": {t: {} for t in self.targets},  # no input transform for xgb_raw
                "class_prior": {t: p.tolist() for t, p in self.class_prior.items()}}
        if self.ordinal:
            prep["ordinal_shift"] = {t: list(v) for t, v in self.ordinal_shift.items()}
        (model_dir / "preprocessing.json").write_text(json.dumps(prep))
        for target, model in self.models.items():
            (save_xgboost_ordinal if self.ordinal else save_xgboost)(model, model_dir, target)
        manifest = {**manifest, "schema_version": ARTIFACT_SCHEMA_VERSION, "backend": "xgboost",
                    "xgboost_formulation": "ordinal" if self.ordinal else "multiclass"}
        (model_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))

        predictor = XGBoostPredictor(model_dir)
        sample = check_df.sample(n=min(500, len(check_df)), random_state=0)
        X = sample[predictor.feature_names].to_numpy(dtype=float)
        for target in self.targets:
            want = np.hstack([self.decision(sample, target), self.calibrated(sample, target)])
            got = np.hstack([predictor.predict_proba_matrix(X, target),
                             predictor.predict_proba_matrix(X, target, calibrated=True)])
            if not np.allclose(want, got, atol=1e-4):
                raise RuntimeError(f"Saved XGBoost artifacts do not reproduce in-memory predictions for {target}")
        print(f"  ✓ XGBoost artifacts written to {model_dir} and verified against in-memory predictions")

    def evaluate(self, df):
        y_true, y_pred, y_proba = {}, {}, {}
        for target in self.targets:
            part = df[df[target].notna()]
            decision = self.decision(part, target)
            y_true[target] = part[target].astype(int).to_numpy()
            y_pred[target] = decision.argmax(axis=1)
            y_proba[target] = self.calibrated(part, target)
        return y_true, y_pred, y_proba


def cumulative_to_classes(p_ge1, p_ge2):
    """(P(y>=1), P(y>=2)) -> 3-class probabilities; P(y>=2) is capped at P(y>=1) so no class is negative.
    Each output column is a monotone function of the two inputs' monotone directions, and the expected
    severity sum_k k p_k = P(y>=1) + min(P(y>=2), P(y>=1))."""
    p1 = np.asarray(p_ge1, dtype=float)
    p2 = np.minimum(np.asarray(p_ge2, dtype=float), p1)
    return np.column_stack([1.0 - p1, p1 - p2, p2])


# --------------------------------------------------------------------------------------
# tuning (CV fold 0 only; test set never opened)
# --------------------------------------------------------------------------------------
def tune(train_df, val_df, variant, targets):
    rows = []
    for g in TUNE_GRID:
        params = {**DEFAULT_PARAMS, **g}
        strat = GBMStratifier(variant, params, targets=targets, **GBM_OPTS).fit(train_df, val_df)
        y_true, y_pred, y_proba = strat.evaluate(val_df)
        f1 = float(np.mean([metrics(y_true[t], y_pred[t], y_proba[t])["f1_macro"] for t in targets]))
        rows.append({**g, "mean_f1_macro": f1})
        print(f"  tune {variant} {g} -> mean macro-F1 {f1:.4f}")
    best = max(rows, key=lambda r: r["mean_f1_macro"])
    return {**DEFAULT_PARAMS, **{k: best[k] for k in TUNE_GRID[0]}}, rows


# --------------------------------------------------------------------------------------
# test-set evaluation with patient-cluster bootstrap
# --------------------------------------------------------------------------------------
def arm_metrics(y, pred, proba, w=None):
    return metrics(y, pred, proba, w)


def cluster_bootstrap(y, arms, groups, n_boot, seed):
    """arms: name -> (pred, proba|None). CIs per arm plus paired differences gbm_* minus tabnet / rules."""
    rng = np.random.default_rng(seed)
    codes, uniq = pd.factorize(groups)
    draws = {name: [] for name in arms}
    for _ in range(n_boot):
        counts = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))
        w = counts[codes].astype(float)
        keep = w > 0
        for name, (pred, proba) in arms.items():
            draws[name].append(arm_metrics(y[keep], pred[keep], None if proba is None else proba[keep], w[keep]))
    frames = {n: pd.DataFrame(d) for n, d in draws.items()}
    out = {n: {k: [round(float(f[k].quantile(0.025)), 4), round(float(f[k].quantile(0.975)), 4)] for k in f.columns}
           for n, f in frames.items()}
    for g in [n for n in arms if n.startswith("xgb")]:
        for ref in ("tabnet", "rules"):
            shared = [k for k in frames[g].columns if k in frames[ref].columns]
            diff = frames[g][shared] - frames[ref][shared]
            out[f"{g}_minus_{ref}"] = {k: [round(float(diff[k].quantile(0.025)), 4),
                                           round(float(diff[k].quantile(0.975)), 4)] for k in shared}
    return out


def run_test(args, params_by_variant):
    df = load_frames(args.tag)
    train_df = df[(df.split == "train") & (df.cv_fold != 0)]
    val_df = df[(df.split == "train") & (df.cv_fold == 0)]
    test = df[df.split == "test"].reset_index(drop=True)
    predictor = Model1Predictor(args.model_dir)
    rules = LabelGenerator.predict(test)
    X_test = test[predictor.feature_names].to_numpy(dtype=float)

    fitted = {}
    for v in VARIANTS:
        t0 = time.time()
        fitted[v] = GBMStratifier(v, params_by_variant[v], targets=args.targets, **GBM_OPTS).fit(train_df, val_df)
        print(f"fit {v} ({time.time() - t0:.0f}s), best iterations {fitted[v].best_iter}")

    summary = {"params": params_by_variant, "n_boot": args.n_boot, "targets": {}}
    rows = []
    for target in args.targets:
        mask = test[target].notna().to_numpy()
        y = test.loc[mask, target].astype(int).to_numpy()
        groups = test.loc[mask, "subject_id"].to_numpy()
        dec = predictor.predict_proba_matrix(X_test[mask], target)
        arms = {"tabnet": (dec.argmax(1), prior_correct(dec, predictor.class_prior[target])),
                "rules": (rules.loc[mask, target].to_numpy(), None)}
        for v in VARIANTS:
            part = test[mask]
            d = fitted[v].decision(part, target)
            arms[v] = (d.argmax(1), fitted[v].calibrated(part, target))
        ci = cluster_bootstrap(y, arms, groups, args.n_boot, args.seed)
        res = {"n": int(len(y)), "point": {}, "ci95": ci, "ece_calibrated": {}}
        for name, (pred, proba) in arms.items():
            res["point"][name] = {k: round(float(x), 4) for k, x in arm_metrics(y, pred, proba).items()}
            if proba is not None:
                res["ece_calibrated"][name] = round(ece(y, proba), 4)
            for k, x in res["point"][name].items():
                rows.append({"target": target, "model": name, "metric": k, "value": x,
                             "ci_low": ci[name][k][0], "ci_high": ci[name][k][1]})
        summary["targets"][target] = res
        p = res["point"]
        print(f"{target:<24} macro-F1 tabnet {p['tabnet']['f1_macro']:.3f} | xgb_matched {p['xgb_matched']['f1_macro']:.3f} "
              f"| xgb_raw {p['xgb_raw']['f1_macro']:.3f} | rules {p['rules']['f1_macro']:.3f}   "
              f"AUROC tabnet {p['tabnet']['auroc_ovr_macro']:.3f} xgb_raw {p['xgb_raw']['auroc_ovr_macro']:.3f}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "gbm_test_summary.json").write_text(json.dumps(summary, indent=2))
    pd.DataFrame(rows).to_csv(OUT_DIR / "gbm_test_metrics_ci.csv", index=False)
    print(f"wrote gbm_test_summary.json, gbm_test_metrics_ci.csv to {OUT_DIR}")


# --------------------------------------------------------------------------------------
# repeated grouped CV
# --------------------------------------------------------------------------------------
def run_cv(args, params_by_variant):
    df = load_frames(args.tag)
    train_df = df[df.split == "train"].reset_index(drop=True)
    rows, t0 = [], time.time()
    for r, fold, tr, va in repeated_folds(train_df, args.n_repeats, args.n_folds):
        for v in VARIANTS:
            strat = GBMStratifier(v, params_by_variant[v], targets=args.targets, **GBM_OPTS).fit(tr, va)
            y_true, y_pred, y_proba = strat.evaluate(va)
            for t in args.targets:
                rows.append({"repeat": r, "fold": fold, "target": t, "arm": v, "n": int(len(y_true[t])),
                             **metrics(y_true[t], y_pred[t], y_proba[t])})
        print(f"  repeat {r} fold {fold} done (elapsed {(time.time() - t0) / 60:.1f} min)")
    gbm = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gbm.to_csv(OUT_DIR / "gbm_repeated_cv_results.csv", index=False)

    ref_path = OUT_DIR / "repeated_cv_results.csv"
    ref = pd.read_csv(ref_path) if ref_path.exists() else pd.DataFrame()
    allrows = pd.concat([gbm, ref[ref["target"].isin(args.targets)]], ignore_index=True) if len(ref) else gbm
    wide = allrows.pivot_table(index=["target", "repeat", "fold"], columns="arm", values=METRIC_KEYS)
    summary = {}
    for target in args.targets:
        sub = wide.loc[target]
        summary[target] = {}
        for m in METRIC_KEYS:
            entry = {}
            for arm in (*VARIANTS, "tabnet", "rules"):
                if (m, arm) in sub.columns and sub[(m, arm)].notna().any():
                    entry[arm] = _ci(sub[(m, arm)].dropna().to_numpy())
            for v in VARIANTS:
                for refarm in ("tabnet", "rules"):
                    if (m, v) in sub.columns and (m, refarm) in sub.columns:
                        d = (sub[(m, v)] - sub[(m, refarm)]).dropna().to_numpy()
                        if len(d):
                            entry[f"{v}_minus_{refarm}"] = _ci(d)
            summary[target][m] = entry
    (OUT_DIR / "gbm_repeated_cv_summary.json").write_text(json.dumps(
        {"n_repeats": args.n_repeats, "n_folds": args.n_folds, "params": params_by_variant, "per_target": summary}, indent=2))
    for t, m in summary.items():
        f = m["f1_macro"]
        print(f"{t:<24} macro-F1 tabnet {f.get('tabnet', {}).get('mean', float('nan')):.3f} "
              f"xgb_matched {f['xgb_matched']['mean']:.3f} xgb_raw {f['xgb_raw']['mean']:.3f}")
    print(f"wrote gbm_repeated_cv_results.csv, gbm_repeated_cv_summary.json ({(time.time() - t0) / 60:.1f} min)")


def main():
    ap = argparse.ArgumentParser(description="XGBoost baseline under the TabNet evaluation protocol")
    ap.add_argument("--mode", choices=["test", "cv"], required=True)
    ap.add_argument("--tag", default="v3.1")
    ap.add_argument("--targets", nargs="+", default=list(TARGETS))
    ap.add_argument("--model-dir", type=Path, default=ROOT / "artifacts" / "models")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-repeats", type=int, default=5)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--tune", action="store_true", help="select params on CV fold 0 and write gbm_params.json")
    ap.add_argument("--params", type=Path, default=OUT_DIR / "gbm_params.json")
    ap.add_argument("--constraints", choices=["legacy", "per_target"], default="legacy",
                    help="revision 4: monotonic direction table (xgb_matched transform / native constraints)")
    ap.add_argument("--native-monotone", action="store_true", help="revision 4: XGBoost monotone_constraints")
    ap.add_argument("--ordinal", action="store_true", help="revision 4: two binary cumulative models per target")
    ap.add_argument("--device", default="cpu", help="XGBoost device (cpu / cuda)")
    args = ap.parse_args()
    GBM_OPTS.update(constraint_set=args.constraints, native_monotone=args.native_monotone, device=args.device,
                    ordinal=args.ordinal)

    params = {v: DEFAULT_PARAMS for v in VARIANTS}
    if args.tune:
        df = load_frames(args.tag)
        tr = df[(df.split == "train") & (df.cv_fold != 0)]
        va = df[(df.split == "train") & (df.cv_fold == 0)]
        params, grids = {}, {}
        for v in VARIANTS:
            params[v], grids[v] = tune(tr, va, v, args.targets)
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        args.params.write_text(json.dumps({"params": params, "grid": grids}, indent=2))
    elif args.params.exists():
        params = json.loads(args.params.read_text())["params"]
        print(f"using tuned params from {args.params}")
    print("params:", json.dumps(params))

    (run_test if args.mode == "test" else run_cv)(args, params)


if __name__ == "__main__":
    main()
