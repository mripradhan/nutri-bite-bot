"""
Statistical comparison of the tuned TabNet and XGBoost risk models (Revision 4, Reviewer 2 comment 1).

Tests
  Paired CV scores   Nadeau & Bengio (2003) corrected resampled t-test on the per-fold differences
                     (repeated k-fold; the variance is inflated by n_test/n_train to account for the
                     overlap between training sets, which makes a plain paired t-test anti-conservative).
  Test set, AUROC    DeLong et al. (1988) test for two correlated ROC curves (fast algorithm of Sun &
                     Xu 2014), one-vs-rest per class, on the calibrated probabilities.
  Test set, F1/BA    paired bootstrap of the macro-F1 and balanced-accuracy differences, resampling
                     PATIENTS with replacement (2,000 draws), percentile 95% CI and a two-sided p.
  Multiplicity       Holm step-down correction over every test in the family (4 targets x metrics).
Every test reports an effect size (difference XGBoost - TabNet) with a 95% CI, not just a p-value.

Inputs (written by hpo_final_eval.py)
  artifacts/models/reports/hpo/final_cv_scores.csv          per (repeat, fold, target, arm) metrics
  data/derived/r4_test_predictions.parquet                  per test admission: y, subject_id, both
                                                            models' decision + calibrated probabilities
                                                            (row-level MIMIC: stays in data/derived, gitignored)
Outputs
  artifacts/models/reports/hpo/model_comparison_stats.json / .csv   (aggregate only)

    python model_comparison_stats.py [--n-boot 2000]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
HPO_DIR = ROOT / "artifacts" / "models" / "reports" / "hpo"
PRED_PATH = ROOT / "data" / "derived" / "r4_test_predictions.parquet"
ARMS = ("tabnet", "xgboost")
CV_METRICS = ("f1_macro", "balanced_accuracy", "auroc_ovr_macro")


# ── Nadeau-Bengio ──────────────────────────────────────────────────────────────────────────────
def corrected_resampled_ttest(diffs, n_train: float, n_test: float, alpha: float = 0.05) -> dict:
    """diffs: per-fold score differences (all repeats x folds). n_train / n_test: typical fold sizes."""
    d = np.asarray(diffs, dtype=float)
    d = d[~np.isnan(d)]
    J = len(d)
    if J < 2:
        return {"n": J, "mean_diff": float(d.mean()) if J else float("nan"), "t": float("nan"), "p": float("nan"),
                "ci95": [float("nan"), float("nan")]}
    mean, var = float(d.mean()), float(d.var(ddof=1))
    se = np.sqrt((1.0 / J + n_test / n_train) * var)
    tcrit = stats.t.ppf(1 - alpha / 2, df=J - 1)
    if se == 0:
        t, p = (0.0, 1.0) if mean == 0 else (float("inf") * np.sign(mean), 0.0)
    else:
        t = mean / se
        p = float(2 * stats.t.sf(abs(t), df=J - 1))
    return {"n": J, "mean_diff": mean, "sd_diff": float(np.sqrt(var)), "t": float(t), "df": J - 1, "p": p,
            "ci95": [mean - tcrit * se, mean + tcrit * se], "correction_n_test_over_n_train": n_test / n_train}


# ── DeLong ─────────────────────────────────────────────────────────────────────────────────────
def _midrank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    n = len(x)
    ranks = np.zeros(n)
    i = 0
    while i < n:
        j = i
        while j < n and xs[j] == xs[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n)
    out[order] = ranks
    return out


def _fast_delong(preds_sorted: np.ndarray, m: int):
    """preds_sorted: (k, n) scores with the m positives first. Returns AUCs (k,) and covariance (k, k)."""
    n = preds_sorted.shape[1] - m
    pos, neg = preds_sorted[:, :m], preds_sorted[:, m:]
    k = preds_sorted.shape[0]
    tx = np.array([_midrank(pos[r]) for r in range(k)])
    ty = np.array([_midrank(neg[r]) for r in range(k)])
    tz = np.array([_midrank(preds_sorted[r]) for r in range(k)])
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.atleast_2d(np.cov(v01))
    sy = np.atleast_2d(np.cov(v10))
    return aucs, sx / m + sy / n


def delong_paired(y_true, score_a, score_b, alpha: float = 0.05) -> dict:
    """Two-sided DeLong test of AUC(b) - AUC(a) on the same binary labels."""
    y = np.asarray(y_true).astype(int)
    order = np.argsort(-y, kind="mergesort")  # positives first
    m = int(y.sum())
    if m == 0 or m == len(y):
        return {"auc_a": float("nan"), "auc_b": float("nan"), "diff": float("nan"), "p": float("nan"),
                "ci95": [float("nan"), float("nan")], "n_pos": m, "n": int(len(y))}
    preds = np.vstack([np.asarray(score_a, float), np.asarray(score_b, float)])[:, order]
    aucs, cov = _fast_delong(preds, m)
    diff = float(aucs[1] - aucs[0])
    var = float(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1])
    se = np.sqrt(max(var, 0.0))
    z = diff / se if se > 0 else (0.0 if diff == 0 else np.inf)
    zc = stats.norm.ppf(1 - alpha / 2)
    return {"auc_a": float(aucs[0]), "auc_b": float(aucs[1]), "diff": diff, "se": float(se), "z": float(z),
            "p": float(2 * stats.norm.sf(abs(z))), "ci95": [diff - zc * se, diff + zc * se],
            "n_pos": m, "n": int(len(y))}


# ── paired patient bootstrap ───────────────────────────────────────────────────────────────────
def _macro_f1(y, p, w):
    f1s = []
    for k in (0, 1, 2):
        tp = np.sum(w * ((p == k) & (y == k)))
        fp = np.sum(w * ((p == k) & (y != k)))
        fn = np.sum(w * ((p != k) & (y == k)))
        f1s.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1s))


def _balanced_accuracy(y, p, w):
    recs = []
    for k in (0, 1, 2):
        mass = np.sum(w * (y == k))
        if mass > 0:
            recs.append(np.sum(w * ((p == k) & (y == k))) / mass)
    return float(np.mean(recs))


BOOT_METRICS = {"f1_macro": _macro_f1, "balanced_accuracy": _balanced_accuracy}


def paired_cluster_bootstrap(y, pred_a, pred_b, groups, n_boot: int = 2000, seed: int = 42) -> dict:
    """Difference b - a for each BOOT_METRICS metric; patients are resampled with replacement."""
    y, pred_a, pred_b = (np.asarray(v).astype(int) for v in (y, pred_a, pred_b))
    rng = np.random.default_rng(seed)
    codes, uniq = pd.factorize(np.asarray(groups))
    ones = np.ones(len(y))
    out = {}
    point = {k: (f(y, pred_a, ones), f(y, pred_b, ones)) for k, f in BOOT_METRICS.items()}
    draws = {k: np.empty(n_boot) for k in BOOT_METRICS}
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))[codes].astype(float)
        for k, f in BOOT_METRICS.items():
            draws[k][b] = f(y, pred_b, w) - f(y, pred_a, w)
    for k, d in draws.items():
        p = 2 * min(np.mean(d <= 0), np.mean(d >= 0))
        out[k] = {"a": point[k][0], "b": point[k][1], "diff": point[k][1] - point[k][0],
                  "ci95": [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))],
                  "p": float(min(1.0, max(p, 1.0 / n_boot))), "n_boot": n_boot}
    return out


# ── Holm ───────────────────────────────────────────────────────────────────────────────────────
def holm(pvalues) -> np.ndarray:
    """Holm step-down adjusted p-values (NaNs are left out of the family and returned as NaN)."""
    p = np.asarray(pvalues, dtype=float)
    adj = np.full(len(p), np.nan)
    idx = np.where(~np.isnan(p))[0]
    m = len(idx)
    order = idx[np.argsort(p[idx], kind="mergesort")]
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


# ── driver ─────────────────────────────────────────────────────────────────────────────────────
def compare_cv(cv: pd.DataFrame) -> list[dict]:
    rows = []
    for target, sub in cv.groupby("target"):
        wide = sub.pivot_table(index=["repeat", "fold"], columns="arm",
                               values=list(CV_METRICS) + ["n_train", "n_val"])
        n_train = float(wide[("n_train", "tabnet")].mean())
        n_val = float(wide[("n_val", "tabnet")].mean())
        for m in CV_METRICS:
            diffs = (wide[(m, "xgboost")] - wide[(m, "tabnet")]).to_numpy()
            r = corrected_resampled_ttest(diffs, n_train, n_val)
            rows.append({"family": "cv", "target": target, "metric": m, "test": "Nadeau-Bengio corrected t",
                         "tabnet": float(wide[(m, "tabnet")].mean()), "xgboost": float(wide[(m, "xgboost")].mean()),
                         "diff_xgb_minus_tabnet": r["mean_diff"], "ci95_low": r["ci95"][0], "ci95_high": r["ci95"][1],
                         "p": r["p"], "n": r["n"]})
    return rows


def compare_test(pred: pd.DataFrame, n_boot: int, seed: int) -> list[dict]:
    rows = []
    for target, sub in pred.groupby("target"):
        y = sub["y"].to_numpy(int)
        groups = sub["subject_id"].to_numpy()
        dec = {a: sub[[f"{a}_dec_{k}" for k in range(3)]].to_numpy() for a in ARMS}
        cal = {a: sub[[f"{a}_cal_{k}" for k in range(3)]].to_numpy() for a in ARMS}
        for k, name in enumerate(("low", "moderate", "high")):
            r = delong_paired(y == k, cal["tabnet"][:, k], cal["xgboost"][:, k])
            rows.append({"family": "test", "target": target, "metric": f"auroc_{name}_vs_rest", "test": "DeLong",
                         "tabnet": r["auc_a"], "xgboost": r["auc_b"], "diff_xgb_minus_tabnet": r["diff"],
                         "ci95_low": r["ci95"][0], "ci95_high": r["ci95"][1], "p": r["p"], "n": r["n"]})
        boot = paired_cluster_bootstrap(y, dec["tabnet"].argmax(1), dec["xgboost"].argmax(1), groups, n_boot, seed)
        for m, r in boot.items():
            rows.append({"family": "test", "target": target, "metric": m, "test": "paired patient bootstrap",
                         "tabnet": r["a"], "xgboost": r["b"], "diff_xgb_minus_tabnet": r["diff"],
                         "ci95_low": r["ci95"][0], "ci95_high": r["ci95"][1], "p": r["p"], "n": int(len(y))})
    return rows


def main():
    ap = argparse.ArgumentParser(description="TabNet vs XGBoost: corrected t-test, DeLong, paired bootstrap, Holm")
    ap.add_argument("--cv", type=Path, default=HPO_DIR / "final_cv_scores.csv")
    ap.add_argument("--pred", type=Path, default=PRED_PATH)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=HPO_DIR / "model_comparison_stats")
    args = ap.parse_args()

    rows = []
    if args.cv.exists():
        rows += compare_cv(pd.read_csv(args.cv))
    else:
        print(f"(no CV scores at {args.cv}; skipping the corrected t-tests)")
    if args.pred.exists():
        rows += compare_test(pd.read_parquet(args.pred), args.n_boot, args.seed)
    else:
        print(f"(no test predictions at {args.pred}; skipping DeLong / bootstrap)")
    if not rows:
        raise SystemExit("nothing to compare")
    res = pd.DataFrame(rows)
    # one Holm family per evidence source (CV and test are separate questions)
    res["p_holm"] = np.nan
    for fam, idx in res.groupby("family").groups.items():
        res.loc[idx, "p_holm"] = holm(res.loc[idx, "p"].to_numpy())
    res["significant_holm_0.05"] = res["p_holm"] < 0.05
    args.out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.out.with_suffix(".csv"), index=False)
    args.out.with_suffix(".json").write_text(json.dumps({
        "direction": "differences are XGBoost minus TabNet",
        "holm_families": "cv (Nadeau-Bengio over targets x metrics) and test (DeLong + bootstrap over targets x metrics)",
        "rows": json.loads(res.to_json(orient="records"))}, indent=2))
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(res[["family", "target", "metric", "tabnet", "xgboost", "diff_xgb_minus_tabnet", "ci95_low",
                   "ci95_high", "p", "p_holm"]].round(4).to_string(index=False))
    print(f"\nwrote {args.out.with_suffix('.csv')} and .json")


if __name__ == "__main__":
    main()
