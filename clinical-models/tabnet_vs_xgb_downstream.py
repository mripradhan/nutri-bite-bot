"""
TabNet vs XGBoost beyond accuracy (Reviewer 2, round 3, comment 4).

Nothing here changes the deployed model. XGBoost is refitted exactly as in baselines_gbm.py
--mode test (variant xgb_raw, tuned params from gbm_params.json, training patients with CV fold
!= 0, early stopping on fold 0) -- the configuration reported in Table 6.

Part 1  Downstream gram ceilings (action 3). Same design as ceiling_sensitivity.py Part B
        (same 3,000 held-out test admissions with all four outcomes observed, seed 42, all 101
        IFCT ingredients, same portion engine): ceilings from TabNet's calibrated severity and
        from XGBoost's calibrated severity (probability-weighted class index, prior-corrected
        in the same way) are each compared with the ceilings from the observed outcome levels
        ("oracle", itself a proxy), and with each other.
Part 2  Inference cost (action 1): single-patient latency for all four targets, one CPU thread,
        and serialized model size.
Part 3  Attribution fidelity and stability (action 2):
        deletion test   for each patient, the k features ranked highest by the method's own
                        per-patient attribution (TabNet: explain() mask; XGBoost: TreeSHAP
                        |contribution| for the predicted class) are set to missing (imputed with
                        the training median, exactly as a missing lab is handled) and the drop in
                        the model's probability for its originally predicted class is measured;
                        compared with deleting k random features (mean of 5 draws). A faithful
                        attribution gives a larger drop than random.
        stability       top-3 feature-set overlap (Jaccard) between the attribution of a patient
                        and of the same patient with small Gaussian noise (5% of each continuous
                        feature's SD) added to the raw inputs.

Outputs: artifacts/models/reports/evaluation/tabnet_vs_xgb_downstream.json (+ per-target CSVs)

    python tabnet_vs_xgb_downstream.py [--n-patients 3000] [--n-attr 1000]
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import tempfile
import time
from pathlib import Path

import torch
import numpy as np
import pandas as pd
import xgboost as xgb

from baselines_gbm import GBMStratifier
from ceiling_sensitivity import WITHIN, risk_dict
from model1_artifacts import TARGETS, apply_monotonic, prior_correct
from train_model1 import LabelGenerator, load_frames

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "artifacts" / "models" / "reports" / "evaluation"
BINARY = {"sex_male", "has_htn", "has_dm", "has_ckd"}
SEV = np.array([0.0, 1.0, 2.0])


def fit_xgb(df, xgb_configs: Path | None = None):
    """Default: the revision-3 Table 6 configuration. With xgb_configs (revision 4, hpo_search.py
    best_configs.json): per-target tuned parameters, per-target constraints, native monotone constraints."""
    train_df = df[(df.split == "train") & (df.cv_fold != 0)]
    val_df = df[(df.split == "train") & (df.cv_fold == 0)]
    if xgb_configs is not None:
        from train_r4_models import fit_xgboost_per_target

        configs = json.loads(Path(xgb_configs).read_text()).get("xgboost", {})
        return fit_xgboost_per_target(train_df, val_df, configs)[0]
    params = json.loads((OUT / "gbm_params.json").read_text())["params"]["xgb_raw"]
    return GBMStratifier("xgb_raw", params).fit(train_df, val_df)


class SavedXGB:
    """A saved XGBoost artifact set (model1_artifacts.XGBoostPredictor) behind the GBMStratifier
    methods this script uses, so the comparison scores exactly the model that is deployed
    instead of a refit of it."""

    def __init__(self, predictor):
        if predictor.backend != "xgboost":
            raise ValueError(f"{predictor.model_dir} holds a {predictor.backend} model, not xgboost")
        self.p = predictor
        self.models = predictor.models
        self.best_iter = {t: [b.num_boosted_rounds() - 1 for b in self._list(t)] for t in self.models}

    def _list(self, t):
        m = self.models[t]
        return list(m) if isinstance(m, tuple) else [m]

    def _raw(self, df):
        return df[self.p.feature_names].to_numpy(dtype=float)

    def decision(self, df, target):
        return self.p.predict_proba_matrix(self._raw(df), target)

    def calibrated(self, df, target):
        return self.p.predict_proba_matrix(self._raw(df), target, calibrated=True)

    def contribs(self, df, target):
        """Same layout as GBMStratifier.contribs: (n, 3, n_features + 1)."""
        p, X = self.p, self._raw(df)
        X = np.where(np.isnan(X), p.medians, X)
        X = apply_monotonic((X - p.mean) / p.scale, p.feature_names, p.monotonic[target]).astype(np.float32)
        dm = xgb.DMatrix(X)
        if not isinstance(self.models[target], tuple):
            return self.models[target].predict(dm, pred_contribs=True)
        c1, c2 = (np.abs(b.predict(dm, pred_contribs=True)) for b in self.models[target])
        return np.stack([c1, c1 + c2, c2], axis=1)

    def n_trees(self, target):
        return int(sum(i + 1 for i in self.best_iter[target]))

    def boosters(self, target):
        return [_BoosterHandle(b) for b in self._list(target)]


class _BoosterHandle:
    """The two XGBClassifier methods latency() calls, for a raw Booster."""

    def __init__(self, booster):
        self.b = booster

    def set_params(self, n_jobs=1):
        self.b.set_param({"nthread": n_jobs})

    def get_booster(self):
        return self.b


# ── Part 1 ────────────────────────────────────────────────────────────────────
def ceilings(engine, gbm, df, n_patients, seed):
    test = df[df.split == "test"].reset_index(drop=True)
    full = test.dropna(subset=list(TARGETS)).reset_index(drop=True)
    sample = full.sample(n=min(n_patients, len(full)), random_state=seed).reset_index(drop=True)
    pred = engine.model1.predictor
    X = sample[pred.feature_names].to_numpy(dtype=float)
    rules = LabelGenerator.predict(sample)
    sev = {k: {} for k in ("tabnet", "xgboost", "rules", "constant", "oracle")}
    for t in TARGETS:
        sev["tabnet"][t] = pred.predict_proba_matrix(X, t, calibrated=True) @ SEV
        sev["xgboost"][t] = gbm.calibrated(sample, t) @ SEV
        sev["rules"][t] = rules[t].to_numpy(dtype=float)
        sev["constant"][t] = np.full(len(sample), 1.0)
        sev["oracle"][t] = sample[t].to_numpy(dtype=float)

    ingredients = engine.ifct.df["ingredient"].tolist()
    out = {k: np.zeros((len(sample), len(ingredients))) for k in sev}
    budgets = {}
    for i, row in sample.iterrows():
        key = (int(row.has_ckd), int(row.has_htn), int(row.has_dm))
        if key not in budgets:
            budgets[key] = engine.budget_calc.get_daily_budget(has_ckd=bool(key[0]), has_htn=bool(key[1]),
                                                               has_dm=bool(key[2]))
        for scen in sev:
            risk = risk_dict({t: sev[scen][t][i] for t in TARGETS}, int(row.has_ckd), float(row.egfr))
            for j, ing in enumerate(ingredients):
                out[scen][i, j] = engine.recommender.recommend_one(ing, risk, budgets[key]).max_grams

    cfg = engine.config
    cap = cfg.default_cap_g
    label_of = lambda g: np.where(g <= cfg.avoid_threshold_g, 0, np.where(g <= cfg.half_portion_g, 1, 2))
    oracle = out["oracle"]

    def stats(g, ref, mask):
        r = (g / np.where(ref > 0, ref, 1))[mask]
        lo, ls = label_of(ref)[mask], label_of(g)[mask]
        return {"n_pairs": int(mask.sum()),
                "median_ratio": round(float(np.median(r)), 3),
                "mean_abs_log2_ratio": round(float(np.mean(np.abs(np.log2(np.clip(r, 1e-3, None))))), 3),
                f"pct_within_{int(WITHIN * 100)}pct": round(100 * float(np.mean(np.abs(r - 1) <= WITHIN)), 1),
                f"pct_more_permissive_gt_{int(WITHIN * 100)}pct": round(100 * float(np.mean(r > 1 + WITHIN)), 1),
                f"pct_more_restrictive_lt_{int(WITHIN * 100)}pct": round(100 * float(np.mean(r < 1 - WITHIN)), 1),
                "pct_same_portion_label": round(100 * float(np.mean(lo == ls)), 1),
                "pct_label_looser": round(100 * float(np.mean(ls > lo)), 1),
                "pct_allowed_where_ref_avoid": round(100 * float(np.mean((ls == 2) & (lo == 0))), 2)}

    bound = (oracle > 0) & (oracle < cap - 1e-6)
    res = {"n_patients": int(len(sample)), "n_ingredients": len(ingredients), "within_tolerance": WITHIN,
           "vs_oracle_nutrient_bound_pairs": {s: stats(out[s], oracle, bound)
                                              for s in ("tabnet", "xgboost", "rules", "constant")}}
    # TabNet vs XGBoost directly, on pairs where either is nutrient-bound
    tb, xg = out["tabnet"], out["xgboost"]
    either = ((tb < cap - 1e-6) | (xg < cap - 1e-6)) & (tb > 0)
    res["xgboost_vs_tabnet_pairs_bound_in_either"] = stats(xg, tb, either)
    # paired per-pair absolute error to the oracle (log2), who is closer
    lt = np.abs(np.log2(np.clip(tb[bound] / oracle[bound], 1e-3, None)))
    lx = np.abs(np.log2(np.clip(xg[bound] / oracle[bound], 1e-3, None)))
    res["paired_closer_to_oracle"] = {"tabnet_closer_pct": round(100 * float(np.mean(lt < lx - 1e-9)), 1),
                                      "xgboost_closer_pct": round(100 * float(np.mean(lx < lt - 1e-9)), 1),
                                      "tie_pct": round(100 * float(np.mean(np.abs(lt - lx) <= 1e-9)), 1)}
    # patient-level bootstrap CI of the difference in pct_within_25
    rng = np.random.default_rng(seed)
    wt = (np.abs(tb / np.where(oracle > 0, oracle, 1) - 1) <= WITHIN) & bound
    wx = (np.abs(xg / np.where(oracle > 0, oracle, 1) - 1) <= WITHIN) & bound
    n_b, w_t, w_x = bound.sum(1), wt.sum(1), wx.sum(1)
    diffs = []
    for _ in range(1000):
        idx = rng.integers(0, len(sample), len(sample))
        diffs.append(100 * (w_x[idx].sum() - w_t[idx].sum()) / n_b[idx].sum())
    res["diff_pct_within_xgb_minus_tabnet"] = {"point": round(100 * float((w_x.sum() - w_t.sum()) / n_b.sum()), 2),
                                               "ci95_patient_bootstrap": [round(float(np.percentile(diffs, 2.5)), 2),
                                                                          round(float(np.percentile(diffs, 97.5)), 2)]}
    res["severity_correlation_tabnet_xgb"] = {t: round(float(np.corrcoef(sev["tabnet"][t], sev["xgboost"][t])[0, 1]), 3)
                                              for t in TARGETS}
    return res


# ── Part 2 ────────────────────────────────────────────────────────────────────
def latency(predictor, gbm, df, reps=200):
    torch.set_num_threads(1)
    for t in gbm.models:
        for m in gbm.boosters(t):
            m.set_params(n_jobs=1)
    row = df[df.split == "test"].iloc[[0]]
    x = row[predictor.feature_names].to_numpy(dtype=float)

    def tab():
        for t in TARGETS:
            predictor.predict_proba_matrix(x, t, calibrated=True)

    def tab_explain():
        tab()
        for t in TARGETS:
            X = np.where(np.isnan(x), predictor.medians, x)
            X = apply_monotonic((X - predictor.mean) / predictor.scale, predictor.feature_names,
                                predictor.monotonic[t]).astype(np.float32)
            predictor.models[t].explain(X)

    def xg():
        for t in TARGETS:
            gbm.calibrated(row, t)

    def xg_shap():
        xg()
        for t in TARGETS:
            gbm.contribs(row, t)

    def timeit(fn):
        for _ in range(20):
            fn()
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter(); fn(); ts.append((time.perf_counter() - t0) * 1000)
        return {"median_ms": round(float(np.median(ts)), 2), "p95_ms": round(float(np.percentile(ts, 95)), 2)}

    with tempfile.TemporaryDirectory() as d:
        size = 0
        for t in gbm.models:
            for i, m in enumerate(gbm.boosters(t)):
                p = os.path.join(d, f"{t}_{i}.json"); m.get_booster().save_model(p); size += os.path.getsize(p)
    tab_dir = Path(predictor.model_dir) / "tabnet"
    tab_size = sum(f.stat().st_size for f in tab_dir.rglob("*") if f.is_file()) if tab_dir.exists() else None
    return {"note": "single patient, all four targets, one CPU thread, 200 repetitions after 20 warm-up",
            "cpu": os.popen("lscpu | grep 'Model name' | sed 's/.*: *//'").read().strip() or None,
            "tabnet_predict": timeit(tab), "tabnet_predict_plus_attention": timeit(tab_explain),
            "xgboost_predict": timeit(xg), "xgboost_predict_plus_treeshap": timeit(xg_shap),
            "serialized_size_bytes": {"tabnet_dir": tab_size, "xgboost_json": size},
            "xgboost_trees_per_target": {t: gbm.n_trees(t) for t in gbm.models}}


# ── Part 3 ────────────────────────────────────────────────────────────────────
def tabnet_attr(predictor, X_raw, t):
    X = np.where(np.isnan(X_raw), predictor.medians, X_raw)
    X = apply_monotonic((X - predictor.mean) / predictor.scale, predictor.feature_names,
                        predictor.monotonic[t]).astype(np.float32)
    m, _ = predictor.models[t].explain(X)
    return np.asarray(m, dtype=float)


def xgb_attr(gbm, frame, t, pred_class):
    c = gbm.contribs(frame, t)  # (n, 3, f+1)
    c = c[np.arange(len(frame)), pred_class, :-1]
    return np.abs(c)


def attribution(predictor, gbm, df, n_attr, seed):
    rng = np.random.default_rng(seed)
    feats = predictor.feature_names
    test = df[df.split == "test"]
    cont = [j for j, f in enumerate(feats) if f not in BINARY]
    sd = np.nanstd(df[df.split == "train"][feats].to_numpy(dtype=float), axis=0)
    out, rows = {}, []
    for t in TARGETS:
        part = test[test[t].notna()].sample(n=min(n_attr, int(test[t].notna().sum())), random_state=seed)
        X = part[feats].to_numpy(dtype=float)
        present = ~np.isnan(X)

        def p_tab(Xr):
            return predictor.predict_proba_matrix(Xr, t)

        def p_xgb(Xr):
            return gbm.decision(pd.DataFrame(Xr, columns=feats, index=part.index), t)

        res_t = {}
        for name, prob_fn, attr_fn in (
                ("tabnet_attention", p_tab, lambda Xr, pc: tabnet_attr(predictor, Xr, t)),
                ("xgboost_treeshap", p_xgb, lambda Xr, pc: xgb_attr(gbm, pd.DataFrame(Xr, columns=feats, index=part.index), t, pc))):
            p0 = prob_fn(X)
            pc = p0.argmax(1)
            base = p0[np.arange(len(X)), pc]
            A = attr_fn(X, pc)
            A_rank = np.where(present, A, -np.inf)  # deleting an already-missing feature changes nothing
            r = {}
            for k in (1, 2, 3):
                top = np.argsort(-A_rank, axis=1)[:, :k]
                Xd = X.copy(); Xd[np.arange(len(X))[:, None], top] = np.nan
                drop_top = base - prob_fn(Xd)[np.arange(len(X)), pc]
                drops_rand = []
                for _ in range(5):
                    Xr = X.copy()
                    for i in range(len(X)):
                        cand = np.flatnonzero(present[i])
                        if len(cand):
                            Xr[i, rng.choice(cand, size=min(k, len(cand)), replace=False)] = np.nan
                    drops_rand.append(base - prob_fn(Xr)[np.arange(len(X)), pc])
                drop_rand = np.mean(drops_rand, axis=0)
                r[f"k{k}"] = {"mean_drop_top": round(float(drop_top.mean()), 4),
                              "mean_drop_random": round(float(drop_rand.mean()), 4),
                              "pct_patients_top_gt_random": round(100 * float(np.mean(drop_top > drop_rand)), 1)}
            # stability under 5%-SD noise on continuous inputs
            Xn = X.copy()
            noise = rng.normal(0, 0.05, size=(len(X), len(cont))) * sd[cont]
            Xn[:, cont] = Xn[:, cont] + np.where(present[:, cont], noise, 0)
            An = np.where(present, attr_fn(Xn, prob_fn(Xn).argmax(1)), -np.inf)
            t3, n3 = np.argsort(-A_rank, axis=1)[:, :3], np.argsort(-An, axis=1)[:, :3]
            jac = [len(set(a) & set(b)) / len(set(a) | set(b)) for a, b in zip(t3, n3)]
            r["stability_top3_jaccard_mean"] = round(float(np.mean(jac)), 3)
            r["stability_top1_same_pct"] = round(100 * float(np.mean(t3[:, 0] == n3[:, 0])), 1)
            res_t[name] = r
            rows.append({"target": t, "method": name, **{f"{k}_{m}": v[m] for k, v in r.items() if isinstance(v, dict) for m in v},
                         "stability_top3_jaccard_mean": r["stability_top3_jaccard_mean"],
                         "stability_top1_same_pct": r["stability_top1_same_pct"]})
        out[t] = {"n_patients": int(len(part)), **res_t}
    pd.DataFrame(rows).to_csv(OUT / "tabnet_vs_xgb_attribution.csv", index=False)
    return out


def rel(path: Path) -> str:
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-patients", type=int, default=3000)
    ap.add_argument("--n-attr", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-ceilings", action="store_true")
    ap.add_argument("--xgb-configs", type=Path,
                    help="revision 4: hpo_search.py best_configs.json (tuned per-target XGBoost, per-target constraints)")
    ap.add_argument("--tabnet-dir", type=Path, default=ROOT / "artifacts" / "models",
                    help="TabNet artifact set to compare (revision 4: artifacts/models_r4/tabnet_tuned)")
    ap.add_argument("--xgb-dir", type=Path,
                    help="revision 4: a saved XGBoost artifact set (the deployed artifacts/models) to score "
                         "as it is, instead of refitting XGBoost")
    args = ap.parse_args()
    from model1_artifacts import load_predictor
    from train_model2 import Model2Config, PortionControlModel
    with contextlib.redirect_stdout(io.StringIO()):
        engine = PortionControlModel(Model2Config(model1_dir=args.tabnet_dir.resolve()))
    predictor = engine.model1.predictor
    if predictor.backend != "tabnet":
        raise SystemExit(f"--tabnet-dir {args.tabnet_dir} holds a {predictor.backend} model")
    df = load_frames("v3.1")
    t0 = time.time()
    if args.xgb_dir is not None:
        gbm = SavedXGB(load_predictor(args.xgb_dir.resolve()))
        variant = f"saved ordinal XGBoost artifact set {rel(args.xgb_dir)} (scored as saved, not refitted)"
    else:
        gbm = fit_xgb(df, args.xgb_configs)
        variant = ("xgb_raw (Table 6 configuration)" if args.xgb_configs is None else
                   f"xgb_raw, tuned per target ({args.xgb_configs.name}), per-target native monotone constraints")
    print(f"xgb ready ({time.time() - t0:.0f}s), best iterations {gbm.best_iter}")
    res = {"tabnet_dir": rel(args.tabnet_dir), "xgboost_variant": variant, "best_iterations": gbm.best_iter}
    res["attribution"] = attribution(predictor, gbm, df, args.n_attr, args.seed)
    print(json.dumps(res["attribution"], indent=1))
    res["latency"] = latency(predictor, gbm, df)
    print(json.dumps(res["latency"], indent=1))
    if not args.skip_ceilings:
        t0 = time.time()
        res["ceilings"] = ceilings(engine, gbm, df, args.n_patients, args.seed)
        print(f"ceilings ({time.time() - t0:.0f}s)")
        print(json.dumps(res["ceilings"], indent=1))
    res["caveat"] = ("The oracle ceilings use observed outcome levels, themselves proxies; closeness to them is "
                     "not clinical validity. Deletion and noise tests measure faithfulness to the model and "
                     "stability, not clinical correctness of the explanations.")
    (OUT / "tabnet_vs_xgb_downstream.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
