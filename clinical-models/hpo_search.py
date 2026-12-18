"""
Equal-budget hyperparameter search for TabNet and XGBoost (Revision 4, Reviewer 2 comment 1).

Design
  - Optuna TPE sampler (fixed seed) + MedianPruner, the SAME trial budget and the SAME folds for
    both models. Objective: mean macro-F1 over the inner folds; balanced accuracy and AUROC are
    recorded as secondary metrics on every trial.
  - Inner folds: patient-grouped StratifiedGroupKFold over TRAINING patients only (stratified by
    comorbidity stratum), seed HPO_SEED=2000. This seed differs from repeated_cv.BASE_SEED (1000),
    which hpo_final_eval.py uses for the final repeated CV, so the folds used to SELECT a
    configuration are not the folds used to EVALUATE it. The held-out test set is never loaded.
  - Each fold's validation patients are used for early stopping and for scoring that fold, exactly
    as in repeated_cv.py (identical for both models, so the comparison stays fair).
  - Per-target constraints (C2a, config/monotonic_constraints.json) are fixed for both models.
    XGBoost is the ordinal formulation (P(y>=1), P(y>=2), each with native monotone_constraints), which
    makes the expected severity monotone by construction; TabNet searches the isotonic transform on/off,
    as specified in revision4_plan.md.
  - Resumable: each (model, target) study lives in its own SQLite file under
    artifacts/models/reports/hpo/, so an interrupted run continues where it stopped and separate
    processes never contend for one database. Run one target per process.

Usage
    python hpo_search.py --model xgboost --target carb_sensitivity --n-trials 25
    python hpo_search.py --model tabnet  --target carb_sensitivity --n-trials 25
    python hpo_search.py --model tabnet  --target carb_sensitivity --time-one-fit   # benchmark, no study
    python hpo_search.py --export                     # trials CSV + best_configs.json for every study found
    python hpo_search.py --model tabnet --target carb_sensitivity --n-trials 2 --max-rows 20000 \
        --study-suffix _smoke                         # quick smoke test on a subsample
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from datetime import datetime
from pathlib import Path

import torch  # noqa: F401  -- must be imported before sklearn on Windows (see repeated_cv.py)
import numpy as np
import optuna
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

import cohort_data
from evaluate_model1 import metrics
from model1_artifacts import TARGETS

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
HPO_DIR = ROOT / "artifacts" / "models" / "reports" / "hpo"
HPO_SEED = 2000
SAMPLER_SEED = 42
CONSTRAINT_SET = "per_target"


# ── folds ──────────────────────────────────────────────────────────────────────────────────────
def hpo_folds(train_df: pd.DataFrame, n_folds: int, seed: int = HPO_SEED):
    skf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for fold, (tr_idx, va_idx) in enumerate(skf.split(train_df, cohort_data.stratum(train_df), train_df["subject_id"])):
        tr, va = train_df.iloc[tr_idx], train_df.iloc[va_idx]
        assert not set(tr["subject_id"]) & set(va["subject_id"]), "patient overlap between HPO folds"
        yield fold, tr, va


def load_training_patients(tag: str, max_rows: int | None, seed: int = 0) -> pd.DataFrame:
    from train_model1 import load_frames

    df = load_frames(tag)
    train = df[df.split == "train"].reset_index(drop=True)  # held-out test rows are dropped here
    if max_rows and len(train) > max_rows:  # smoke tests only: sample whole patients
        pats = train["subject_id"].drop_duplicates().sample(frac=1.0, random_state=seed)
        keep, n = [], 0
        counts = train.groupby("subject_id").size()
        for p in pats:
            keep.append(p)
            n += counts[p]
            if n >= max_rows:
                break
        train = train[train["subject_id"].isin(keep)].reset_index(drop=True)
    return train


# ── search spaces ──────────────────────────────────────────────────────────────────────────────
def suggest_tabnet(trial: optuna.Trial) -> dict:
    n_da = trial.suggest_categorical("n_da", [8, 16, 24, 32, 48, 64])
    return {
        "n_d": n_da, "n_a": n_da,
        "n_steps": trial.suggest_int("n_steps", 3, 10),
        "gamma": trial.suggest_float("gamma", 1.0, 2.0),
        "lambda_sparse": trial.suggest_float("lambda_sparse", 1e-6, 1e-2, log=True),
        "lr": trial.suggest_float("lr", 1e-3, 3e-2, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [1024, 2048, 4096]),
        "virtual_batch_size": trial.suggest_categorical("virtual_batch_size", [128, 256, 512]),
        "mask_type": trial.suggest_categorical("mask_type", ["sparsemax", "entmax"]),
        "class_balance": trial.suggest_categorical("class_balance", [True, False]),
        "monotonic": trial.suggest_categorical("monotonic", [True, False]),
    }


def suggest_xgboost(trial: optuna.Trial) -> dict:
    return {
        "max_depth": trial.suggest_int("max_depth", 2, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 100.0, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
        "n_estimators": 2000,  # upper bound; early stopping (30 rounds on the fold's validation set) decides
        "class_balance": trial.suggest_categorical("class_balance", [True, False]),
    }


SUGGEST = {"tabnet": suggest_tabnet, "xgboost": suggest_xgboost}


# ── one fit on one fold ────────────────────────────────────────────────────────────────────────
def fit_and_score(model: str, params: dict, target: str, tr: pd.DataFrame, va: pd.DataFrame, args) -> dict:
    t0 = time.time()
    if model == "tabnet":
        from train_model1 import ClinicalModelConfig, ClinicalRiskStratifier

        cfg = ClinicalModelConfig(tag=args.tag, constraint_set=CONSTRAINT_SET, max_epochs=args.max_epochs,
                                  patience=args.patience, device=args.device, **params)
        cfg.targets = (target,)
        strat = ClinicalRiskStratifier(cfg).fit(tr, va, verbose=False)
        _, y_true, y_pred, y_proba = strat.evaluate(va)
        extra = {"best_epoch": strat.training_info[target]["best_epoch"]}
    else:
        from baselines_gbm import GBMStratifier

        p = dict(params)
        class_balance = bool(p.pop("class_balance"))
        strat = GBMStratifier("xgb_raw", p, targets=[target], constraint_set=CONSTRAINT_SET, native_monotone=True,
                              class_balance=class_balance, device=args.xgb_device, ordinal=True).fit(tr, va)
        y_true, y_pred, y_proba = strat.evaluate(va)
        extra = {"best_iteration": strat.best_iter[target]}
    m = metrics(y_true[target], y_pred[target], y_proba[target])
    return {**{k: float(v) for k, v in m.items()}, **extra, "fit_seconds": round(time.time() - t0, 1)}


def to_train_params(model: str, best: dict) -> dict:
    """Optuna's flat params -> keys train_r4_models.py --configs expects."""
    p = dict(best)
    if model == "tabnet":
        n_da = p.pop("n_da")
        p.update(n_d=n_da, n_a=n_da, constraint_set=CONSTRAINT_SET)
    else:
        p["n_estimators"] = 2000
    return p


# ── study ──────────────────────────────────────────────────────────────────────────────────────
def study_for(model: str, target: str, suffix: str = "", create: bool = True) -> optuna.Study:
    """'*_smoke' etc. suffixes keep test studies apart from the real ones."""
    HPO_DIR.mkdir(parents=True, exist_ok=True)
    name = f"{model}_{target}{suffix}"
    storage = f"sqlite:///{(HPO_DIR / f'{name}.db').as_posix()}"
    pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=0)
    if not create:
        return optuna.load_study(study_name=name, storage=storage, pruner=pruner)
    study = optuna.create_study(study_name=name, storage=storage, direction="maximize", pruner=pruner,
                                load_if_exists=True)
    # The sampler's RNG restarts with every process. Seeding it with the number of trials already in the
    # study keeps the search deterministic but stops a resumed run from replaying the same start-up
    # points (otherwise every restart would re-propose trial 0's parameters).
    study.sampler = optuna.samplers.TPESampler(seed=SAMPLER_SEED + 1000 * TARGETS.index(target) + len(study.trials))
    return study


def run_search(args):
    train = load_training_patients(args.tag, args.max_rows)
    folds = list(hpo_folds(train, args.n_folds))
    study = study_for(args.model, args.target, args.study_suffix)
    study.set_user_attr("n_folds", args.n_folds)
    study.set_user_attr("hpo_seed", HPO_SEED)
    study.set_user_attr("constraint_set", CONSTRAINT_SET)
    study.set_user_attr("n_training_admissions", int(len(train)))
    study.set_user_attr("max_rows", args.max_rows)
    done = len([t for t in study.trials if t.state in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)])
    remaining = max(0, args.n_trials - done)
    print(f"Study {study.study_name}: {done} finished trials, running {remaining} more "
          f"({args.n_folds} folds, {len(train):,} training admissions, device {args.device}/{args.xgb_device})")

    def objective(trial: optuna.Trial) -> float:
        params = SUGGEST[args.model](trial)
        f1s = []
        for fold, tr, va in folds:
            res = fit_and_score(args.model, params, args.target, tr, va, args)
            trial.set_user_attr(f"fold{fold}", res)
            f1s.append(res["f1_macro"])
            trial.report(float(np.mean(f1s)), step=fold)
            if fold < len(folds) - 1 and trial.should_prune():
                raise optuna.TrialPruned()
        for k in ("balanced_accuracy", "auroc_ovr_macro", "cohen_kappa"):
            trial.set_user_attr(f"mean_{k}", float(np.nanmean([trial.user_attrs[f"fold{f}"][k] for f, *_ in folds])))
        print(f"  trial {trial.number}: mean macro-F1 {np.mean(f1s):.4f} | {json.dumps(trial.params)}", flush=True)
        return float(np.mean(f1s))

    stop_at = datetime.fromisoformat(args.stop_at) if args.stop_at else None
    if stop_at and datetime.now() >= stop_at:
        print(f"past --stop-at {stop_at}; not starting a new trial")
        remaining = 0

    def deadline(study_, trial_):
        if stop_at and datetime.now() >= stop_at:
            print(f"reached --stop-at {stop_at}; stopping after trial {trial_.number}")
            study_.stop()

    if remaining:
        study.optimize(objective, n_trials=remaining, catch=(RuntimeError, ValueError), gc_after_trial=True,
                       callbacks=[deadline])
    if any(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials):
        print(f"Best {study.study_name}: macro-F1 {study.best_value:.4f} with {json.dumps(study.best_params)}")


def time_one_fit(args):
    train = load_training_patients(args.tag, args.max_rows)
    fold, tr, va = next(hpo_folds(train, args.n_folds))
    params = ({"n_d": 16, "n_a": 16, "n_steps": 5, "gamma": 1.3, "lambda_sparse": 1e-3, "lr": 2e-2,
               "batch_size": 4096, "virtual_batch_size": 256, "mask_type": "sparsemax", "class_balance": True,
               "monotonic": True} if args.model == "tabnet" else
              {"max_depth": 5, "learning_rate": 0.05, "min_child_weight": 10, "subsample": 0.8,
               "colsample_bytree": 0.8, "reg_lambda": 1.0, "reg_alpha": 0.0, "n_estimators": 2000, "class_balance": True})
    res = fit_and_score(args.model, params, args.target, tr, va, args)
    print(json.dumps(res, indent=2))
    per_trial = res["fit_seconds"] * args.n_folds
    print(f"one fit {res['fit_seconds']:.0f}s -> ~{per_trial / 60:.1f} min per unpruned trial; "
          f"{args.n_trials} trials x 4 targets ~ {per_trial * args.n_trials * 4 / 3600:.1f} h (upper bound, before pruning)")


def _finished(study):
    ok = (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)
    return sorted((t for t in study.trials if t.state in ok), key=lambda t: t.number)


def export(args):
    """All finished studies -> trials CSV, summary JSON and best_configs.json (train_r4_models.py --configs).

    Equal budget: for each target, both models' winners are chosen from their first N finished trials,
    N = the smaller of the two models' finished-trial counts (TabNet is the slow one, so N is set by how
    many TabNet trials completed before the deadline). The unrestricted best is reported alongside."""
    rows, best, summary = [], {"tabnet": {}, "xgboost": {}}, {}
    studies = {}
    sfx = args.study_suffix
    for db in sorted(HPO_DIR.glob(f"*{sfx}.db")):
        model, target = db.stem[: len(db.stem) - len(sfx)].split("_", 1)
        if model in best and target in TARGETS:  # only studies with exactly this suffix
            studies[(model, target)] = study_for(model, target, sfx, create=False)
    budget = {}
    for target in TARGETS:
        counts = [len(_finished(studies[(m, target)])) for m in best if (m, target) in studies]
        budget[target] = min(counts) if len(counts) == 2 and not args.no_equalize else None
    for (model, target), study in studies.items():
        states = pd.Series([t.state.name for t in study.trials]).value_counts().to_dict()
        for t in study.trials:
            row = {"model": model, "target": target, "trial": t.number, "state": t.state.name, "value": t.value,
                   "duration_s": t.duration.total_seconds() if t.duration else None,
                   **{f"param_{k}": v for k, v in t.params.items()},
                   **{k: v for k, v in t.user_attrs.items() if k.startswith("mean_")}}
            for k, v in t.user_attrs.items():
                if k.startswith("fold"):
                    row.update({f"{k}_{m}": v.get(m) for m in ("f1_macro", "balanced_accuracy", "auroc_ovr_macro", "fit_seconds")})
            rows.append(row)
        finished = _finished(study)
        n_eq = budget.get(target)
        pool = [t for t in finished[:n_eq] if t.state == optuna.trial.TrialState.COMPLETE] if n_eq else \
            [t for t in finished if t.state == optuna.trial.TrialState.COMPLETE]
        if pool:
            bt = max(pool, key=lambda t: t.value)
            best[model][target] = to_train_params(model, bt.params)
            unrestricted = study.best_trial
            summary[f"{model}/{target}"] = {
                "best_trial": bt.number, "best_mean_macro_f1": round(bt.value, 4),
                **{k: round(v, 4) for k, v in bt.user_attrs.items() if k.startswith("mean_")},
                "params": bt.params, "trial_states": states, "n_finished": len(finished),
                "equal_budget_n_trials": n_eq,
                "unrestricted_best": {"trial": unrestricted.number, "mean_macro_f1": round(unrestricted.value, 4)},
                "study_attrs": study.user_attrs}
    if not rows:
        raise SystemExit(f"no studies found in {HPO_DIR}")
    pd.DataFrame(rows).to_csv(HPO_DIR / f"hpo_trials{sfx}.csv", index=False)
    (HPO_DIR / f"hpo_summary{sfx}.json").write_text(json.dumps(summary, indent=2, default=str))
    (HPO_DIR / f"best_configs{sfx}.json").write_text(json.dumps(best, indent=2))
    for k, v in summary.items():
        print(f"{k:<36} best macro-F1 {v['best_mean_macro_f1']:.4f} (equal budget {v['equal_budget_n_trials']}, "
              f"of {v['n_finished']} finished; unrestricted {v['unrestricted_best']['mean_macro_f1']:.4f})  {v['trial_states']}")
    print(f"wrote hpo_trials{sfx}.csv, hpo_summary{sfx}.json, best_configs{sfx}.json to {HPO_DIR}")


def main():
    ap = argparse.ArgumentParser(description="Equal-budget Optuna search, TabNet vs XGBoost (training patients only)")
    ap.add_argument("--model", choices=["tabnet", "xgboost"])
    ap.add_argument("--target", choices=TARGETS)
    ap.add_argument("--tag", default="v3.1")
    ap.add_argument("--n-trials", type=int, default=25, help="total finished trials wanted in the study")
    ap.add_argument("--n-folds", type=int, default=3)
    ap.add_argument("--max-epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--device", default="auto", help="TabNet device")
    ap.add_argument("--xgb-device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--max-rows", type=int, help="subsample training patients (smoke tests only)")
    ap.add_argument("--study-suffix", default="", help="e.g. _smoke, keeps test studies apart")
    ap.add_argument("--stop-at", help="local ISO time (e.g. 2026-12-21T09:30); no new trial starts after it")
    ap.add_argument("--time-one-fit", action="store_true")
    ap.add_argument("--export", action="store_true")
    ap.add_argument("--no-equalize", action="store_true", help="export: pick from all trials, not the equal budget")
    args = ap.parse_args()

    if args.export:
        return export(args)
    if not (args.model and args.target):
        ap.error("--model and --target are required (one target per process)")
    if args.time_one_fit:
        return time_one_fit(args)
    run_search(args)


if __name__ == "__main__":
    main()
