"""
Revision 4 risk-model training for BOTH backends (Reviewer 2, comments 1 and 2a).

Never writes to artifacts/models (the deployed model). Output goes to
artifacts/models_r4/<name>/ in the portable model1_artifacts layout, so app.py can serve
either backend with RISK_MODEL=tabnet|xgboost and RISK_MODEL_DIR=<dir>.

Same data discipline as train_model1.run_final: train on training patients with CV fold != 0,
early stopping on CV fold 0, held-out test scored only with --evaluate-test.

Configurations
  default      TabNet: the deployed configuration (artifacts/models/manifest.json "config");
               XGBoost: the revision-3 tuned xgb_raw parameters (reports/evaluation/gbm_params.json),
               in the ordinal formulation (two binary monotone models per target; see baselines_gbm).
               Constraint set per_target (config/monotonic_constraints.json); XGBoost also gets
               native monotone_constraints.
  --configs F  JSON {"tabnet": {target: {...}}, "xgboost": {target: {...}}} with per-target
               settings, e.g. the HPO winners written by hpo_search.py --export-best.
               TabNet keys are ClinicalModelConfig fields; XGBoost keys are XGBClassifier
               parameters plus "class_balance".

    python train_r4_models.py --backend both                       # day 1: per-target constraints, deployed config
    python train_r4_models.py --backend both --configs ../artifacts/models/reports/hpo/best_configs.json \
        --name-suffix _tuned --evaluate-test                       # day 3: tuned winners, single test evaluation
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

import cohort_data
from baselines_gbm import GBMStratifier
from evaluate_model1 import metrics
from mimic_extract import FEATURES
from model1_artifacts import TARGETS
from train_model1 import ClinicalModelConfig, ClinicalRiskStratifier, frame_sha256, git_state, load_frames

ROOT = Path(__file__).resolve().parent.parent
DEPLOYED = ROOT / "artifacts" / "models"
OUT_ROOT = ROOT / "artifacts" / "models_r4"
GBM_PARAMS = DEPLOYED / "reports" / "evaluation" / "gbm_params.json"
TABNET_FIELDS = set(ClinicalModelConfig.__dataclass_fields__) - {"model_dir", "targets", "feature_cols"}


def splits(df):
    return (df[(df.split == "train") & (df.cv_fold != 0)], df[(df.split == "train") & (df.cv_fold == 0)],
            df[df.split == "test"])


def default_tabnet_config() -> dict:
    cfg = json.loads((DEPLOYED / "manifest.json").read_text())["config"]
    return {k: v for k, v in cfg.items() if k in TABNET_FIELDS and k != "tag"}


def default_xgb_params() -> dict:
    return {**json.loads(GBM_PARAMS.read_text())["params"]["xgb_raw"], "class_balance": True}


def device_name() -> str:
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"


def base_manifest(df, train_df, val_df, test_df, tag) -> dict:
    card = cohort_data.DERIVED / f"cohort_card_{tag}.json"
    split_card = cohort_data.DERIVED / f"cohort_card_{tag}_split.json"
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git": git_state(),
        "data": {
            "source": f"MIMIC-IV {tag} (PhysioNet credentialed access)",
            "cohort_content_sha256": frame_sha256(df, [c for c in df.columns if c not in ("split", "cv_fold")]),
            "split_content_sha256": frame_sha256(df, ["hadm_id", "subject_id", "split", "cv_fold"]),
            "n_train_admissions": int(len(train_df)), "n_val_admissions": int(len(val_df)),
            "n_test_admissions": int(len(test_df)),
            "label_definitions": json.loads(card.read_text())["definitions"],
            "eligibility": json.loads(split_card.read_text()).get("eligibility"),
        },
        "features": list(FEATURES),
        "targets": list(TARGETS),
        "revision": 4,
        "trained_on_device": device_name(),
    }


# ── TabNet ─────────────────────────────────────────────────────────────────────────────────────
def train_tabnet(df, configs: dict, constraint_set: str, out_dir: Path, tag: str, evaluate_test: bool):
    train_df, val_df, test_df = splits(df)
    merged, cfg_by_target = None, {}
    for target in TARGETS:
        params = {**default_tabnet_config(), **configs.get(target, {})}
        params["constraint_set"] = params.get("constraint_set", constraint_set)
        cfg = ClinicalModelConfig(tag=tag, **{k: v for k, v in params.items() if k in TABNET_FIELDS and k != "tag"})
        cfg.targets, cfg.model_dir = (target,), out_dir
        cfg_by_target[target] = cfg.summary()
        print(f"\n[tabnet] {target}: {json.dumps({k: cfg_by_target[target][k] for k in ('n_d', 'n_steps', 'lr', 'batch_size', 'constraint_set', 'monotonic', 'class_balance')})}")
        strat = ClinicalRiskStratifier(cfg).fit(train_df, val_df)
        if merged is None:
            merged = strat
        else:  # imputer/scaler are fitted on the same training rows, so they are identical across targets
            for attr in ("models", "mono", "class_prior", "training_info"):
                getattr(merged, attr)[target] = getattr(strat, attr)[target]
    merged.cfg.targets = tuple(TARGETS)
    val_metrics, *_ = merged.evaluate(val_df)
    test_metrics = merged.evaluate(test_df)[0] if evaluate_test else None

    manifest = {**base_manifest(df, train_df, val_df, test_df, tag), "backend": "tabnet",
                # repeated_cv.py reads "config"; it is the shared part (per-target values in config_by_target)
                "config": cfg_by_target[TARGETS[0]], "config_by_target": cfg_by_target,
                "training": merged.training_info,
                "metrics": {"validation_fold0": val_metrics, "test": test_metrics}}
    from model1_artifacts import ARTIFACT_SCHEMA_VERSION
    manifest["schema_version"] = ARTIFACT_SCHEMA_VERSION
    merged.cfg.model_dir = out_dir
    merged.save(out_dir, manifest, check_df=val_df)
    return val_metrics, test_metrics


# ── XGBoost ────────────────────────────────────────────────────────────────────────────────────
def fit_xgboost_per_target(train_df, val_df, configs: dict, constraint_set: str = "per_target",
                           native_monotone: bool = True, device: str = "cpu", seed: int = 42, ordinal: bool = True):
    """One xgb_raw GBMStratifier per target with its own parameters, merged into one object
    (imputer/scaler are fitted on the same training rows, so they are identical across targets)."""
    merged, params_by_target, info = None, {}, {}
    for target in TARGETS:
        params = {**default_xgb_params(), **configs.get(target, {})}
        class_balance = bool(params.pop("class_balance", True))
        params_by_target[target] = {**params, "class_balance": class_balance}
        t0 = time.time()
        strat = GBMStratifier("xgb_raw", params, seed=seed, targets=[target], constraint_set=constraint_set,
                              native_monotone=native_monotone, class_balance=class_balance, device=device,
                              ordinal=ordinal).fit(
            train_df, val_df)
        info[target] = {"best_iteration": strat.best_iter[target], "fit_seconds": round(time.time() - t0, 1)}
        print(f"[xgboost] {target}: best iteration {info[target]['best_iteration']} ({info[target]['fit_seconds']}s)")
        if merged is None:
            merged = strat
        else:
            for attr in ("models", "mono", "class_prior", "best_iter", "ordinal_shift"):
                getattr(merged, attr)[target] = getattr(strat, attr)[target]
    merged.targets = tuple(TARGETS)
    return merged, params_by_target, info


def train_xgboost(df, configs: dict, constraint_set: str, out_dir: Path, tag: str, evaluate_test: bool,
                  native_monotone: bool, device: str, seed: int, ordinal: bool = True):
    train_df, val_df, test_df = splits(df)
    merged, params_by_target, info = fit_xgboost_per_target(train_df, val_df, configs, constraint_set,
                                                            native_monotone, device, seed, ordinal)

    def score(part):
        y_true, y_pred, y_proba = merged.evaluate(part)
        return {t: {k: (None if v != v else round(float(v), 4)) for k, v in
                    metrics(y_true[t], y_pred[t], y_proba[t]).items()} for t in TARGETS}

    manifest = {**base_manifest(df, train_df, val_df, test_df, tag),
                "config": {"variant": "xgb_raw", "constraint_set": constraint_set,
                           "native_monotone": native_monotone, "seed": seed,
                           "formulation": "ordinal" if ordinal else "multiclass"},
                "config_by_target": params_by_target, "training": info,
                "metrics": {"validation_fold0": score(val_df), "test": score(test_df) if evaluate_test else None}}
    merged.save(out_dir, manifest, check_df=val_df)
    return manifest["metrics"]["validation_fold0"], manifest["metrics"]["test"]


def main():
    ap = argparse.ArgumentParser(description="Revision 4: train TabNet and/or XGBoost risk models into artifacts/models_r4")
    ap.add_argument("--backend", choices=["tabnet", "xgboost", "both"], default="both")
    ap.add_argument("--tag", default="v3.1")
    ap.add_argument("--constraints", choices=["per_target", "legacy"], default="per_target")
    ap.add_argument("--configs", type=Path, help="per-target configs JSON (e.g. HPO winners)")
    ap.add_argument("--out-root", type=Path, default=OUT_ROOT)
    ap.add_argument("--name-suffix", default="", help="output dirs are <out-root>/tabnet<suffix>, xgboost<suffix>")
    ap.add_argument("--no-native-monotone", action="store_true", help="XGBoost without monotone_constraints")
    ap.add_argument("--xgb-multiclass", action="store_true",
                    help="XGBoost as one 3-class softmax model (revision 3) instead of the ordinal pair; NOT monotone")
    ap.add_argument("--xgb-device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--evaluate-test", action="store_true", help="score the held-out test set once")
    args = ap.parse_args()

    out_root = args.out_root.resolve()
    if out_root == DEPLOYED.resolve() or DEPLOYED.resolve() in out_root.parents:
        raise SystemExit("refusing to write into the deployed artifacts/models")
    configs = json.loads(args.configs.read_text()) if args.configs else {}
    print(f"Device: {device_name()} | constraints: {args.constraints}")
    df = load_frames(args.tag)
    summary = {}
    # Resume after a crash (R4_SKIP_DONE=1, set by the overnight resume/chain scripts): a backend whose
    # output dir holds a _done.json written for these exact arguments and configs is not retrained.
    # The marker is written only after the artifact save (and its reload check) succeeded.
    skip_done = os.environ.get("R4_SKIP_DONE") == "1"
    run_key = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items() if k != "backend"}
    run_key["configs_sha256"] = hashlib.sha256(args.configs.read_bytes()).hexdigest() if args.configs else None

    def finished(name):
        marker = out_root / name / "_done.json"
        if skip_done and marker.exists():
            m = json.loads(marker.read_text())
            if m.get("run_key") == run_key:
                print(f"{name}: already trained with these arguments ({marker}); skipping (R4_SKIP_DONE=1)")
                return m["summary"]
        return None

    def mark_done(name, s):
        (out_root / name / "_done.json").write_text(json.dumps({"run_key": run_key, "summary": s}, indent=2))

    if args.backend in ("tabnet", "both"):
        name = f"tabnet{args.name_suffix}"
        summary["tabnet"] = finished(name)
        if summary["tabnet"] is None:
            val, test = train_tabnet(df, configs.get("tabnet", {}), args.constraints,
                                     out_root / name, args.tag, args.evaluate_test)
            summary["tabnet"] = {"validation_fold0": val, "test": test}
            mark_done(name, summary["tabnet"])
    if args.backend in ("xgboost", "both"):
        name = f"xgboost{args.name_suffix}"
        summary["xgboost"] = finished(name)
        if summary["xgboost"] is None:
            val, test = train_xgboost(df, configs.get("xgboost", {}), args.constraints,
                                      out_root / name, args.tag, args.evaluate_test,
                                      not args.no_native_monotone, args.xgb_device, args.seed, not args.xgb_multiclass)
            summary["xgboost"] = {"validation_fold0": val, "test": test}
            mark_done(name, summary["xgboost"])

    print("\nValidation (CV fold 0) macro-F1:")
    for b, s in summary.items():
        print(f"  {b:<8} " + "  ".join(f"{t.split('_')[0]} {s['validation_fold0'][t]['f1_macro']:.4f}" for t in TARGETS))


if __name__ == "__main__":
    main()
