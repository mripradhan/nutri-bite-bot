"""Revision 4, C1: the risk estimator is pluggable (RISK_MODEL=tabnet|xgboost) and the full pipeline
(risk -> portion engine -> API) runs with either backend. No MIMIC data needed: the XGBoost artifact
set is trained here on synthetic rows; the TabNet one is the tuned comparison model
(artifacts/models_r4/tabnet_tuned). From revision 4 the deployed artifacts/models is the tuned ordinal XGBoost."""
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
TABNET_DIR = ROOT / "artifacts" / "models_r4" / "tabnet_tuned"
DEPLOYED_DIR = ROOT / "artifacts" / "models"
sys.path.insert(0, str(ROOT / "clinical-models"))
from mimic_extract import FEATURES, TARGETS  # noqa: E402

PATIENT = {"age": 60, "sex_male": 1, "has_htn": 1, "has_dm": 1, "has_ckd": 1, "serum_sodium": 140,
           "serum_potassium": 5.2, "creatinine": 2.1, "egfr": 35, "hba1c": 7.9, "fbs": 150, "sbp": 150,
           "dbp": 90, "bmi": 28}
OUTPUT_KEYS = {"label", "severity_score", "confidence", "proba", "decision_proba", "feature_attribution"}


def _synthetic(n, seed, first_subject):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({f: rng.normal(0, 1, n) for f in FEATURES})
    for f in ("sex_male", "has_htn", "has_dm", "has_ckd"):
        df[f] = rng.integers(0, 2, n)
    df.loc[rng.random(n) < 0.1, "hba1c"] = np.nan  # missing values are imputed like in deployment
    df["subject_id"] = np.arange(first_subject, first_subject + n)
    for t in TARGETS:
        df[t] = np.digitize(df["serum_potassium"] + df["sbp"] + df["hba1c"].fillna(0) + rng.normal(0, 1, n),
                            [-0.5, 1.0]).astype(float)
    return df


@pytest.fixture(scope="module")
def xgb_dir(tmp_path_factory):
    from baselines_gbm import GBMStratifier

    out = tmp_path_factory.mktemp("xgb_artifacts")
    tr, va = _synthetic(3000, 0, 0), _synthetic(800, 1, 10_000)
    strat = GBMStratifier("xgb_raw", {"n_estimators": 60, "max_depth": 3, "learning_rate": 0.2},
                          constraint_set="per_target", native_monotone=True, n_jobs=1, ordinal=True).fit(tr, va)
    strat.save(out, {"created_utc": "test", "data": {"source": "synthetic test rows"}, "metrics": {}}, check_df=va)
    return out


def test_xgboost_predictor_has_the_tabnet_interface(xgb_dir):
    from model1_artifacts import Model1Predictor, XGBoostPredictor, load_predictor

    xgb = load_predictor(xgb_dir)
    assert isinstance(xgb, XGBoostPredictor) and xgb.backend == "xgboost"
    tab = load_predictor(TABNET_DIR)
    assert type(tab) is Model1Predictor and tab.backend == "tabnet"
    out_x, out_t = xgb.predict(PATIENT), tab.predict(PATIENT)
    assert set(out_x) == set(out_t) == set(TARGETS)
    for t in TARGETS:
        assert set(out_x[t]) == OUTPUT_KEYS
        assert 0.0 <= out_x[t]["severity_score"] <= 2.0
        assert abs(sum(out_x[t]["proba"].values()) - 1) < 1e-3
        assert out_x[t]["label"] in ("low", "moderate", "high")


def test_loading_the_wrong_backend_is_refused(xgb_dir):
    from model1_artifacts import Model1Predictor

    with pytest.raises(ValueError):
        Model1Predictor(xgb_dir)


APP_PROBE = textwrap.dedent("""
    import contextlib, io, json, os, sys, types
    sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(), "clinical-models"))
    for n, attrs in {"groq": {"Groq": lambda **k: None}, "flask_cors": {"CORS": lambda *a, **k: None}}.items():
        try:
            __import__(n)
        except ImportError:
            m = types.ModuleType(n); [setattr(m, k, v) for k, v in attrs.items()]; sys.modules[n] = m
    with contextlib.redirect_stdout(io.StringIO()):
        import app
    c = app.app.test_client()
    patient = json.loads(sys.argv[1])
    rec = c.post("/api/recommend", json={"patient": patient, "ingredients": ["Rice, milled (white)", "Spinach (Palak)"]})
    pred = c.post("/api/predict", json=patient)
    info = c.get("/api/model-info").get_json()
    print(json.dumps({"backend": app.PREDICTOR.backend, "recommend": rec.status_code, "predict": pred.status_code,
                      "n_recs": len(rec.get_json().get("recommendations", [])) if rec.status_code == 200 else 0,
                      "model_backend": info["model_backend"]}))
""")


def _run_app(env_extra):
    env = {**os.environ, **env_extra}
    env.pop("PYTHONPATH", None)
    proc = subprocess.run([sys.executable, "-c", APP_PROBE, json.dumps(PATIENT)], cwd=ROOT, env=env,
                          capture_output=True, text=True, timeout=600)
    return proc


@pytest.mark.parametrize("backend", ["tabnet", "xgboost"])
def test_full_pipeline_runs_with_either_backend(backend, xgb_dir):
    env = {"RISK_MODEL": backend}
    if backend == "xgboost":
        env["RISK_MODEL_DIR"] = str(xgb_dir)
    proc = _run_app(env)
    assert proc.returncode == 0, proc.stderr[-2000:]
    res = json.loads(proc.stdout.strip().splitlines()[-1])
    assert res["backend"] == backend
    assert res["recommend"] == 200 and res["n_recs"] == 2
    assert res["predict"] == 200
    assert res["model_backend"].lower().startswith(backend)


def test_default_serves_the_deployed_xgboost():
    env = {k: v for k, v in os.environ.items() if k not in ("RISK_MODEL", "RISK_MODEL_DIR")}
    proc = subprocess.run([sys.executable, "-c", APP_PROBE, json.dumps(PATIENT)], cwd=ROOT, env=env,
                          capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert json.loads(proc.stdout.strip().splitlines()[-1])["backend"] == "xgboost"


def test_mismatched_backend_refuses_to_start(xgb_dir):
    proc = _run_app({"RISK_MODEL": "tabnet", "RISK_MODEL_DIR": str(xgb_dir)})
    assert proc.returncode != 0
    assert "xgboost" in proc.stderr


def test_deployed_model_is_the_tuned_ordinal_xgboost():
    """Revision 4: artifacts/models holds the tuned ordinal XGBoost (two monotone binary models per target)."""
    from model1_artifacts import XGBoostPredictor, load_predictor

    pred = load_predictor(DEPLOYED_DIR)
    assert isinstance(pred, XGBoostPredictor)
    assert all(isinstance(pred.models[t], tuple) for t in TARGETS)
