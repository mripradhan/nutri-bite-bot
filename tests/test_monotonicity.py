"""Revision 4, C2a: per-target monotonic constraints and the empirical monotonicity of the final predictions.

- the constraint table is well formed and the legacy vector is unchanged (old artifacts must reproduce);
- the ICE violation detector finds violations when they exist and none when they don't;
- regression: every committed monotonicity report stays within the violation rates stated in
  clinical-models/config/monotonicity_thresholds.json (rerun monotonicity_check.py after retraining).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "clinical-models"))
from mimic_extract import FEATURES, TARGETS  # noqa: E402
from monotonicity_check import ice_violations  # noqa: E402
from train_model1 import build_monotonic_constraints, load_constraint_table  # noqa: E402

REPORTS = ROOT / "artifacts" / "models" / "reports" / "monotonicity"
THRESHOLDS = ROOT / "clinical-models" / "config" / "monotonicity_thresholds.json"
LEGACY = {"creatinine": 1, "serum_potassium": 1, "hba1c": 1, "fbs": 1, "sbp": 1, "dbp": 1, "bmi": 1,
          "serum_sodium": 1, "egfr": -1}


def test_legacy_vector_unchanged():
    assert build_monotonic_constraints(list(FEATURES)) == [LEGACY.get(f, 0) for f in FEATURES]


def test_per_target_table_is_well_formed():
    table = load_constraint_table()
    assert set(table) == set(TARGETS)
    for target, cons in table.items():
        assert set(cons) <= set(FEATURES), f"{target}: unknown feature"
        assert set(cons.values()) <= {-1, 1}, f"{target}: directions must be +1/-1 (0 = leave out)"
        vec = build_monotonic_constraints(list(FEATURES), target)
        assert vec == [cons.get(f, 0) for f in FEATURES]
    # the revision-3 problems the reviewer pointed at must be gone
    assert table["potassium_sensitivity"].get("bmi", 0) == 0
    assert table["carb_sensitivity"].get("serum_sodium", 0) == 0
    # and no two targets share the legacy all-in-one vector any more
    assert len({tuple(build_monotonic_constraints(list(FEATURES), t)) for t in TARGETS}) == len(TARGETS)


def test_unknown_target_rejected():
    with pytest.raises(KeyError):
        build_monotonic_constraints(list(FEATURES), "no_such_target")


def test_every_constrained_feature_has_a_rationale():
    raw = json.loads((ROOT / "clinical-models" / "config" / "monotonic_constraints.json").read_text(encoding="utf-8"))
    for target, spec in raw["targets"].items():
        for feat in spec["constraints"]:
            assert spec["rationale"].get(feat), f"{target}/{feat} has no rationale"


def test_ice_detector():
    X = np.zeros((5, 2))
    grid = np.linspace(0, 1, 11)
    up = lambda R: R[:, 0]  # monotone increasing in feature 0
    r = ice_violations(up, X, 0, grid, +1, 1e-9)
    assert r["pct_patients_with_violation"] == 0 and r["max_violation"] == 0
    r = ice_violations(up, X, 0, grid, -1, 1e-9)  # wrong direction: every patient violates
    assert r["pct_patients_with_violation"] == 100 and r["max_violation"] == pytest.approx(1.0)
    bump = lambda R: np.sin(np.pi * R[:, 0])  # rises then falls by 1
    r = ice_violations(bump, X, 0, grid, +1, 1e-9)
    assert r["pct_patients_with_violation"] == 100 and r["max_violation"] == pytest.approx(1.0, abs=1e-9)


def _reports():
    if not THRESHOLDS.exists():
        return []
    labels = json.loads(THRESHOLDS.read_text())["max_pct_patients_with_violation"]
    return [(label, limit) for label, limit in labels.items()]


@pytest.mark.parametrize("label,limits", _reports())
def test_violation_rate_within_threshold(label, limits):
    path = REPORTS / f"{label}.json"
    if not path.exists():
        pytest.skip(f"{path.name} not generated on this machine (needs MIMIC-IV)")
    results = json.loads(path.read_text())["results"]
    for target, feats in results.items():
        for feat, entry in feats.items():
            got = entry["calibrated"]["pct_patients_with_violation"]
            limit = limits.get(f"{target}/{feat}", limits.get("*"))
            assert got <= limit, f"{label} {target}/{feat}: {got}% of patients violate (limit {limit}%)"


# ── ordinal XGBoost: monotone by construction (synthetic data, no MIMIC) ─────────────────────────
def _synthetic_frame(n, seed, first_subject):
    import pandas as pd

    rng = np.random.default_rng(seed)
    df = pd.DataFrame({f: rng.normal(0, 1, n) for f in FEATURES})
    for f in ("sex_male", "has_htn", "has_dm", "has_ckd"):
        df[f] = rng.integers(0, 2, n)
    df["subject_id"] = np.arange(first_subject, first_subject + n)
    # outcomes that are deliberately NOT monotone in some constrained features (U-shape in sbp, egfr)
    for t in TARGETS:
        z = df["serum_potassium"] + df["hba1c"] + np.abs(df["sbp"]) + 0.5 * np.abs(df["egfr"]) + rng.normal(0, 1, n)
        df[t] = np.digitize(z, [1.0, 2.5]).astype(float)
    return df


def _fit_gbm(ordinal, tmp_path=None):
    from baselines_gbm import GBMStratifier

    tr, va = _synthetic_frame(4000, 0, 0), _synthetic_frame(1000, 1, 100_000)
    strat = GBMStratifier("xgb_raw", {"n_estimators": 80, "max_depth": 4, "learning_rate": 0.2},
                          constraint_set="per_target", native_monotone=True, n_jobs=1, ordinal=ordinal).fit(tr, va)
    return strat, va


def _max_violation_rate(score_fn, X, table):
    worst = 0.0
    for target, cons in table.items():
        for feat, d in cons.items():
            j = list(FEATURES).index(feat)
            grid = np.linspace(-2.5, 2.5, 21)
            r = ice_violations(lambda R, t=target: score_fn(R, t), X, j, grid, d, 1e-9)
            worst = max(worst, r["pct_patients_with_violation"])
    return worst


def test_ordinal_xgboost_expected_severity_is_monotone(tmp_path):
    from model1_artifacts import XGBoostPredictor

    strat, va = _fit_gbm(ordinal=True)
    strat.save(tmp_path, {"created_utc": "test", "data": {"source": "synthetic"}, "metrics": {}}, check_df=va)
    pred = XGBoostPredictor(tmp_path)
    X = va[list(pred.feature_names)].to_numpy(dtype=float)[:200]
    sev = np.array([0.0, 1.0, 2.0])
    for calibrated in (True, False):
        rate = _max_violation_rate(lambda R, t: pred.predict_proba_matrix(R, t, calibrated=calibrated) @ sev,
                                   X, load_constraint_table())
        assert rate == 0.0, f"ordinal XGBoost violated monotonicity (calibrated={calibrated}): {rate}%"
    out = pred.predict({f: float(v) for f, v in zip(pred.feature_names, X[0])})
    for t in TARGETS:
        assert abs(sum(out[t]["proba"].values()) - 1) < 1e-3
        assert min(out[t]["proba"].values()) >= 0


def test_multiclass_xgboost_with_native_constraints_is_not_monotone():
    """Documents why the ordinal formulation is used: softmax class probabilities are not constrained."""
    strat, va = _fit_gbm(ordinal=False)
    import pandas as pd

    X = va[list(FEATURES)].to_numpy(dtype=float)[:200]
    sev = np.array([0.0, 1.0, 2.0])
    fn = lambda R, t: strat.calibrated(pd.DataFrame(R, columns=list(FEATURES)), t) @ sev
    assert _max_violation_rate(fn, X, load_constraint_table()) > 0
