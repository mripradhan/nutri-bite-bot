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
