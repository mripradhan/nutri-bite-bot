"""The recommendation endpoint must not crash when laboratory values are missing
(regression: a null eGFR for a patient without a CKD flag raised a TypeError -> HTTP 500)."""
import contextlib
import io
import os
import sys
import types

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "clinical-models"))
for _n, _attrs in {"groq": {"Groq": lambda **k: None}, "flask_cors": {"CORS": lambda *a, **k: None}}.items():
    try:
        __import__(_n)
    except ImportError:
        _m = types.ModuleType(_n)
        for _k, _v in _attrs.items():
            setattr(_m, _k, _v)
        sys.modules[_n] = _m
with contextlib.redirect_stdout(io.StringIO()):
    import app  # noqa: E402

BASE = {"age": 60, "sex_male": 1, "has_htn": 1, "has_dm": 0, "has_ckd": 0, "serum_sodium": 140,
        "serum_potassium": 4.5, "creatinine": 1.0, "egfr": 80, "hba1c": 5.5, "fbs": 95, "sbp": 140,
        "dbp": 85, "bmi": 25}
LABS = [k for k in BASE if k not in ("age", "sex_male", "has_htn", "has_dm", "has_ckd")]


def _post(patient):
    return app.app.test_client().post("/api/recommend", json={
        "patient": patient, "ingredients": ["Rice, milled (white)", "Spinach (Palak)"]})


def test_each_lab_missing_returns_200():
    for lab in LABS:
        for ckd in (0, 1):
            r = _post({**BASE, "has_ckd": ckd, lab: None})
            assert r.status_code == 200, (lab, ckd, r.status_code)


def test_all_labs_missing_returns_200():
    r = _post({**BASE, **{k: None for k in LABS}})
    assert r.status_code == 200
    assert all(x["max_grams"] >= 0 for x in r.get_json()["recommendations"])
