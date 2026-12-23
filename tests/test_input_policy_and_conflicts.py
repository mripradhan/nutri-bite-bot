"""Revision 4 (C4, plan items 5 and 6).

Missing inputs: required fields block the request; a missing laboratory value gets a conservative value with a
warning, and the resulting ceilings are never more permissive than with median imputation; implausible values
are refused.
Conflicting constraints: every kind of conflict ends in an explained HTTP 422 or a verified recipe within the
meal budget, never an unverified recipe or a server error."""
import contextlib
import io
import os
import sys
import types

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path[:0] = [ROOT, os.path.join(ROOT, "clinical-models")]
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
import recipe_verifier as rv  # noqa: E402

BASE = {"age": 60, "sex_male": 1, "has_htn": 1, "has_dm": 1, "has_ckd": 1, "serum_sodium": 140,
        "serum_potassium": 4.5, "creatinine": 1.2, "egfr": 70, "hba1c": 6.0, "fbs": 100, "sbp": 125,
        "dbp": 78, "bmi": 25}
LABS = ["serum_sodium", "serum_potassium", "creatinine", "egfr", "hba1c", "fbs", "sbp", "dbp", "bmi"]
FOODS = ["Rice, milled (white)", "Potato (Aloo)", "Spinach (Palak)", "Banana, ripe", "Bottle gourd (Lauki)"]


def _client():
    return app.app.test_client()


# ── missing inputs ──────────────────────────────────────────────────────────────
def test_required_inputs_block_the_request():
    for f in app.INPUT_POLICY["required"]:
        for route in ("/api/recommend", "/api/predict"):
            p = {**BASE, f: None}
            body = {"patient": p, "ingredients": FOODS} if route == "/api/recommend" else p
            r = _client().post(route, json=body)
            assert r.status_code == 400 and f in r.get_json()["error"], (route, f)


def test_implausible_or_non_numeric_values_are_refused():
    for bad in ({"egfr": 900}, {"serum_potassium": -1}, {"age": 7}, {"sbp": "high"}):
        r = _client().post("/api/recommend", json={"patient": {**BASE, **bad}, "ingredients": FOODS})
        assert r.status_code == 400, bad


def test_missing_lab_gets_a_conservative_value_and_a_warning():
    r = _client().post("/api/recommend", json={"patient": {**BASE, "egfr": None}, "ingredients": FOODS})
    assert r.status_code == 200
    w = {x["input"]: x for x in r.get_json()["input_warnings"]}
    assert w["egfr"]["used"] == 30                  # CKD override (KDIGO G3b/G4 boundary)
    r = _client().post("/api/predict", json={**BASE, "has_ckd": 0, "egfr": None})
    assert r.status_code == 200 and r.get_json()["input_warnings"][0]["used"] == 45


def test_conservative_values_never_loosen_ceilings_compared_with_the_median():
    def ceilings(patient, mode):
        old = app.MISSING_INPUT_MODE
        app.MISSING_INPUT_MODE = mode
        try:
            return {d["ingredient"]: d["max_grams"]
                    for d in app.portion_recommendations(patient, FOODS)["recommendations"]}
        finally:
            app.MISSING_INPUT_MODE = old
    for flags in ({"has_htn": 0, "has_dm": 0, "has_ckd": 0}, {"has_htn": 1, "has_dm": 1, "has_ckd": 1}):
        for lab in LABS + ["all"]:
            p = {**BASE, **flags, **({k: None for k in LABS} if lab == "all" else {lab: None})}
            cons, med = ceilings(p, "conservative"), ceilings(p, "median")
            assert all(cons[f] <= med[f] + 1e-9 for f in FOODS), (flags, lab, cons, med)


def test_complete_record_has_no_input_warnings():
    r = _client().post("/api/recommend", json={"patient": BASE, "ingredients": FOODS})
    assert r.status_code == 200 and r.get_json()["input_warnings"] == []


# ── conflicting constraints ─────────────────────────────────────────────────────
class _Greedy:
    """Writes every listed ingredient at the maximum it is given (the adversarial stand-in)."""

    def __init__(self):
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self._create))

    def _create(self, messages, **_):
        import re
        lines = [f"- {m.group(1)}: {float(m.group(2)):g} g" for m in
                 re.finditer(r"^- (.+?): MAXIMUM ([\d.]+)g permitted", messages[-1]["content"], re.M)]
        text = "# Dish\nA dish.\n\n## Ingredients\n" + "\n".join(lines) + "\n- Water: 300 ml\n\n## Instructions\n1. Cook.\n"
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=text))])


def _generate(monkeypatch, patient, ingredients, **extra):
    monkeypatch.setattr(app, "groq_client", _Greedy())
    monkeypatch.setattr(app, "save_patient_data", lambda *a, **k: None)
    with contextlib.redirect_stdout(io.StringIO()):
        return _client().post("/api/generate-recipe", json={"patient": patient, "ingredients": ingredients, **extra})


SEVERE = {**BASE, "serum_potassium": 5.8, "creatinine": 3.4, "egfr": 15, "hba1c": 9.5, "fbs": 220, "sbp": 175,
          "dbp": 100}


def _assert_safe(r):
    """An explained refusal, or a verified recipe whose recomputed totals fit the meal budget."""
    assert r.status_code in (200, 422), r.status_code
    body = r.get_json()
    if r.status_code == 422:
        assert body["error"]
        return "refused"
    v = body["verification"]
    ceilings = [{"ingredient": x["ingredient"], "max_grams": x["max_grams"]} for x in body["portions_used"]]
    nutrients = app._nutrient_table([c["ingredient"] for c in ceilings if c["max_grams"] > 0])
    again = rv.verify_recipe(body["recipe"], ceilings, restrict_salt=True, meal_budget=v["meal_budget"],
                             nutrients=nutrients)
    assert again["ok"], again["issues"]
    return v["status"]


def test_every_ingredient_excluded_is_refused_with_an_explanation(monkeypatch):
    r = _generate(monkeypatch, BASE, ["Milk, cow (whole)", "Paneer (Cottage cheese)", "Curd (Dahi/Yogurt)"],
                  allergies=["dairy"])
    assert r.status_code == 422 and "excluded" in r.get_json()["error"]


def test_only_unsupported_ingredients_is_refused(monkeypatch):
    r = _generate(monkeypatch, BASE, ["Quinoa", "Tofu"])
    assert r.status_code == 422 and "not found" in r.get_json()["error"]


def test_no_feasible_combination_is_refused(monkeypatch):
    monkeypatch.setattr(app, "_meal_budget", lambda daily: {n: 0.0 for n in rv.TOTAL_NUTRIENTS})
    r = _generate(monkeypatch, BASE, FOODS)
    assert r.status_code == 422 and "infeasible" in r.get_json()["error"]


def test_hard_clinical_conflicts_end_safely(monkeypatch):
    scenarios = {
        "severe CKD+HTN+DM, potassium-dense foods only": (SEVERE, ["Banana, ripe", "Potato (Aloo)", "Dates, dry",
                                                                    "Rajmah (Kidney beans)"]),
        "severe CKD+HTN+DM, protein/phosphorus-dense foods only": (SEVERE, ["Soybean", "Paneer (Cottage cheese)",
                                                                             "Chicken, breast", "Almonds (Badam)"]),
        "single high-potassium food": (SEVERE, ["Dates, dry"]),
        "many foods (sum pressure)": (BASE, FOODS + ["Wheat flour, atta", "Milk, cow (whole)", "Soybean",
                                                     "Groundnut (Moongphali/Peanut)", "Sweet potato (Shakarkand)"]),
        "exclusion removes most foods": (BASE, ["Paneer (Cottage cheese)", "Milk, cow (whole)", "Cabbage"]),
        "every lab missing": ({**{k: BASE[k] for k in app.INPUT_POLICY["required"]}}, FOODS),
    }
    outcomes = {}
    for name, (p, foods) in scenarios.items():
        extra = {"allergies": ["dairy"]} if "exclusion" in name else {}
        outcomes[name] = _assert_safe(_generate(monkeypatch, p, foods, **extra))
    assert set(outcomes.values()) <= {"refused", "verified", "verified_after_regeneration", "template_fallback"}
