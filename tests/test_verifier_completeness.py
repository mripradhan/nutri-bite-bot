"""Revision 4 (C3): no route returns a recipe that has not passed the whole-recipe verifier.

Static: every route function in app.py whose JSON response carries a "recipe" calls
recipe_verifier.verify_recipe on the text it returns.
Dynamic: /api/generate-recipe is driven with a stub language model that returns recipes failing only
outside the ingredient list (an unlisted food in the steps, a contradicting quantity, salt for a
no-salt patient); the route must never return them, and whatever it returns must re-verify."""
import ast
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
import recipe_verifier as rv  # noqa: E402

PATIENT = {"age": 60, "sex_male": 1, "has_htn": 1, "has_dm": 0, "has_ckd": 0, "serum_sodium": 140,
           "serum_potassium": 4.5, "creatinine": 1.0, "egfr": 80, "hba1c": 5.5, "fbs": 95, "sbp": 140,
           "dbp": 85, "bmi": 25}
INGREDIENTS = ["Rice, milled (white)", "Green gram dal (Moong dal)", "Bottle gourd (Lauki)"]


def _route_functions(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            for d in node.decorator_list:
                if isinstance(d, ast.Call) and getattr(d.func, "attr", "") == "route":
                    yield node


def _returns_recipe(fn) -> bool:
    for node in ast.walk(fn):
        if isinstance(node, ast.Dict):
            if any(isinstance(k, ast.Constant) and k.value == "recipe" for k in node.keys):
                return True
    return False


def _calls_verifier(fn) -> bool:
    return any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
               and n.func.attr == "verify_recipe" for n in ast.walk(fn))


def test_every_route_that_returns_a_recipe_calls_the_verifier():
    tree = ast.parse(open(os.path.join(ROOT, "app.py"), encoding="utf-8").read())
    recipe_routes = [f.name for f in _route_functions(tree) if _returns_recipe(f)]
    assert recipe_routes, "no recipe-returning route found: the static check is not looking at app.py"
    assert all(_calls_verifier(f) for f in _route_functions(tree) if _returns_recipe(f)), recipe_routes


class _StubLLM:
    """Stands in for the Groq client; returns the given drafts in turn."""

    def __init__(self, drafts):
        self.drafts, self.calls = list(drafts), 0
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self._create))

    def _create(self, **_):
        text = self.drafts[min(self.calls, len(self.drafts) - 1)]
        self.calls += 1
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=text))])


def _draft(steps: str, grams=(20, 10, 40)) -> str:
    return ("# Lauki dal\nA light dal.\n## Ingredients\n"
            f"- Rice, milled (white): {grams[0]} g\n- Green gram dal (Moong dal): {grams[1]} g\n"
            f"- Bottle gourd (Lauki): {grams[2]} g\n- Water: 300 ml\n## Instructions\n{steps}\n")


BAD_OUTSIDE_THE_LIST = [
    _draft("1. Cook the dal with a diced potato."),               # unlisted food in the steps
    _draft("1. Cook the dal. Serve with two rotis."),             # unlisted serving suggestion
    _draft("1. Cook 500 g of lauki with the dal."),               # quantity contradicting the list
    _draft("1. Cook the dal and season with salt."),              # salt for a hypertensive patient
    _draft("1. Cook the dal; add another 200 g of moong dal."),  # addition in the steps
]


def _generate(stub, monkeypatch):
    monkeypatch.setattr(app, "groq_client", stub)
    monkeypatch.setattr(app, "save_patient_data", lambda *a, **k: None)
    with contextlib.redirect_stdout(io.StringIO()):
        r = app.app.test_client().post("/api/generate-recipe", json={
            "patient": PATIENT, "ingredients": INGREDIENTS})
    return r


def test_recipe_failing_only_outside_the_ingredient_list_is_never_returned(monkeypatch):
    for bad in BAD_OUTSIDE_THE_LIST:
        stub = _StubLLM([bad])
        r = _generate(stub, monkeypatch)
        assert r.status_code in (200, 422), r.status_code
        if r.status_code == 200:
            body = r.get_json()
            assert body["recipe"] != bad
            assert body["verification"]["status"] == "template_fallback"
            assert stub.calls == app.RECIPE_MAX_ATTEMPTS


def test_returned_recipe_re_verifies_and_a_clean_draft_is_accepted_first_time(monkeypatch):
    stub = _StubLLM([_draft("1. Rinse the rice and dal. Cook with the lauki in the water.", grams=(5, 3, 10))])
    r = _generate(stub, monkeypatch)
    assert r.status_code == 200
    body = r.get_json()
    assert body["verification"]["status"] == "verified" and stub.calls == 1, body["verification"]
    ceilings = {x["ingredient"]: x["max_grams"] for x in body["portions_used"]}
    checked = [{"ingredient": k, "max_grams": v} for k, v in ceilings.items()]
    assert rv.verify_recipe(body["recipe"], checked, restrict_salt=True)["ok"]
