"""Revision 4, C2b/C2c: every daily budget and design parameter in the code has a provenance entry,
and the entries state the values the code actually uses."""
import ast
import inspect
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "clinical-models"))
sys.path.insert(0, str(ROOT))
CONFIG = ROOT / "clinical-models" / "config"
PROV = json.loads((CONFIG / "budget_provenance.json").read_text(encoding="utf-8"))
DESIGN = json.loads((CONFIG / "design_parameters.json").read_text(encoding="utf-8"))
NUTRIENTS = ("sodium_mg", "potassium_mg", "protein_g", "carbs_g", "phosphorus_mg")


def code_budgets():
    from train_model2 import Model2Config

    return Model2Config().daily_budgets


def provenance_value(row: str, nutrient: str):
    """Value implied by the provenance file for one budget cell, and its status."""
    exc = PROV["combination_exceptions"].get(f"{row}.{nutrient}")
    if exc:
        return exc["value"], exc["status"]
    base = PROV["base"]
    parts = ["healthy"] if row == "healthy" else row.split("_")
    cells = [base[p][nutrient] if nutrient in base.get(p, {}) else base["healthy"][nutrient] for p in parts]
    best = min(cells, key=lambda c: c["value"])
    return best["value"], best["status"]


def test_every_budget_cell_is_traced_and_matches_the_code():
    budgets = code_budgets()
    assert set(budgets) == {"healthy", "htn", "dm", "ckd", "ckd_htn", "ckd_dm", "dm_htn", "ckd_htn_dm"}
    for row, cells in budgets.items():
        assert set(cells) == set(NUTRIENTS), row
        for n in NUTRIENTS:
            value, status = provenance_value(row, n)
            assert cells[n] == value, f"{row}.{n}: code {cells[n]} != provenance {value}"
            assert status in PROV["statuses"], f"{row}.{n}: status {status!r}"


def test_every_base_entry_names_a_source_and_status():
    for cond, cells in PROV["base"].items():
        for n, c in cells.items():
            assert n in NUTRIENTS, f"{cond}.{n}"
            assert c["status"] in PROV["statuses"], f"{cond}.{n}"
            assert c.get("source") and c.get("statement"), f"{cond}.{n} needs a source and a statement"


def _app_constants():
    tree = ast.parse((ROOT / "app.py").read_text(encoding="utf-8"))
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                out[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                try:
                    out[node.targets[0].id] = eval(compile(ast.Expression(node.value), "app.py", "eval"), {})
                except Exception:
                    pass
    return out


@pytest.mark.parametrize("p", DESIGN["parameters"], ids=lambda p: p["name"])
def test_design_parameter_matches_the_code(p):
    import recipe_verifier
    import train_model2

    assert p["status"] in {"design-choice", "guideline-derived", "physical-constant"}
    assert p["role"] and p["rationale"]
    code = p["code"]
    if code.startswith("rule in "):
        src = inspect.getsource(train_model2.Model1Integration._tabnet_predict)
        assert f'"severity_score": {p["value"]}' in src, code
        return
    module, *attrs = code.split(".")
    if module == "app":
        value = _app_constants()[attrs[0]]
    else:
        obj = {"train_model2": train_model2, "recipe_verifier": recipe_verifier}[module]
        for a in attrs:
            obj = getattr(obj, a)
        value = obj
        if attrs[0] == "Model2Config":
            value = getattr(train_model2.Model2Config(), attrs[1])
    assert value == pytest.approx(p["value"]), f"{code}: code {value} != table {p['value']}"
