"""Revision 4, C2b/C2c: LaTeX supplement tables for the budget provenance and the design parameters.

Reads config/budget_provenance.json and config/design_parameters.json (checked against the code by
tests/test_provenance.py) and writes to artifacts/models/reports/supplement/:

  r4_S5_budget_provenance.tex   source and status of every base daily budget value, plus the combination rule
  r4_S6_design_parameters.tex   every numeric design parameter with role, rationale and status

Run:  python export_provenance_tables.py
"""
from __future__ import annotations

import json
from pathlib import Path

from export_supplement_tables import esc as _esc, table


def esc(s) -> str:
    """export_supplement_tables.esc plus the text-mode characters these tables contain."""
    out = _esc(s)
    for a, b in (("+-", "$\\pm$"), ("<=", "$\\leq$"), ("<", "$<$"), (">", "$>$"), ("~", "$\\sim$")):
        out = out.replace(a, b)
    return out

ROOT = Path(__file__).resolve().parent.parent
CONFIG = Path(__file__).resolve().parent / "config"
OUT = ROOT / "artifacts" / "models" / "reports" / "supplement"
NUTRIENT = {"sodium_mg": "Sodium (mg)", "potassium_mg": "Potassium (mg)", "protein_g": "Protein (g)",
            "carbs_g": "Carbohydrate (g)", "phosphorus_mg": "Phosphorus (mg)"}
CONDITION = {"healthy": "No condition", "htn": "HTN", "dm": "T2DM", "ckd": "CKD"}


def provenance_tex(prov: dict) -> str:
    rows = []
    for cond, cells in prov["base"].items():
        for n, c in cells.items():
            rows.append([esc(CONDITION[cond]), esc(NUTRIENT[n]), esc(c["value"]), esc(c["status"]),
                         esc(c["source"]), esc(c["statement"])])
    for key, c in prov["combination_exceptions"].items():
        row, n = key.split(".")
        rows.append([esc(row.replace("_", " + ").upper().replace("DM", "T2DM")), esc(NUTRIENT[n]), esc(c["value"]),
                     esc(c["status"]), "--", esc(c["statement"])])
    caption = ("Source and status of every daily nutrient budget value. Combination rows take the most restrictive "
               "component value per nutrient, except where listed. Per-kg and per-energy recommendations are converted "
               f"at a {prov['reference_adult']['body_weight_kg']} kg, {prov['reference_adult']['energy_kcal_per_day']} kcal "
               "reference adult. No value has been validated by dietitians.")
    return table(caption, "tab:r4-budget-provenance",
                 ["Condition", "Nutrient", "Value", "Status", "Source", "Statement"], rows,
                 "llrlp{4cm}p{5cm}")


def design_tex(design: dict) -> str:
    rows = [[esc(p["name"]), esc(round(p["value"], 4)), esc(p["role"]), esc(p["rationale"]), esc(p["status"]),
             esc(p["sensitivity"] or "--")] for p in design["parameters"]]
    caption = ("Design parameters of the portion engine and recipe pipeline. ``design-choice'' means chosen by the "
               "authors, with no clinical validity claimed; a sensitivity analysis shows how much results depend on a "
               "value, not that the value is valid.")
    return table(caption, "tab:r4-design-parameters",
                 ["Parameter", "Value", "Role", "Rationale", "Status", "Sensitivity"], rows,
                 "p{3cm}rp{3.5cm}p{4.5cm}lp{2.5cm}")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    prov = json.loads((CONFIG / "budget_provenance.json").read_text(encoding="utf-8"))
    design = json.loads((CONFIG / "design_parameters.json").read_text(encoding="utf-8"))
    (OUT / "r4_S5_budget_provenance.tex").write_text(provenance_tex(prov), encoding="utf-8")
    (OUT / "r4_S6_design_parameters.tex").write_text(design_tex(design), encoding="utf-8")
    print(f"wrote r4_S5_budget_provenance.tex, r4_S6_design_parameters.tex to {OUT}")


if __name__ == "__main__":
    main()
