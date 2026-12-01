"""Every HTN/T2DM/CKD combination must get its own row of Supplementary Table 16
(regression test: HTN+T2DM without CKD used to fall back to the healthy budget)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "clinical-models"))
from train_model2 import BudgetCalculator, Model2Config  # noqa: E402

# (ckd, htn, dm) -> (Na mg, K mg, protein g, carbs g, P mg), as in Supplementary Table 16
TABLE_16 = {
    (0, 0, 0): (2300, 4700, 56, 275, 1250),
    (0, 1, 0): (1500, 4700, 56, 275, 1250),
    (0, 0, 1): (2300, 4700, 56, 180, 1250),
    (1, 0, 0): (2000, 2000, 42, 275, 800),
    (1, 1, 0): (1500, 2000, 42, 275, 800),
    (1, 0, 1): (2000, 2000, 42, 150, 800),
    (1, 1, 1): (1500, 2000, 42, 150, 800),
    (0, 1, 1): (1500, 4700, 56, 180, 1250),
}


def test_all_eight_combinations_match_table_16():
    calc = BudgetCalculator(Model2Config())
    for (ckd, htn, dm), want in TABLE_16.items():
        b = calc.get_daily_budget(has_ckd=bool(ckd), has_htn=bool(htn), has_dm=bool(dm))
        got = (b.sodium_mg_remaining, b.potassium_mg_remaining, b.protein_g_remaining,
               b.carbs_g_remaining, b.phosphorus_mg_remaining)
        assert got == want, f"ckd={ckd} htn={htn} dm={dm}: {got} != {want}"
