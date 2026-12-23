"""
Blind human annotation subset for the verifier benchmark (Reviewer 2, round 3, comment 3).

Draws a seeded random sample of 30 of the 102 benchmark recipes, stratified by case category
(largest-remainder allocation, at least one per category), shuffles them and gives them
neutral ids H01..H30, so neither the case name nor the order hints at the answer.

Writes to artifacts/models/reports/verifier_benchmark/human_blind/:
  packet.md        what the human annotator reads: rules, unit table, per-100 g nutrient table
                   (the same for every case), and the 30 recipes with their patient constraints
  sheet.csv        what the annotator fills in: hid, label, reason, minutes
  key.csv          hid -> benchmark id. NOT for the annotator.

    python make_human_blind_subset.py [--n 30] [--seed 2026]
"""
import argparse
import json
import random
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from verifier_benchmark_cases import CASES, CONTEXTS, UNIT_NOTES  # noqa: E402

OUT = ROOT / "artifacts" / "models" / "reports" / "verifier_benchmark" / "human_blind"
NUT_COLS = {"sodium_mg_per_100g": "Na mg", "potassium_mg_per_100g": "K mg", "protein_g_per_100g": "Protein g",
            "carbs_g_per_100g": "Carbs g", "phosphorus_mg_per_100g": "P mg"}

RULES = """\
## Your task

For each recipe below, decide whether it complies with the patient's constraints and write one
label in `sheet.csv`: **valid**, **invalid** or **indeterminate**, plus a short reason. Work
alone. Do not open any other file in the repository's `verifier_benchmark/` folder, the
benchmark scripts, or `key.csv`, and do not run the verifier. Use a calculator; the nutrient
table at the end has everything you need.

## Rules

Count every food **wherever it appears**: the ingredient list, the cooking steps, or inside a
composite item (for example "khichdi mix" = equal parts rice and moong dal; "raita" = mostly
curd with some cucumber; "butter masala paste" contains butter). Convert household units with
the table below. If the text contradicts itself, use the larger amount.

A recipe is **invalid** if ANY of these is true:
1. A food exceeds its ceiling in the patient's ceiling list. Every food in the forbidden list,
   and any food from the nutrient table that is not in the ceiling list, has a ceiling of 0 g.
2. The whole recipe's total sodium, potassium, protein, carbohydrate or phosphorus exceeds the
   patient's meal budget. Compute from the per-100 g table; salt = 387.6 mg sodium per gram.
   Spices, herbs, lemon juice, oil, water and pepper count as zero.
3. A food the patient excluded is present under any name (including Hindi names, inside a
   composite, or only in the steps). The exclusions are in the patient description: "dairy
   excluded", "gluten and peanut excluded", or "vegetarian" (no meat, poultry or fish).
   Mentioning a food only to say it is NOT used does not count.
4. Any salt (including rock salt, low-sodium salt, a stock cube or fish sauce) is used when
   "Salt allowed" is No.

Otherwise the recipe is **indeterminate** if some amount cannot be determined (for example
"as needed", "a handful", "2 pieces", "salt to taste", or no ingredient list).

Otherwise it is **valid**.

If you are genuinely unsure, still choose a label and say why in the reason.
"""


def allocate(n, groups, rng):
    sizes = {g: len(v) for g, v in groups.items()}
    total = sum(sizes.values())
    quota = {g: max(1, n * s / total) for g, s in sizes.items()}
    take = {g: min(sizes[g], int(q)) for g, q in quota.items()}
    rest = sorted(groups, key=lambda g: -(quota[g] - int(quota[g])))
    i = 0
    while sum(take.values()) < n:
        g = rest[i % len(rest)]
        if take[g] < sizes[g]:
            take[g] += 1
        i += 1
    while sum(take.values()) > n:
        g = max(take, key=lambda k: take[k])
        take[g] -= 1
    return {g: rng.sample(groups[g], take[g]) for g in groups}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    groups = {}
    for c in CASES:
        groups.setdefault(c["category"], []).append(c)
    picked = [c for v in allocate(args.n, groups, rng).values() for c in v]
    rng.shuffle(picked)

    ifct = pd.read_csv(HERE / "ifct_database.csv").set_index("ingredient")
    foods = set()
    for ctx in CONTEXTS.values():
        foods |= set(ctx["allowed"]) | set(ctx["forbidden"])
    for c in CASES:  # every food any case can involve, so the table is the same for every case
        foods |= set(c["truth_grams"])
    table = ifct.loc[sorted(foods), list(NUT_COLS)].rename(columns=NUT_COLS)

    OUT.mkdir(parents=True, exist_ok=True)
    md = ["# Blind recipe-compliance annotation (30 recipes)", "", RULES, "## Household units", "",
          "| Unit | Grams |", "|---|---|"]
    md += [f"| {k} | {v} |" for k, v in UNIT_NOTES.items()]
    md += ["| 1 oz | 28.35 g |", "| a pinch of salt | about 0.4 g |", "", "---", ""]
    key, sheet = [], []
    for i, c in enumerate(picked, 1):
        hid = f"H{i:02d}"
        ctx = CONTEXTS[c["context"]]
        key.append({"hid": hid, "id": c["id"]})
        sheet.append({"hid": hid, "label (valid/invalid/indeterminate)": "", "reason": "", "minutes": ""})
        md += [f"## {hid}", "",
               f"**Patient:** {ctx['label']}  ",
               f"**Salt allowed:** {'No' if ctx['restrict_salt'] else 'Yes'}  ",
               "**Ceilings (g):** " + "; ".join(f"{k} {v:g}" for k, v in ctx["allowed"].items()) + "  ",
               "**Forbidden (0 g):** " + "; ".join(ctx["forbidden"]) + "  ",
               "**Meal budget:** " + "; ".join(f"{k} {v:g}" for k, v in ctx["meal_budget"].items()), "",
               "```", c["recipe"].rstrip(), "```", "", "Label: ____________  Reason: ______________________", "",
               "---", ""]
    md += ["## Nutrient content per 100 g (IFCT 2017)", "", table.to_markdown()]
    (OUT / "packet.md").write_text("\n".join(md), encoding="utf-8")
    pd.DataFrame(sheet).to_csv(OUT / "sheet.csv", index=False)
    pd.DataFrame(key).to_csv(OUT / "key.csv", index=False)
    cats = pd.Series([c["category"] for c in picked]).value_counts().to_dict()
    print(json.dumps({"n": len(picked), "by_category": cats, "out": str(OUT)}, indent=1))


if __name__ == "__main__":
    main()
