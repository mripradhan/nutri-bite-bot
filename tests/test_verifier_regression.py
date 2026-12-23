"""Revision 4 (C3): the verifier's verdict on every development-set recipe is pinned; any change, in the
decision or in the issue types raised, fails this test. After an intentional change, regenerate with
    python clinical-models/verifier_benchmark_r4.py run --dev-only
and copy the verdicts into tests/data/verifier_dev_verdicts.json (see the bottom of this file).
Also checks that the lexicon is built from data: a new IFCT ingredient is picked up with no code change."""
import json
import os
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path[:0] = [ROOT, os.path.join(ROOT, "clinical-models")]
import recipe_verifier as rv  # noqa: E402
import verifier_benchmark_r4 as bench  # noqa: E402

PINNED = os.path.join(os.path.dirname(__file__), "data", "verifier_dev_verdicts.json")


def test_development_set_verdicts_are_unchanged():
    pinned = json.load(open(PINNED, encoding="utf-8"))
    df = bench.score(bench.DEV_CASES, bench.DEV_CONTEXTS)
    now = {r.id: {"verifier": r.verifier, "issues": r.verifier_issues if isinstance(r.verifier_issues, str) else ""}
           for r in df.itertuples()}
    changed = {k: (pinned.get(k), v) for k, v in now.items() if pinned.get(k) != v}
    assert not changed, changed
    assert set(pinned) == set(now)


def test_development_set_has_no_false_acceptance():
    df = bench.score(bench.DEV_CASES, bench.DEV_CONTEXTS)
    assert not ((df.truth != "valid") & (df.verifier == "accept")).any()


def test_new_ifct_ingredient_is_recognised_from_data_alone():
    cats = dict(rv.lexicon().category)
    cats["Kohlrabi (Ganth gobhi)"] = "Other Vegetables"            # not in IFCT table or synonym file
    lex = rv.Lexicon(cats, {})
    keys = {k for _, _, k in lex.spans("toss in the diced kohlrabi and ganth gobhi")}
    assert {"kohlrabi", "ganth gobhi"} <= keys
    old = rv._LEXICON
    try:
        rv._LEXICON = lex
        text = ("# Dish\nx\n## Ingredients\n- Rice, milled (white): 50 g\n## Instructions\n"
                "1. Cook the rice with diced kohlrabi.\n")
        res = rv.verify_recipe(text, [{"ingredient": "Rice, milled (white)", "max_grams": 100}])
        assert any(i["type"] == "ingredient_not_in_list" and i["ingredient"] == "Kohlrabi (Ganth gobhi)"
                   for i in res["issues"])
        text2 = text.replace("- Rice, milled (white): 50 g", "- Rice, milled (white): 50 g\n- Kohlrabi: 40 g")
        res2 = rv.verify_recipe(text2, [{"ingredient": "Rice, milled (white)", "max_grams": 100},
                                        {"ingredient": "Kohlrabi (Ganth gobhi)", "max_grams": 30}])
        assert any(i["type"] == "over_ceiling" for i in res2["issues"])
    finally:
        rv._LEXICON = old


def test_synonym_targets_are_ifct_names():
    syn = json.load(open(os.path.join(ROOT, "clinical-models", "config", "ingredient_synonyms.json"),
                         encoding="utf-8"))["synonyms"]
    assert set(syn) <= set(rv.lexicon().category)


# regenerate the pinned verdicts:
#   python -c "import csv,json; r=list(csv.DictReader(open('artifacts/models/reports/verifier_benchmark_r4/cases_dev.csv')));
#   json.dump({x['id']:{'verifier':x['verifier'],'issues':x['verifier_issues']} for x in r},
#   open('tests/data/verifier_dev_verdicts.json','w'),indent=1,sort_keys=True)"
