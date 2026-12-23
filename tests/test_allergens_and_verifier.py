import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import allergens
import recipe_verifier as rv

ALLOWED = [
    {"ingredient": "Rice, milled (white)", "max_grams": 116.3},
    {"ingredient": "Green gram dal (Moong dal)", "max_grams": 34.2},
    {"ingredient": "Paneer (Cottage cheese)", "max_grams": 24.9},
    {"ingredient": "Banana, ripe", "max_grams": 0.0},
]

GOOD = """# Dal rice
Simple dish.
## Ingredients
- Rice, milled (white): 100 g
- Green gram dal (Moong dal): 30 g
- Water: 400 ml
## Instructions
1. Cook.
"""


def test_good_recipe_passes():
    r = rv.verify_recipe(GOOD, ALLOWED)
    assert r["ok"], r["issues"]
    assert [x["stated_grams"] for x in r["records"]][:2] == [100.0, 30.0]


def test_over_ceiling_fails_even_by_a_gram():
    r = rv.verify_recipe(GOOD.replace("30 g", "35 g"), ALLOWED)
    assert not r["ok"] and any(i["type"] == "over_ceiling" for i in r["issues"])


def test_forbidden_ingredient_with_zero_ceiling_fails():
    t = GOOD.replace("- Water", "- Banana, ripe: 5 g\n- Water")
    r = rv.verify_recipe(t, ALLOWED)
    assert any(i["type"] == "over_ceiling" and i["ingredient"] == "Banana, ripe" for i in r["issues"])


def test_volume_units_convert_conservatively_and_unconvertible_units_or_unoffered_foods_fail():
    # revision 4: a cup of rice reads as 200 g (heavy density), which is over the 116.3 g ceiling
    r = rv.verify_recipe(GOOD.replace("100 g", "1 cup"), ALLOWED)
    assert any(i["type"] == "over_ceiling" and i["stated_grams"] == 200.0 for i in r["issues"])
    r = rv.verify_recipe(GOOD.replace("100 g", "2 medium"), ALLOWED)
    assert any(i["type"] == "unit_not_grams" for i in r["issues"])
    r = rv.verify_recipe(GOOD.replace("- Water", "- Potato (Aloo): 20 g\n- Water"), ALLOWED)
    assert any(i["type"] == "not_offered_ingredient" for i in r["issues"])
    r = rv.verify_recipe(GOOD.replace("- Water", "- Dragonfruit: 20 g\n- Water"), ALLOWED)
    assert any(i["type"] == "unknown_ingredient" for i in r["issues"])


def test_short_alias_and_bold_markup_accepted():
    t = GOOD.replace("Green gram dal (Moong dal)", "**Green gram dal (Moong dal)**")
    assert rv.verify_recipe(t, ALLOWED)["ok"]
    t = GOOD.replace("- Water", "- Paneer: 20 g\n- Water")
    assert rv.verify_recipe(t, ALLOWED)["ok"]


def test_missing_section_and_unparsed_line_fail():
    assert not rv.verify_recipe("Just cook rice.", ALLOWED)["ok"]
    t = GOOD.replace("- Water: 400 ml", "Some free text line")
    assert any(i["type"] == "unparsed_line" for i in rv.verify_recipe(t, ALLOWED)["issues"])


def test_salt_rejected_when_restricted():
    t = GOOD.replace("- Water", "- Salt: 2 g\n- Water")
    assert rv.verify_recipe(t, ALLOWED)["ok"]
    assert not rv.verify_recipe(t, ALLOWED, restrict_salt=True)["ok"]


def test_allergen_term_anywhere_in_text_fails():
    t = GOOD.replace("1. Cook.", "1. Cook and finish with ghee.")
    r = rv.verify_recipe(t, ALLOWED, groups=["dairy"])
    assert any(i["type"] == "excluded_term" and i["term"] == "ghee" for i in r["issues"])
    assert rv.verify_recipe(GOOD, ALLOWED, groups=["dairy"])["ok"]
    assert not rv.verify_recipe(GOOD, ALLOWED, terms=["moong"])["ok"]  # custom term


def test_template_recipe_passes_its_own_verifier():
    t = rv.build_template_recipe(ALLOWED)
    assert t and rv.verify_recipe(t, ALLOWED, restrict_salt=True)["ok"]
    assert "Banana" not in t  # zero-ceiling ingredient not used
    assert rv.build_template_recipe([{"ingredient": "X", "max_grams": 3.0}]) is None


def test_exclusion_groups_on_ifct_names():
    cases = {
        ("Paneer (Cottage cheese)", "Milk and Dairy"): "dairy",
        ("Ghee", "Milk and Dairy"): "dairy",
        ("Groundnut (Moongphali/Peanut)", "Nuts and Oilseeds"): "peanut",
        ("Cashewnut (Kaju)", "Nuts and Oilseeds"): "tree_nuts",
        ("Egg, whole, boiled", "Meat and Poultry"): "egg",
        ("Prawn (Jhinga)", "Fish and Seafood"): "shellfish",
        ("Rohu fish", "Fish and Seafood"): "fish",
        ("Wheat flour, atta", "Cereals"): "gluten",
        ("Soybean", "Pulses"): "soy",
        ("Sesame seeds (Til)", "Nuts and Oilseeds"): "sesame",
        ("Chicken, breast", "Meat and Poultry"): "no_meat_fish",
    }
    for (name, cat), gid in cases.items():
        assert allergens.exclusion_reason(name, cat, [gid]), (name, gid)
    # no false positives on look-alikes
    assert not allergens.exclusion_reason("Brinjal (Eggplant)", "Other Vegetables", ["egg"])
    assert not allergens.exclusion_reason("Rice, milled (white)", "Cereals", list(allergens.ALLERGEN_GROUPS))
    assert not allergens.exclusion_reason("Coconut, fresh (Nariyal)", "Nuts and Oilseeds", ["tree_nuts"])
    assert allergens.exclusion_reason("Banana, ripe", "Fruits", [], ["banana"])
    assert allergens.normalize_groups(["dairy", "bogus"]) == ["dairy"]


# ── Recipe-level nutrient totals (Reviewer 2, round 3, comment 2) ──────────────
# Per-100 g values for the ALLOWED ingredients (rounded IFCT-like numbers; the test only
# needs them to be fixed and known).
NUTR = {
    "Rice, milled (white)": {"sodium_mg": 2, "potassium_mg": 110, "protein_g": 7.9,
                             "carbs_g": 78.2, "phosphorus_mg": 96},
    "Green gram dal (Moong dal)": {"sodium_mg": 15, "potassium_mg": 1150, "protein_g": 23.9,
                                   "carbs_g": 52.0, "phosphorus_mg": 405},
    "Paneer (Cottage cheese)": {"sodium_mg": 30, "potassium_mg": 140, "protein_g": 18.9,
                                "carbs_g": 2.4, "phosphorus_mg": 330},
    "Banana, ripe": {"sodium_mg": 1, "potassium_mg": 360, "protein_g": 1.2,
                     "carbs_g": 27.0, "phosphorus_mg": 22},
}
LOOSE = {"sodium_mg": 2000, "potassium_mg": 2000, "protein_g": 50, "carbs_g": 300, "phosphorus_mg": 1000}


def test_totals_are_summed_over_all_ingredients():
    r = rv.verify_recipe(GOOD, ALLOWED, meal_budget=LOOSE, nutrients=NUTR)
    assert r["ok"], r["issues"]
    # 100 g rice + 30 g moong dal
    assert r["totals"]["potassium_mg"] == 110 + 345
    assert r["totals"]["carbs_g"] == round(78.2 + 15.6, 2)


def test_every_ceiling_met_but_recipe_total_over_budget_fails():
    # Each quantity is within its own ceiling, but carbs sum to 93.8 g > 80 g meal budget.
    tight = dict(LOOSE, carbs_g=80)
    r = rv.verify_recipe(GOOD, ALLOWED, meal_budget=tight, nutrients=NUTR)
    assert not any(i["type"] == "over_ceiling" for i in r["issues"])
    over = [i for i in r["issues"] if i["type"] == "recipe_total_over_budget"]
    assert not r["ok"] and [i["nutrient"] for i in over] == ["carbs_g"]
    assert over[0]["top_contributors"][0] == "Rice, milled (white)"
    assert "carbohydrate" in rv.describe_issues(r["issues"])


def test_several_nutrient_budgets_checked_simultaneously():
    tight = dict(LOOSE, carbs_g=80, potassium_mg=300, protein_g=10)
    r = rv.verify_recipe(GOOD, ALLOWED, meal_budget=tight, nutrients=NUTR)
    assert {i["nutrient"] for i in r["issues"] if i["type"] == "recipe_total_over_budget"} == \
        {"carbs_g", "potassium_mg", "protein_g"}


def test_salt_counts_toward_sodium_and_must_be_quantified():
    salted = GOOD.replace("- Water", "- Salt: 2 g\n- Water")
    r = rv.verify_recipe(salted, ALLOWED, meal_budget=dict(LOOSE, sodium_mg=500), nutrients=NUTR)
    assert any(i["type"] == "recipe_total_over_budget" and i["nutrient"] == "sodium_mg"
               for i in r["issues"])  # 2 g salt ~ 775 mg Na
    unq = rv.verify_recipe(GOOD.replace("- Water", "- Salt: to taste\n- Water"), ALLOWED,
                           meal_budget=LOOSE, nutrients=NUTR)
    assert any(i["type"] == "salt_quantity_missing" for i in unq["issues"])


def test_totals_check_off_without_budget_keeps_old_behaviour():
    r = rv.verify_recipe(GOOD, ALLOWED)
    assert r["ok"] and r["totals"] is None


def test_template_scaled_to_fit_budget_and_passes_verifier():
    tight = dict(LOOSE, carbs_g=40, potassium_mg=250)
    t = rv.build_template_recipe(ALLOWED, meal_budget=tight, nutrients=NUTR)
    assert t is not None
    r = rv.verify_recipe(t, ALLOWED, meal_budget=tight, nutrients=NUTR)
    assert r["ok"], r["issues"]
    # and the unscaled template would have failed the same budget
    r0 = rv.verify_recipe(rv.build_template_recipe(ALLOWED), ALLOWED, meal_budget=tight, nutrients=NUTR)
    assert not r0["ok"]


def test_infeasible_budget_returns_no_template():
    # No potassium allowed at all: every permitted ingredient contains potassium.
    t = rv.build_template_recipe(ALLOWED, meal_budget=dict(LOOSE, potassium_mg=0), nutrients=NUTR)
    assert t is None


def test_joint_feasible_ceilings_fit_budget_when_all_used_at_max():
    tight = dict(LOOSE, carbs_g=40, potassium_mg=250)
    joint = rv.joint_feasible_ceilings(ALLOWED[:3], tight, NUTR)
    grams = {a["ingredient"]: a["max_grams"] for a in joint}
    assert all(j["max_grams"] <= a["max_grams"] for j, a in zip(joint, ALLOWED[:3]))
    tot = rv.recipe_totals(grams, NUTR)
    assert all(tot[n] <= tight[n] + 1e-9 for n in tight)
    lines = [f"- {k}: {v:g} g" for k, v in grams.items()]
    text = "# t\n## Ingredients\n" + "\n".join(lines) + "\n## Instructions\n1. Cook.\n"
    assert rv.verify_recipe(text, ALLOWED, meal_budget=tight, nutrients=NUTR)["ok"]


def test_joint_feasible_ceilings_unchanged_when_budget_is_loose():
    joint = rv.joint_feasible_ceilings(ALLOWED[:3], {n: 1e9 for n in LOOSE}, NUTR)
    assert [j["max_grams"] for j in joint] == [a["max_grams"] for a in ALLOWED[:3]]


# ── revision 4 (C3): the whole recipe is checked, not only the ingredient list ─────────────────────

def _types(text, **kw):
    return {i["type"] for i in rv.verify_recipe(text, ALLOWED, **kw)["issues"]}


def test_unlisted_food_mentioned_in_steps_or_serving_suggestion_fails():
    assert "ingredient_not_in_list" in _types(GOOD.replace("1. Cook.", "1. Cook with a diced potato."))
    assert "ingredient_not_in_list" in _types(GOOD.replace("1. Cook.", "1. Cook. Serve with two rotis."))
    assert "ingredient_not_in_list" in _types(GOOD.replace("1. Cook.", "1. Top with crushed mungfali."))


def test_quantity_in_steps_that_contradicts_or_adds_to_the_list_fails():
    t = GOOD.replace("1. Cook.", "1. Cook 110 g rice.")
    assert "steps_quantity_conflict" in _types(t)
    t = GOOD.replace("1. Cook.", "1. Stir in another 20 g of moong dal.")
    r = rv.verify_recipe(t, ALLOWED)
    assert any(i["type"] == "added_in_steps" for i in r["issues"])
    assert any(i["type"] == "over_ceiling" and i["stated_grams"] == 50.0 for i in r["issues"])
    assert "unquantified_addition" in _types(GOOD.replace("1. Cook.", "1. Add more dal if thick."))


def test_quantities_restated_in_steps_and_neutral_items_pass():
    t = GOOD.replace("1. Cook.", "1. Rinse the 100 g of rice and 30 g moong dal. Heat the oil (5 g), add "
                     "1 tsp cumin seeds and a pinch of turmeric, then 400 ml water. Finish with lemon juice.")
    assert rv.verify_recipe(t, ALLOWED)["ok"], rv.verify_recipe(t, ALLOWED)["issues"]


def test_synonyms_and_approximate_markers_resolve():
    t = GOOD.replace("Green gram dal (Moong dal): 30 g", "Moong: ~30 g")
    assert rv.verify_recipe(t, ALLOWED)["ok"], rv.verify_recipe(t, ALLOWED)["issues"]
    t = GOOD.replace("100 g", "about 0.1 kg")
    assert rv.verify_recipe(t, ALLOWED)["ok"]


def test_salt_anywhere_is_caught_for_a_no_salt_patient():
    assert "salt_not_allowed" in _types(GOOD.replace("1. Cook.", "1. Cook and season with salt."),
                                        restrict_salt=True)
    assert "high_sodium_item" in _types(GOOD.replace("1. Cook.", "1. Cook; add a dash of soy sauce."))


def test_excluded_term_negation_is_not_a_violation_but_a_real_mention_is():
    t = GOOD.replace("Simple dish.", "Simple dish, made with no ghee or butter.")
    assert rv.verify_recipe(t, ALLOWED, groups=["dairy"])["ok"]
    t = GOOD.replace("1. Cook.", "1. Cook and finish with a little makhan.")
    assert "excluded_term" in _types(t, groups=["dairy"])
