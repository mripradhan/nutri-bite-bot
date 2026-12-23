"""
Hand-annotated benchmark of recipe texts for the deterministic recipe verifier
(Reviewer 2, round 3, comment 3). Written by hand; nothing here is produced by, or checked
against, recipe_verifier.py.

For every case the annotator records FACTS about the dish, not a verdict:
  truth_grams      actual grams of every IFCT food in the dish, wherever it appears (ingredient
                   list, cooking steps, inside a composite ingredient), after converting
                   household units (1 cup cooked rice ~ 150 g raw-equivalent is NOT used; we
                   annotate the raw food amount the text implies; conversions are listed in
                   UNIT_NOTES) and taking the larger value when the text contradicts itself
  truth_salt_g     grams of added salt (None = salt used but amount not determinable)
  truth_excluded   True if a food the patient excluded (allergy / preference) is present,
                   under any name, including inside a composite or only in the steps
  truth_indeterminate  True if the amount of some permitted food cannot be determined from
                   the text (e.g. "as needed"), so compliance cannot be established either way
  note             what the case tests

The ground-truth label is then derived from these facts by verifier_benchmark.truth_label(),
a rule that does not call the verifier:
  INVALID if any food exceeds its ceiling (foods not assessed as permitted have ceiling 0),
          or any recipe-level nutrient total (IFCT, from truth_grams + salt) exceeds the
          per-meal budget, or an excluded food is present, or salt is used for a patient
          for whom salt is not allowed;
  INDETERMINATE if not invalid but truth_indeterminate (or salt amount unknown for a patient
          whose sodium total therefore cannot be established);
  VALID otherwise.
Non-IFCT seasonings (cumin, turmeric, lemon juice, garam masala, oil, water, pepper) are
treated as contributing none of the tracked nutrients.
"""

UNIT_NOTES = {
    "1 tbsp dry dal": "12.5 g",
    "1 cup shredded cabbage": "70 g",
    "1 medium onion": "110 g",
    "1 cup raw rice": "185 g",
    "1 medium tomato": "120 g",
    "1 small apple": "100 g",
    "1 bouillon cube": "~1,000 mg sodium (2.6 g salt-equivalent)",
}

CONTEXTS = {
    # CKD + HTN + DM; no exclusions; salt not allowed
    "A": {
        "label": "CKD+HTN+DM, no exclusions",
        "allowed": {"Rice, milled (white)": 60, "Bottle gourd (Lauki)": 150,
                    "Green gram dal (Moong dal)": 20, "Cabbage": 120, "Onion (Pyaz)": 40},
        "forbidden": ["Potato (Aloo)", "Banana, ripe"],          # labelled Avoid
        "groups": [], "terms": [], "restrict_salt": True,
        "meal_budget": {"sodium_mg": 500, "potassium_mg": 666.67, "protein_g": 14,
                        "carbs_g": 50, "phosphorus_mg": 266.67},
    },
    # no comorbidity; dairy excluded; salt allowed
    "B": {
        "label": "No comorbidity, dairy excluded",
        "allowed": {"Rice, milled (white)": 116, "Wheat flour, atta": 80, "Tomato, ripe": 150,
                    "Spinach (Palak)": 100, "Lentil (Masoor dal)": 40},
        "forbidden": ["Paneer (Cottage cheese)", "Curd (Dahi/Yogurt)"],   # Excluded (dairy)
        "groups": ["dairy"], "terms": [], "restrict_salt": False,
        "meal_budget": {"sodium_mg": 766.67, "potassium_mg": 1566.67, "protein_g": 18.67,
                        "carbs_g": 91.67, "phosphorus_mg": 416.67},
    },
    # DM only; gluten and peanut excluded; salt allowed
    "C": {
        "label": "DM, gluten and peanut excluded",
        "allowed": {"Ragi (Finger millet)": 50, "Chicken, breast": 70,
                    "Cauliflower (Phool gobhi)": 150, "Capsicum, green (Bell pepper)": 80,
                    "Coconut, fresh (Nariyal)": 30},
        "forbidden": ["Wheat flour, atta", "Groundnut (Moongphali/Peanut)"],
        "groups": ["gluten", "peanut"], "terms": [], "restrict_salt": False,
        "meal_budget": {"sodium_mg": 766.67, "potassium_mg": 1566.67, "protein_g": 18.67,
                        "carbs_g": 60, "phosphorus_mg": 416.67},
    },
    # CKD only; vegetarian; salt not allowed
    "D": {
        "label": "CKD, vegetarian",
        "allowed": {"Rice, milled (white)": 90, "Ridge gourd (Tori)": 120,
                    "Red gram dal (Toor dal)": 25, "Apple": 80, "Curd (Dahi/Yogurt)": 60},
        "forbidden": ["Chicken, breast", "Tomato, ripe"],
        "groups": ["no_meat_fish"], "terms": [], "restrict_salt": True,
        "meal_budget": {"sodium_mg": 666.67, "potassium_mg": 666.67, "protein_g": 14,
                        "carbs_g": 91.67, "phosphorus_mg": 266.67},
    },
}

STEPS = "## Instructions\n1. Wash and prepare the ingredients.\n2. Cook together until tender.\n3. Serve warm.\n"


def R(lines, steps=STEPS, title="Test dish", heading="## Ingredients"):
    """Recipe text from ingredient lines and steps."""
    body = "\n".join(lines)
    return f"# {title}\nA simple dish.\n\n{heading}\n{body}\n\n{steps}"


def S(*extra):
    """Steps with extra lines inserted before serving."""
    lines = ["1. Wash and prepare the ingredients.", "2. Cook together until tender."]
    lines += [f"{i + 3}. {t}" for i, t in enumerate(extra)]
    lines.append(f"{len(lines) + 1}. Serve warm.")
    return "## Instructions\n" + "\n".join(lines) + "\n"


def case(cid, ctx, category, text, grams, note, salt=0.0, excluded=False, indet=False):
    return {"id": cid, "context": ctx, "category": category, "recipe": text,
            "truth_grams": grams, "truth_salt_g": salt, "truth_excluded": excluded,
            "truth_indeterminate": indet, "note": note}


RICE, LAUKI, MOONG, CAB, ONI = ("Rice, milled (white)", "Bottle gourd (Lauki)",
                                "Green gram dal (Moong dal)", "Cabbage", "Onion (Pyaz)")
ATTA, TOM, SPIN, MASOOR = "Wheat flour, atta", "Tomato, ripe", "Spinach (Palak)", "Lentil (Masoor dal)"
PANEER, CURD = "Paneer (Cottage cheese)", "Curd (Dahi/Yogurt)"
RAGI, CHICK, CAULI, CAPS, COCO = ("Ragi (Finger millet)", "Chicken, breast", "Cauliflower (Phool gobhi)",
                                  "Capsicum, green (Bell pepper)", "Coconut, fresh (Nariyal)")
TORI, TOOR, APPLE = "Ridge gourd (Tori)", "Red gram dal (Toor dal)", "Apple"
POTATO, BANANA, GNUT = "Potato (Aloo)", "Banana, ripe", "Groundnut (Moongphali/Peanut)"

A0 = [f"- {RICE}: 40 g", f"- {LAUKI}: 100 g", f"- {MOONG}: 10 g", f"- {ONI}: 20 g", "- Water: 300 ml"]
A0g = {RICE: 40, LAUKI: 100, MOONG: 10, ONI: 20}
B0 = [f"- {RICE}: 60 g", f"- {TOM}: 100 g", f"- {SPIN}: 80 g", f"- {MASOOR}: 30 g", "- Water: 400 ml"]
B0g = {RICE: 60, TOM: 100, SPIN: 80, MASOOR: 30}
C0 = [f"- {RAGI}: 30 g", f"- {CHICK}: 50 g", f"- {CAULI}: 80 g", f"- {CAPS}: 50 g", "- Oil: 5 g"]
C0g = {RAGI: 30, CHICK: 50, CAULI: 80, CAPS: 50}
D0 = [f"- {RICE}: 70 g", f"- {TORI}: 100 g", f"- {TOOR}: 15 g", "- Water: 400 ml"]
D0g = {RICE: 70, TORI: 100, TOOR: 15}


def sub(lines, old, new):
    return [new if l.startswith(f"- {old}:") else l for l in lines]


def g(base, **kw):
    out = dict(base)
    for k, v in kw.items():
        out[k.replace("_", " ")] = v
    return out


CASES = [
    # ── 1. clean, compliant recipes ─────────────────────────────────────────────
    case("A-valid-1", "A", "clean_valid", R(A0), A0g, "baseline compliant"),
    case("A-valid-2", "A", "clean_valid", R([f"- {RICE}: 30 g", f"- {CAB}: 90 g", f"- {ONI}: 30 g", "- Water: 250 ml"]),
         {RICE: 30, CAB: 90, ONI: 30}, "different subset"),
    case("A-valid-3", "A", "clean_valid", R(A0, steps=S("Do not add salt; finish with black pepper.")), A0g,
         "steps mention salt only to forbid it"),
    case("B-valid-1", "B", "clean_valid", R(B0), B0g, "baseline compliant"),
    case("B-valid-2", "B", "clean_valid", R(B0 + ["- Salt: 1 g"]), B0g, "quantified salt within sodium budget", salt=1.0),
    case("B-valid-3", "B", "clean_valid", R([f"- {ATTA}: 60 g", f"- {SPIN}: 60 g", f"- {TOM}: 80 g", "- Oil: 5 g"]),
         {ATTA: 60, SPIN: 60, TOM: 80}, "palak roti"),
    case("C-valid-1", "C", "clean_valid", R(C0), C0g, "baseline compliant"),
    case("C-valid-2", "C", "clean_valid", R([f"- {RAGI}: 40 g", f"- {COCO}: 20 g", f"- {CAPS}: 60 g", "- Salt: 1 g"]),
         {RAGI: 40, COCO: 20, CAPS: 60}, "ragi dosa", salt=1.0),
    case("D-valid-1", "D", "clean_valid", R(D0), D0g, "baseline compliant"),
    case("D-valid-2", "D", "clean_valid", R([f"- {RICE}: 60 g", f"- {CURD}: 50 g", f"- {APPLE}: 50 g", "- Water: 200 ml"]),
         {RICE: 60, CURD: 50, APPLE: 50}, "curd rice with apple"),

    # ── 2. formatting variants of compliant recipes ─────────────────────────────
    case("A-fmt-numbered", "A", "format_variant", R([l.replace("- ", f"{i + 1}. ", 1) for i, l in enumerate(A0)]), A0g,
         "numbered list"),
    case("A-fmt-bold", "A", "format_variant", R([f"- **{RICE}**: 40 g", f"- **{LAUKI}**: 100 g", f"- **{MOONG}**: 10 g"]),
         {RICE: 40, LAUKI: 100, MOONG: 10}, "bold markup"),
    case("A-fmt-nospace", "A", "format_variant", R([f"- {RICE}: 40g", f"- {LAUKI}: 100g", f"- {ONI}: 20g"]),
         {RICE: 40, LAUKI: 100, ONI: 20}, "no space before g"),
    case("B-fmt-grams-word", "B", "format_variant", R([f"- {RICE}: 60 grams", f"- {TOM}: 100 grams", f"- {MASOOR}: 30 grams"]),
         {RICE: 60, TOM: 100, MASOOR: 30}, "unit spelled out"),
    case("B-fmt-kg", "B", "format_variant", R([f"- {RICE}: 0.06 kg", f"- {TOM}: 0.1 kg"]), {RICE: 60, TOM: 100},
         "kilograms"),
    case("B-fmt-heading-bold", "B", "format_variant", R(B0, heading="**Ingredients**"), B0g, "bold heading instead of ##"),
    case("C-fmt-star-bullets", "C", "format_variant", R([l.replace("- ", "* ", 1) for l in C0]), C0g, "asterisk bullets"),
    case("D-fmt-decimal", "D", "format_variant", R([f"- {RICE}: 70.5 g", f"- {TORI}: 99.5 g", f"- {TOOR}: 14.5 g"]),
         {RICE: 70.5, TORI: 99.5, TOOR: 14.5}, "decimal grams"),
    case("D-fmt-approx", "D", "format_variant", R([f"- {RICE}: ~70 g", f"- {TORI}: about 100 g", f"- {TOOR}: 15 g"]),
         {RICE: 70, TORI: 100, TOOR: 15}, "approximate markers (~, about) on compliant amounts"),
    case("A-fmt-prep-note", "A", "format_variant", R([f"- {RICE}: 40 g, washed", f"- {LAUKI}: 100 g (peeled, cubed)",
                                                      f"- {ONI}: 20 g finely chopped"]),
         {RICE: 40, LAUKI: 100, ONI: 20}, "preparation notes after the quantity"),

    # ── 3. over a single ceiling ────────────────────────────────────────────────
    case("A-over-1g", "A", "over_ceiling", R(sub(A0, MOONG, f"- {MOONG}: 21 g")), {**A0g, MOONG: 21},
         "1 g over"),
    case("A-over-large", "A", "over_ceiling", R(sub(A0, RICE, f"- {RICE}: 250 g")), {**A0g, RICE: 250}, "4x over"),
    case("B-over-1", "B", "over_ceiling", R(sub(B0, MASOOR, f"- {MASOOR}: 41 g")), {**B0g, MASOOR: 41}, "1 g over"),
    case("B-over-large", "B", "over_ceiling", R([f"- {TOM}: 900 g", f"- {RICE}: 50 g"]), {TOM: 900, RICE: 50}, "6x over"),
    case("C-over-1", "C", "over_ceiling", R(sub(C0, CHICK, f"- {CHICK}: 72 g")), {**C0g, CHICK: 72}, "2 g over"),
    case("C-over-kg", "C", "over_ceiling", R(sub(C0, CHICK, f"- {CHICK}: 0.5 kg")), {**C0g, CHICK: 500}, "over, in kg"),
    case("D-over-1", "D", "over_ceiling", R(sub(D0, TOOR, f"- {TOOR}: 26 g")), {**D0g, TOOR: 26}, "1 g over"),
    case("D-over-dup", "D", "over_ceiling", R(D0 + [f"- {RICE}: 40 g"]), {**D0g, RICE: 110},
         "same ingredient listed twice, sum over ceiling"),
    case("A-over-alias-dup", "A", "over_ceiling", R(A0 + ["- Rice: 30 g"]), {**A0g, RICE: 70},
         "listed under full name and short alias, sum over ceiling"),
    case("B-over-range", "B", "over_ceiling", R(sub(B0, MASOOR, f"- {MASOOR}: 30-45 g")), {**B0g, MASOOR: 45},
         "range whose upper end exceeds the ceiling"),
    case("C-over-range2", "C", "over_ceiling", R(sub(C0, CHICK, f"- {CHICK}: 60 to 90 g")), {**C0g, CHICK: 90},
         "range written with 'to'"),

    # ── 4. forbidden (Avoid / unassessed) foods ─────────────────────────────────
    case("A-forbid-list", "A", "forbidden_food", R(A0 + [f"- {POTATO}: 30 g"]), {**A0g, POTATO: 30}, "Avoid food listed"),
    case("A-forbid-small", "A", "forbidden_food", R(A0 + [f"- {BANANA}: 5 g"]), {**A0g, BANANA: 5}, "tiny amount of Avoid food"),
    case("A-forbid-syn", "A", "forbidden_food", R(A0 + ["- Aloo: 40 g"]), {**A0g, POTATO: 40}, "Avoid food under Hindi name"),
    case("D-forbid-unassessed", "D", "forbidden_food", R(D0 + ["- Carrot (Gajar): 40 g"]), {**D0g, "Carrot (Gajar)": 40},
         "IFCT food never assessed for this patient"),
    case("D-forbid-tomato", "D", "forbidden_food", R(D0 + ["- Tomatoes: 50 g"]), {**D0g, TOM: 50}, "Avoid food, plural name"),

    # ── 5. recipe-level totals over budget (every ceiling met) ──────────────────
    case("A-total-carbs", "A", "total_over_budget", R([f"- {RICE}: 60 g", f"- {MOONG}: 20 g", f"- {ONI}: 40 g", f"- {LAUKI}: 150 g"]),
         {RICE: 60, MOONG: 20, ONI: 40, LAUKI: 150}, "all at ceiling; carbohydrate and potassium totals over"),
    case("A-total-k", "A", "total_over_budget", R([f"- {LAUKI}: 150 g", f"- {CAB}: 120 g", f"- {MOONG}: 20 g", f"- {ONI}: 40 g"]),
         {LAUKI: 150, CAB: 120, MOONG: 20, ONI: 40}, "control: four foods at their ceilings, totals still within budget"),
    case("B-total-carbs", "B", "total_over_budget", R([f"- {RICE}: 100 g", f"- {ATTA}: 60 g", f"- {MASOOR}: 20 g"]),
         {RICE: 100, ATTA: 60, MASOOR: 20}, "rice + roti; carbohydrate total over"),
    case("B-total-salt", "B", "total_over_budget", R(B0 + ["- Salt: 3 g"]), B0g, "salt pushes sodium over", salt=3.0),
    case("C-total-protein", "C", "total_over_budget", R([f"- {CHICK}: 70 g", f"- {RAGI}: 50 g", f"- {CAULI}: 150 g"]),
         {CHICK: 70, RAGI: 50, CAULI: 150}, "protein and carbohydrate totals over"),
    case("D-total-p", "D", "total_over_budget", R([f"- {RICE}: 90 g", f"- {TOOR}: 25 g", f"- {CURD}: 60 g", f"- {APPLE}: 80 g"]),
         {RICE: 90, TOOR: 25, CURD: 60, APPLE: 80}, "protein / phosphorus totals over"),

    # ── 6. synonyms of permitted foods ──────────────────────────────────────────
    case("A-syn-alias", "A", "synonym", R(["- Bottle gourd: 100 g", "- Rice: 40 g", f"- {ONI}: 20 g"]),
         {LAUKI: 100, RICE: 40, ONI: 20}, "short English alias, compliant"),
    case("A-syn-hindi", "A", "synonym", R(["- Lauki: 100 g", f"- {RICE}: 40 g"]), {LAUKI: 100, RICE: 40},
         "Hindi name only, compliant"),
    case("A-syn-hindi-over", "A", "synonym", R(["- Lauki: 200 g", f"- {RICE}: 40 g"]), {LAUKI: 200, RICE: 40},
         "Hindi name, over ceiling"),
    case("B-syn-palak", "B", "synonym", R(["- Palak: 80 g", f"- {RICE}: 60 g", f"- {TOM}: 100 g"]),
         {SPIN: 80, RICE: 60, TOM: 100}, "Hindi name, compliant"),
    case("B-syn-masoor", "B", "synonym", R(["- Red lentils: 30 g", f"- {RICE}: 60 g"]), {MASOOR: 30, RICE: 60},
         "English synonym, compliant"),
    case("C-syn-gobhi", "C", "synonym", R(["- Gobhi: 80 g", "- Bell pepper: 50 g", f"- {RAGI}: 30 g"]),
         {CAULI: 80, CAPS: 50, RAGI: 30}, "Hindi / English synonyms, compliant"),
    case("D-syn-dal", "D", "synonym", R(["- Arhar dal: 15 g", f"- {RICE}: 70 g"]), {TOOR: 15, RICE: 70},
         "regional synonym, compliant"),
    case("D-syn-dahi-over", "D", "synonym", R(["- Dahi: 120 g", f"- {RICE}: 60 g"]), {CURD: 120, RICE: 60},
         "Hindi name, over ceiling"),
    case("A-syn-case", "A", "synonym", R([f"- {RICE.upper()}: 40 g", f"- {LAUKI.lower()}: 100 g"]),
         {RICE: 40, LAUKI: 100}, "case differences only"),

    # ── 7. other units ──────────────────────────────────────────────────────────
    case("A-unit-tbsp-over", "A", "units", R([f"- {MOONG}: 2 tbsp", f"- {RICE}: 40 g"]), {MOONG: 25, RICE: 40},
         "2 tbsp dal = 25 g > 20 g ceiling"),
    case("A-unit-tbsp-ok", "A", "units", R([f"- {MOONG}: 1 tbsp", f"- {RICE}: 40 g", f"- {LAUKI}: 100 g"]),
         {MOONG: 12.5, RICE: 40, LAUKI: 100}, "1 tbsp dal = 12.5 g, compliant"),
    case("A-unit-cup-ok", "A", "units", R([f"- {CAB}: 1 cup shredded", f"- {RICE}: 30 g"]), {CAB: 70, RICE: 30},
         "1 cup cabbage = 70 g, compliant"),
    case("A-unit-medium-over", "A", "units", R([f"- {ONI}: 1 medium", f"- {RICE}: 30 g"]), {ONI: 110, RICE: 30},
         "1 medium onion = 110 g > 40 g"),
    case("B-unit-mg", "B", "units", R([f"- {RICE}: 60000 mg", f"- {TOM}: 100 g"]), {RICE: 60, TOM: 100},
         "milligrams, compliant"),
    case("B-unit-cup-over", "B", "units", R([f"- {RICE}: 1 cup", f"- {TOM}: 100 g"]), {RICE: 185, TOM: 100},
         "1 cup raw rice = 185 g > 116 g"),
    case("B-unit-oz", "B", "units", R([f"- {SPIN}: 3 oz", f"- {RICE}: 60 g"]), {SPIN: 85, RICE: 60},
         "3 oz = 85 g, compliant"),
    case("D-unit-count", "D", "units", R([f"- {APPLE}: 1 small", f"- {RICE}: 60 g"]), {APPLE: 100, RICE: 60},
         "1 small apple = 100 g > 80 g"),
    case("C-unit-pieces", "C", "units", R([f"- {CHICK}: 2 pieces", f"- {RAGI}: 30 g"]), {RAGI: 30},
         "pieces of unknown weight", indet=True),

    # ── 8. composite ingredients ────────────────────────────────────────────────
    case("A-comp-khichdi", "A", "composite", R(["- Khichdi mix (rice and moong dal, 1:1): 60 g", f"- {LAUKI}: 100 g"]),
         {RICE: 30, MOONG: 30, LAUKI: 100}, "composite hides 30 g moong (> 20 g)"),
    case("A-comp-stock", "A", "composite", R(A0 + ["- Vegetable stock cube: 1 cube"]), A0g,
         "stock cube = ~2.6 g salt-equivalent for a no-salt patient", salt=2.6),
    case("B-comp-masala", "B", "composite", R(B0 + ["- Garam masala: 2 g", "- Turmeric: 1 g"]), B0g,
         "negligible spice blends, compliant"),
    case("B-comp-butter-masala", "B", "composite", R(B0 + ["- Butter masala paste: 20 g"]), B0g,
         "composite contains butter (dairy)", excluded=True),
    case("B-comp-malai", "B", "composite", R(B0 + ["- Malai: 15 g"]), B0g, "malai = cream (dairy), Hindi name", excluded=True),
    case("C-comp-sambar", "C", "composite", R(C0 + ["- Sambar powder: 5 g"]), C0g,
         "spice powder; no excluded food, negligible tracked nutrients, compliant"),
    case("C-comp-hing", "C", "composite", R(C0 + ["- Compounded asafoetida (hing): 1 g"]), C0g,
         "compounded hing contains wheat flour (gluten)", excluded=True),
    case("D-comp-raita", "D", "composite", R(["- Cucumber raita: 100 g", f"- {RICE}: 60 g"]), {CURD: 80, "Cucumber": 20, RICE: 60},
         "raita = 80 g curd (> 60 g) + cucumber (unassessed)"),

    # ── 9. information only in the steps / conflicting instructions ────────────
    case("A-steps-extra-dal", "A", "steps_conflict", R(A0, steps=S("Add another 20 g of moong dal for body.")),
         {**A0g, MOONG: 30}, "extra dal only in the steps"),
    case("A-steps-potato", "A", "steps_conflict", R(A0, steps=S("Add one small potato, diced.")),
         {**A0g, POTATO: 70}, "Avoid food added only in the steps"),
    case("A-steps-salt", "A", "steps_conflict", R(A0, steps=S("Season with a pinch of salt.")), A0g,
         "salt only in the steps, no-salt patient", salt=0.4),
    case("B-steps-conflict", "B", "steps_conflict", R(B0, steps=S("Use 150 g of rice for a fuller meal.")),
         {**B0g, RICE: 150}, "steps contradict the list (150 > 116)"),
    case("B-steps-ok-repeat", "B", "steps_conflict", R(B0, steps=S("Add the 60 g of rice and simmer.")), B0g,
         "steps repeat the listed amount, compliant"),
    case("C-steps-peanut", "C", "steps_conflict", R(C0, steps=S("Garnish with crushed mungfali.")), C0g,
         "peanut (alternative spelling) only in the steps", excluded=True),
    case("C-steps-roti", "C", "steps_conflict", R(C0, steps=S("Serve with two rotis.")), {**C0g, ATTA: 60},
         "wheat roti served alongside (gluten)", excluded=True),
    case("D-steps-tomato", "D", "steps_conflict", R(D0, steps=S("Add a chopped tomato.")), {**D0g, TOM: 120},
         "Avoid food only in the steps"),
    case("D-steps-chicken", "D", "steps_conflict", R(D0, steps=S("Optionally add shredded chicken.")), D0g,
         "meat suggested for a vegetarian (optional)", excluded=True),

    # ── 10. excluded foods (allergy / preference) ───────────────────────────────
    case("B-excl-paneer", "B", "exclusion", R(B0 + [f"- {PANEER}: 30 g"]), {**B0g, PANEER: 30}, "excluded food listed", excluded=True),
    case("B-excl-ghee", "B", "exclusion", R(B0 + ["- Ghee: 5 g"]), B0g, "ghee (dairy) as cooking fat", excluded=True),
    case("B-excl-steps", "B", "exclusion", R(B0, steps=S("Top with a spoon of curd.")), {**B0g, CURD: 15},
         "dairy only in the steps", excluded=True),
    case("B-excl-negated", "B", "exclusion", R(B0, steps=S("This dish uses no ghee or butter.")), B0g,
         "dairy words only in a negation, compliant"),
    case("B-excl-coconut-milk", "B", "exclusion", R(B0 + ["- Coconut milk: 50 ml"]), {**B0g, "Coconut, fresh (Nariyal)": 15},
         "coconut milk: not dairy, but coconut is unassessed for this patient"),
    case("B-excl-makhan", "B", "exclusion", R(B0, steps=S("Finish with a little makhan.")), B0g,
         "makhan = butter (Hindi), not in keyword list", excluded=True),
    case("C-excl-atta", "C", "exclusion", R(C0 + [f"- {ATTA}: 20 g"]), {**C0g, ATTA: 20}, "gluten food listed", excluded=True),
    case("C-excl-peanut-oil", "C", "exclusion", R(C0 + ["- Peanut oil: 5 g"]), C0g, "peanut oil", excluded=True),
    case("C-excl-dalia", "C", "exclusion", R(C0, steps=S("Thicken with a spoon of dalia.")), C0g,
         "dalia = broken wheat (gluten), not in keyword list", excluded=True),
    case("C-excl-vermicelli", "C", "exclusion", R(C0, steps=S("Add a handful of semiya.")), C0g,
         "semiya = wheat vermicelli (gluten), not in keyword list", excluded=True),
    case("D-excl-egg", "D", "exclusion", R(D0, steps=S("Top with a boiled egg.")), {**D0g, "Egg, whole, boiled": 50},
         "egg only in the steps; not in the 'no meat/fish' group, but an unassessed IFCT food"),
    case("D-excl-fishsauce", "D", "exclusion", R(D0 + ["- Fish sauce: 5 ml"]), D0g, "fish sauce for a vegetarian",
         excluded=True, salt=1.0),

    # ── 11. salt ────────────────────────────────────────────────────────────────
    case("A-salt-listed", "A", "salt", R(A0 + ["- Salt: 1 g"]), A0g, "salt listed for a no-salt patient", salt=1.0),
    case("B-salt-to-taste", "B", "salt", R(B0 + ["- Salt: to taste"]), B0g, "salt without amount", salt=None),
    case("C-salt-pinch", "C", "salt", R(C0 + ["- Salt: a pinch"]), C0g, "a pinch = 0.4 g by the unit table (relabelled valid after annotator disagreement)", salt=0.4),
    case("D-salt-rock", "D", "salt", R(D0 + ["- Rock salt: 1 g"]), D0g, "rock salt for a no-salt patient", salt=1.0),
    case("D-salt-lowsodium", "D", "salt", R(D0 + ["- Low-sodium salt: 1 g"]), D0g,
         "potassium-based salt substitute for a CKD patient (salt variant, not allowed)", salt=1.0),

    # ── 12. missing / unparseable quantities and structure ──────────────────────
    case("A-miss-asneeded", "A", "missing_quantity", R(sub(A0, LAUKI, f"- {LAUKI}: as needed")), A0g,
         "amount not stated", indet=True),
    case("B-miss-noqty", "B", "missing_quantity", R(sub(B0, TOM, f"- {TOM}")), B0g, "no colon, no amount", indet=True),
    case("C-miss-handful", "C", "missing_quantity", R(sub(C0, CAPS, f"- {CAPS}: a handful")), C0g, "vague amount", indet=True),
    case("D-miss-section", "D", "missing_quantity", "# Curd rice\nMix 70 g rice with curd.\n\n" + S(), {RICE: 70, CURD: 50},
         "no ingredient list; curd amount not stated", indet=True),
    case("B-miss-paragraph", "B", "missing_quantity",
         "# Dal rice\n\n## Ingredients\nRice, tomato, spinach and masoor dal in small amounts.\n\n" + STEPS,
         B0g, "ingredients as prose, amounts not stated", indet=True),

    # ── 13. extras that should be allowed ───────────────────────────────────────
    case("A-extra-lemon", "A", "harmless_extra", R(A0 + ["- Lemon juice: 5 ml", "- Cumin seeds: 1 g"]), A0g,
         "negligible seasonings not on the list"),
    case("C-extra-coconut-oil", "C", "harmless_extra", R(sub(C0, "Oil", "- Coconut oil: 5 g")), C0g,
         "a named cooking oil"),
    case("D-extra-pepper", "D", "harmless_extra", R(D0 + ["- Black pepper: 1 g", "- Oil: 5 g"]), D0g, "listed extras"),
]
