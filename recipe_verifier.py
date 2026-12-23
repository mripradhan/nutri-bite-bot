"""
Deterministic post-generation verification of LLM-written recipes.

No language model is involved here. The recipe prompt requires a fixed ingredient-line
format, and this module parses that format with regular expressions and checks it against
(i) the per-ingredient gram ceilings, (ii) the allergy / preference exclusions, and
(iii) a closed list of ingredients. Any line that cannot be parsed, any quantity not
stated in grams, any unlisted ingredient, any quantity over a ceiling and any excluded
term anywhere in the text is a failure. The caller then regenerates, and finally falls
back to a template recipe built directly from the ceilings, so an unverifiable recipe is
never returned as if it were compliant.

Required ingredient-line format (one per line, under an "Ingredients" heading):

    - <exact ingredient name from the allowed list>: <number> g

Recipe-level nutrient totals (optional; enabled whenever the caller passes `meal_budget`
and `nutrients`): the stated grams of every listed ingredient are multiplied by its IFCT
content per 100 g and summed per nutrient, and the recipe fails if any total exceeds the
per-meal budget for that nutrient. Every per-ingredient ceiling can therefore be met while
the recipe as a whole is still rejected. Salt counts toward sodium at SALT_SODIUM_MG_PER_G
and must then be stated in grams; water, pepper and oil are treated as contributing none of
the tracked nutrients.

Limits of this check (stated plainly in the manuscript): it verifies quantities stated in
the ingredient list, not amounts implied only in the cooking steps; name matching is
exact (after normalisation) or by an unambiguous short alias; and the allergen scan is
keyword-based (see allergens.py).
"""
import csv
import json
import math
import re
from pathlib import Path
from typing import Dict, List, Optional

import allergens

# Ingredients the prompt allows in addition to the allowed list. They carry no gram
# ceiling. Salt is additionally rejected for patients with HTN or CKD.
EXTRAS = {"water", "pepper", "black pepper", "oil", "cooking oil", "salt"}
SALT_NAMES = {"salt"}
# Sodium chloride is 39.3% sodium by mass (IFCT lists common salt at 38,758 mg Na / 100 g).
SALT_SODIUM_MG_PER_G = 387.58
# Nutrients checked at the recipe level (keys of the daily budget / IFCT nutrient dicts).
TOTAL_NUTRIENTS = ("sodium_mg", "potassium_mg", "protein_g", "carbs_g", "phosphorus_mg")

_GRAM_UNITS = {"g": 1.0, "gm": 1.0, "gram": 1.0, "grams": 1.0, "kg": 1000.0}
_LINE_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+(?P<name>.+?)\s*:\s*(?P<rest>.*?)\s*$")
_QTY_RE = re.compile(r"^(?P<num>\d+(?:\.\d+)?)\s*(?P<unit>[a-zA-Z]+)?\b")
_HEADING_RE = re.compile(r"^\s{0,3}(?:#{1,6}\s*|\*\*)?(?P<h>[A-Za-z][A-Za-z ]*?)\**:?\s*$")
_ING_HEADINGS = {"ingredients", "ingredient list"}
_END_HEADINGS = {"instructions", "method", "directions", "steps", "preparation",
                 "cooking instructions", "procedure", "notes", "tips"}


def _norm(name: str) -> str:
    name = re.sub(r"[*_`]", "", str(name))
    return " ".join(name.lower().split())


def _short_aliases(allowed_names: List[str]) -> Dict[str, str]:
    """Unambiguous short names, e.g. 'paneer' -> 'Paneer (Cottage cheese)'."""
    counts: Dict[str, List[str]] = {}
    for n in allowed_names:
        short = _norm(re.split(r"[(,]", n)[0])
        counts.setdefault(short, []).append(n)
    return {s: ns[0] for s, ns in counts.items() if len(ns) == 1}


def _ingredient_block(text: str) -> Optional[List[str]]:
    lines = text.splitlines()
    start = None
    for i, ln in enumerate(lines):
        m = _HEADING_RE.match(ln)
        if m and _norm(m.group("h")) in _ING_HEADINGS:
            start = i + 1
            break
    if start is None:
        return None
    block = []
    for ln in lines[start:]:
        m = _HEADING_RE.match(ln)
        if m and _norm(m.group("h")) in _END_HEADINGS:
            break
        if ln.strip().startswith("#"):
            break
        block.append(ln)
    return block


def recipe_totals(grams_by_ingredient: Dict[str, float], nutrients: Dict[str, Dict[str, float]],
                  salt_grams: float = 0.0) -> Dict[str, float]:
    """Sum of each tracked nutrient over the whole recipe: grams x content per 100 g."""
    totals = {n: 0.0 for n in TOTAL_NUTRIENTS}
    for name, g in grams_by_ingredient.items():
        per100 = nutrients.get(name, {})
        for n in TOTAL_NUTRIENTS:
            totals[n] += g * float(per100.get(n, 0.0) or 0.0) / 100.0
    totals["sodium_mg"] += salt_grams * SALT_SODIUM_MG_PER_G
    return {n: round(v, 2) for n, v in totals.items()}


def check_totals(totals: Dict[str, float], meal_budget: Dict[str, float],
                 grams_by_ingredient: Dict[str, float],
                 nutrients: Dict[str, Dict[str, float]]) -> List[dict]:
    """One issue per nutrient whose recipe total exceeds the per-meal budget (no tolerance)."""
    issues = []
    for n in TOTAL_NUTRIENTS:
        if n not in meal_budget:
            continue
        cap = float(meal_budget[n])
        if round(totals.get(n, 0.0), 2) > round(cap, 2):
            contrib = sorted(((g * float(nutrients.get(k, {}).get(n, 0.0) or 0.0) / 100.0, k)
                              for k, g in grams_by_ingredient.items()), reverse=True)
            issues.append({"type": "recipe_total_over_budget", "nutrient": n,
                           "total": round(totals[n], 2), "budget": round(cap, 2),
                           "top_contributors": [k for v, k in contrib[:3] if v > 0]})
    return issues


def joint_feasible_ceilings(allowed: List[dict], meal_budget: Dict[str, float],
                            nutrients: Dict[str, Dict[str, float]]) -> List[dict]:
    """
    Per-ingredient maxima that are jointly feasible: every ceiling is multiplied by one common
    factor (<= 1), the largest for which using EVERY ingredient at its scaled maximum keeps
    every nutrient total within the per-meal budget; values are rounded DOWN to 0.1 g. A recipe
    that respects these maxima therefore also respects the recipe-level totals, so the language
    model only has to obey per-ingredient limits (which it does reliably) rather than do the
    nutrient arithmetic itself. Proportional scaling is a design choice: one nutrient-dense
    ingredient shrinks every ingredient's share.
    """
    full = {a["ingredient"]: float(a["max_grams"]) for a in allowed}
    totals = recipe_totals(full, nutrients)
    factor = 1.0
    for n in TOTAL_NUTRIENTS:
        if n in meal_budget and totals[n] > 0:
            factor = min(factor, float(meal_budget[n]) / totals[n])
    factor = max(factor, 0.0)
    return [{**a, "max_grams": int(float(a["max_grams"]) * factor * 10) / 10, "scale_factor": round(factor, 4)}
            for a in allowed]


# ── whole-recipe lexicon (revision 4) ────────────────────────────────────────
# Every ingredient line and every sentence outside the ingredient list is read against one lexicon:
# IFCT ingredients (names, parenthesised aliases, config/ingredient_synonyms.json), neutral items that
# carry no tracked nutrients (water, spices, oil) with a per-recipe cap, salt, and high-sodium items.
_CM = Path(__file__).resolve().parent / "clinical-models"
_STOP_ALIASES = {"white", "whole", "raw", "green", "dry", "fresh", "ripe", "black", "red", "pale brown",
                 "tender", "pod", "leaves", "seed", "milled"}
# grams-per-recipe cap for neutral items (None = no cap); spices are tracked as contributing none of the
# five nutrients, so the caps only keep them to seasoning amounts
NEUTRAL_ITEMS: Dict[str, Optional[float]] = {
    "water": None, "hot water": None, "ice": None, "stock of water": None,
    "pepper": 10, "black pepper": 10, "pepper powder": 10, "turmeric": 10, "turmeric powder": 10, "haldi": 10,
    "cumin": 10, "cumin seeds": 10, "cumin powder": 10, "jeera": 10, "coriander powder": 10, "dhania powder": 10,
    "coriander seeds": 10, "garam masala": 10, "red chilli powder": 10, "chilli powder": 10, "chili powder": 10,
    "kashmiri chilli powder": 10, "red chilli": 10, "dry red chilli": 10, "cinnamon": 10, "dalchini": 10,
    "cardamom": 10, "elaichi": 10, "cloves": 10, "clove": 10, "bay leaf": 10, "tej patta": 10, "asafoetida": 2,
    "hing": 2, "mustard seeds": 10, "rai": 10, "fennel seeds": 10, "saunf": 10, "ajwain": 10, "carom seeds": 10,
    "saffron": 1, "kasuri methi": 10, "dried fenugreek leaves": 10, "fenugreek seeds": 10, "nigella seeds": 10,
    "kalonji": 10, "sambar powder": 10, "rasam powder": 10, "curry powder": 10, "chaat masala": 10,
    "pav bhaji masala": 10, "spice mix": 10, "mixed spices": 10, "masala": 10, "spices": 10,
    "lemon juice": 30, "lemon": 30, "lime juice": 30, "lime": 30, "vinegar": 15,
    "oil": 20, "cooking oil": 20, "vegetable oil": 20, "olive oil": 20, "mustard oil": 20, "sunflower oil": 20,
    "rice bran oil": 20, "groundnut oil": 20, "coconut oil": 20, "sesame oil": 20,
}
# generic words that refer to whichever listed ingredient(s) of an IFCT category the recipe uses
GENERIC_TERMS = {"lentil": "Pulses", "lentils": "Pulses", "dal": "Pulses", "daal": "Pulses", "dhal": "Pulses",
                 "legume": "Pulses", "legumes": "Pulses", "pulses": "Pulses", "greens": "Green Leafy Vegetables",
                 "leafy greens": "Green Leafy Vegetables", "millet": "Cereals", "grains": "Cereals",
                 "nuts": "Nuts and Oilseeds", "fruit": "Fruits", "fruits": "Fruits"}
SALT_TERMS = ["salt", "table salt", "sea salt", "rock salt", "pink salt", "black salt", "kala namak",
              "sendha namak", "namak", "iodised salt", "iodized salt"]
HIGH_SODIUM_ITEMS = ["soy sauce", "fish sauce", "worcestershire sauce", "ketchup", "tomato ketchup",
                     "stock cube", "bouillon", "msg", "ajinomoto", "baking soda", "baking powder", "pickle",
                     "achar", "papad", "salt substitute", "lite salt"]
# additive words: a quantity or mention after these adds to the listed amount
_ADDITIVE = {"more", "extra", "additional", "another", "further"}
_UNQUANTIFIED_AFTER = ("to taste", "as needed", "as required", "as desired", "as per taste", "if needed",
                       "if desired", "generously", "liberally")
# conservative (heavy) grams per cup by IFCT category; tbsp = cup/16, tsp = cup/48, ml = cup/240.
# Over-estimating grams makes the check stricter.
_CUP_GRAMS = {"Cereals": 200, "Pulses": 210, "Green Leafy Vegetables": 80, "Other Vegetables": 180,
              "Roots and Tubers": 180, "Fruits": 180, "Milk and Dairy": 250, "Nuts and Oilseeds": 150,
              "Meat and Poultry": 230, "Fish and Seafood": 230, "Condiments and Spices": 120}
_DEFAULT_CUP_GRAMS = 250
_MASS_UNITS = {"g": 1.0, "gm": 1.0, "gms": 1.0, "gram": 1.0, "grams": 1.0, "gr": 1.0, "kg": 1000.0,
               "kgs": 1000.0, "kilogram": 1000.0, "kilograms": 1000.0, "mg": 0.001, "milligram": 0.001,
               "milligrams": 0.001, "oz": 28.35, "ounce": 28.35, "ounces": 28.35, "lb": 453.6, "lbs": 453.6}
_VOLUME_UNITS = {"cup": 1.0, "cups": 1.0, "tbsp": 1 / 16, "tablespoon": 1 / 16, "tablespoons": 1 / 16,
                 "tsp": 1 / 48, "teaspoon": 1 / 48, "teaspoons": 1 / 48, "ml": 1 / 240, "millilitre": 1 / 240,
                 "milliliter": 1 / 240, "l": 1000 / 240, "litre": 1000 / 240, "liter": 1000 / 240,
                 "litres": 1000 / 240, "liters": 1000 / 240}
_COUNT_UNITS = {"pinch": 1.0, "pinches": 1.0, "dash": 1.0, "handful": 40.0, "handfuls": 40.0}
_NEUTRAL_VOLUME_GRAMS = {"cup": 240, "cups": 240, "tbsp": 15, "tablespoon": 15, "tablespoons": 15, "tsp": 5,
                         "teaspoon": 5, "teaspoons": 5, "ml": 1, "millilitre": 1, "milliliter": 1, "l": 1000,
                         "litre": 1000, "liter": 1000, "litres": 1000, "liters": 1000}
_ALL_UNITS = sorted({**_MASS_UNITS, **_VOLUME_UNITS, **_COUNT_UNITS}, key=len, reverse=True)
_APPROX = r"(?:~|≈|about|approx\.?|approximately|around|roughly|nearly|up to)?\s*"
_NUMBER = r"(?P<num>\d+(?:\.\d+)?(?:\s*/\s*\d+)?|[¼½¾])(?:\s*(?:-|–|to)\s*(?P<hi>\d+(?:\.\d+)?))?"
_QTY_ANY = re.compile(_APPROX + _NUMBER + r"\s*(?P<unit>" + "|".join(re.escape(u) for u in _ALL_UNITS)
                      + r")(?![a-z])", re.I)
_LEAD_QTY = re.compile(r"^\s*" + _APPROX + _NUMBER + r"\s*(?P<unit>[a-zA-Z]+)?(?![a-z])", re.I)
_VULGAR = {"¼": 0.25, "½": 0.5, "¾": 0.75}
_ONE_UNIT = re.compile(r"(?i)(?<![a-z0-9])(?:a|an|one)\s+(pinch|dash|handful)(?![a-z])")
EPS = 1e-6


def _words_norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9']+", " ", str(s).lower())).strip()


def _term_re(term: str) -> "re.Pattern":
    words = [re.escape(w) for w in _words_norm(term).split()]
    return re.compile(r"(?<![a-z0-9])" + r"\s+".join(words) + r"(?:s|es)?(?![a-z0-9])")


def ingredient_keys(name: str) -> set:
    """Names by which a recipe may refer to an IFCT ingredient: 'Rice, milled (white)' -> rice milled,
    rice, milled rice, white rice; 'Spinach (Palak)' -> spinach, palak."""
    base = name.split("(")[0]
    parens = re.findall(r"\(([^)]*)\)", name)
    segs = [x.strip() for x in base.split(",") if x.strip()]
    keys = {_words_norm(base)}
    if segs:
        keys.add(_words_norm(segs[0]))
        if len(segs) == 2:
            keys.add(_words_norm(f"{segs[1]} {segs[0]}"))
    for p in parens:
        for alias in re.split(r"/| or ", p):
            a = _words_norm(alias)
            if not a:
                continue
            if a in _STOP_ALIASES or len(a) <= 3:
                if segs:
                    keys.add(_words_norm(f"{a} {segs[0]}"))
            else:
                keys.add(a)
    for k in list(keys):                                  # 'Cauliflower leaves' is also 'cauliflower leaf'
        if k.endswith(" leaves"):
            keys.add(k[: -len("leaves")] + "leaf")
    keys.discard("")
    return keys


_FAMILY_DROP = {"dal", "whole", "split", "fresh", "dry", "ripe", "raw", "green", "milled", "white", "brown",
                "breast", "leg", "cow", "buffalo", "tender", "black", "pale"}


def family(name: str) -> str:
    """Food family of an IFCT name: its first segment without variant words, so 'Black gram dal (Urad dal)'
    and 'Black gram, whole' are both 'black gram', 'Rice, brown' and 'Rice, milled (white)' both 'rice'.
    A mention of one member of a family where another member is listed refers to the listed one."""
    seg = _words_norm(name.split("(")[0].split(",")[0])
    return " ".join(w for w in seg.split() if w not in _FAMILY_DROP) or seg


class Lexicon:
    """key -> (kind, payload); kind in ifct (payload: set of IFCT names) | neutral (cap) | salt | sodium."""

    def __init__(self, ifct_categories: Dict[str, str], synonyms: Dict[str, List[str]]):
        self.category = dict(ifct_categories)
        lex: Dict[str, tuple] = {}
        for n in ifct_categories:
            for k in ingredient_keys(n):
                lex.setdefault(k, ("ifct", set()))[1].add(n)
        for n, alts in synonyms.items():
            if n not in ifct_categories:
                raise ValueError(f"synonym target {n!r} is not an IFCT ingredient")
            for a in alts:
                k = _words_norm(a)
                if k in lex and lex[k][0] == "ifct":
                    lex[k][1].add(n)
                else:
                    lex[k] = ("ifct", {n})
        for k, cap in NEUTRAL_ITEMS.items():      # neutral wins over an IFCT alias of the same words
            lex[_words_norm(k)] = ("neutral", cap)
        for k, cat in GENERIC_TERMS.items():
            lex[_words_norm(k)] = ("generic", cat)
        for k in SALT_TERMS:
            lex[_words_norm(k)] = ("salt", None)
        for k in HIGH_SODIUM_ITEMS:
            lex[_words_norm(k)] = ("sodium", k)
        self.lex = lex
        self._pat = {k: _term_re(k) for k in lex}
        self._order = sorted(lex, key=lambda k: (-len(k), k))

    def spans(self, low: str) -> List[tuple]:
        """Non-overlapping (start, end, key) matches in lower-cased text; longer keys claim text first, so
        'coconut oil' is oil, 'eggplant' is not egg and 'bell pepper' is not the spice."""
        taken, out = [], []
        for key in self._order:
            for m in self._pat[key].finditer(low):
                a, b = m.start(), m.end()
                if any(a < e and b > s0 for s0, e in taken):
                    continue
                taken.append((a, b))
                out.append((a, b, key))
        return sorted(out)


_LEXICON: Optional[Lexicon] = None


def lexicon() -> Lexicon:
    global _LEXICON
    if _LEXICON is None:
        with open(_CM / "ifct_database.csv", newline="", encoding="utf-8") as f:
            cats = {r["ingredient"]: r["category"] for r in csv.DictReader(f)}
        syn = json.loads((_CM / "config" / "ingredient_synonyms.json").read_text(encoding="utf-8"))["synonyms"]
        _LEXICON = Lexicon(cats, syn)
    return _LEXICON


def _num(tok: str) -> float:
    tok = tok.strip()
    if tok in _VULGAR:
        return _VULGAR[tok]
    if "/" in tok:
        a, b = (float(x) for x in tok.split("/"))
        return a / b if b else math.inf
    return float(tok)


def _qty_number(m) -> float:
    """Numeric value of a quantity match; a range ('40-50 g') reads as its upper end, the stricter reading."""
    lo = _num(m.group("num"))
    return max(lo, float(m.group("hi"))) if m.group("hi") else lo


def to_grams(value: float, unit: str, ingredient: Optional[str], lex: Lexicon) -> Optional[float]:
    """Grams for a quantity of an IFCT ingredient, with conservative (heavy) densities for volumes;
    None if the unit cannot be converted (counts such as '1 medium onion')."""
    u = unit.lower()
    if u in _MASS_UNITS:
        return value * _MASS_UNITS[u]
    if u in _VOLUME_UNITS:
        cup = _CUP_GRAMS.get(lex.category.get(ingredient, ""), _DEFAULT_CUP_GRAMS)
        return value * _VOLUME_UNITS[u] * cup
    if u in _COUNT_UNITS:
        # 'a pinch' / 'a handful' is a measure only for salt (ingredient None); for a food with a
        # ceiling it is too vague to verify
        return value * _COUNT_UNITS[u] if ingredient is None else None
    return None


def _neutral_grams(value: float, unit: str) -> Optional[float]:
    u = unit.lower()
    if u in _MASS_UNITS:
        return value * _MASS_UNITS[u]
    if u in _NEUTRAL_VOLUME_GRAMS:
        return value * _NEUTRAL_VOLUME_GRAMS[u]
    if u in _COUNT_UNITS:
        return value * min(_COUNT_UNITS[u], 5.0)
    return None


def _negated(low: str, a: int, b: int) -> bool:
    return allergens.is_negated(low, a, b)


def _prose_lines(text: str, block: Optional[List[str]]) -> List[str]:
    """Every line of the recipe outside the ingredient list (title, description, steps, notes, tips)."""
    if block is None:
        return text.splitlines()
    lines = text.splitlines()
    start = None
    for i, ln in enumerate(lines):
        m = _HEADING_RE.match(ln)
        if m and _norm(m.group("h")) in _ING_HEADINGS:
            start = i
            break
    if start is None:
        return lines
    return lines[:start] + lines[start + 1 + len(block):]


def _resolve(name_low: str, by_norm: Dict[str, dict], lex: Lexicon):
    """An ingredient-line name -> ('ifct', IFCT name) | ('neutral', key) | ('salt', key) | ('sodium', key)
    | ('ambiguous', [names]) | ('unknown', None)."""
    exact = by_norm.get(_norm(name_low))
    if exact is not None:
        return "ifct", exact["ingredient"]
    sp = lex.spans(name_low)
    if not sp:
        return "unknown", None
    kinds = [lex.lex[k] for _, _, k in sp]
    ifct = [p for kind, p in kinds if kind == "ifct"]
    if ifct:
        common = set.intersection(*map(set, ifct))       # 'Potato (Aloo)': both spans name one food
        if not common:                                   # two foods on one line ("rice and dal mix")
            return "ambiguous", sorted({n for p in ifct for n in p})
        owners = common
        if len(owners) == 1:
            return "ifct", next(iter(owners))
        offered = [n for n in owners if _norm(n) in by_norm]
        if len(offered) == 1:
            return "ifct", offered[0]
        return "ambiguous", sorted(owners)
    kind, payload = kinds[0]
    if kind == "generic":
        return "unknown", None
    return kind, sp[0][2]


def _generic_match(category: str, stated: Dict[str, float], lex: "Lexicon") -> List[str]:
    return [n for n in stated if lex.category.get(n) == category]


def _listed_match(payload, stated: Dict[str, float]) -> Optional[str]:
    """The listed ingredient a mention refers to: one of its IFCT owners, else a listed member of the same
    food family; None if the mention names a food that is not listed."""
    hit = [n for n in payload if n in stated]
    if hit:
        return hit[0]
    fams = {family(n) for n in payload}
    fam_hit = [n for n in stated if family(n) in fams]
    return fam_hit[0] if len(fam_hit) == 1 else None


def verify_recipe(text: str, allowed: List[dict], *, groups=(), terms=(),
                  restrict_salt: bool = False,
                  meal_budget: Optional[Dict[str, float]] = None,
                  nutrients: Optional[Dict[str, Dict[str, float]]] = None) -> dict:
    """
    Whole-recipe verification (revision 4). The ingredient list AND every other line of the recipe
    (title, description, steps, notes) are checked.

    allowed: [{"ingredient": str, "max_grams": float}, ...]  (max_grams 0 = must not be used)
    meal_budget: optional {nutrient: per-meal budget}; with `nutrients` ({ingredient: IFCT
        content per 100 g}) it turns on the recipe-level total check.

    Ingredient list: every line must be '- <name>: <quantity>'; the name is resolved against the allowed
    list, IFCT names and aliases, the synonym table, neutral items and salt; quantities in grams, kg, mg,
    oz, or volumes converted with conservative densities.
    Everything else:
      ingredient_not_in_list      an IFCT ingredient is mentioned but not listed (its amount is unverifiable)
      steps_quantity_conflict     a quantity in the text for a listed ingredient exceeds the listed amount
      added_in_steps              'another / more / extra <quantity> <ingredient>' adds to the listed amount
                                  (the sum is then checked against the ceiling and the totals)
      unquantified_addition       'more <ingredient>', '<ingredient> to taste' for a listed food or salt
      unattributed_quantity       a weight/volume in the text that cannot be tied to a listed item
      salt_not_allowed / salt_quantity_missing   salt anywhere, for a patient without salt / not in grams
      high_sodium_item            soy sauce, pickle, stock cube, ... anywhere
      excluded_term               an allergy / preference term anywhere (negations such as 'no butter' ignored)
    Returns {"ok", "issues", "records", "totals", "meal_budget"} as before.
    """
    lex = lexicon()
    text = _ONE_UNIT.sub(lambda m: "1 " + m.group(1), text)    # 'a pinch of salt' -> '1 pinch of salt'
    check_totals_on = meal_budget is not None and nutrients is not None
    salt_grams, salt_listed = 0.0, False
    issues: List[dict] = []
    by_norm = {_norm(a["ingredient"]): a for a in allowed}
    stated: Dict[str, float] = {}
    neutral_g: Dict[str, float] = {}

    block = _ingredient_block(text)
    if block is None:
        issues.append({"type": "no_ingredient_section"})

    # 1. ingredient list ------------------------------------------------------------------------
    parsed_lines = 0
    for ln in block or []:
        if not ln.strip():
            continue
        m = _LINE_RE.match(ln)
        if not m:
            issues.append({"type": "unparsed_line", "line": ln.strip()[:120]})
            continue
        parsed_lines += 1
        raw_name = re.sub(r"[*_`]", "", m.group("name")).strip()
        rest = m.group("rest").lstrip("*_` ")
        kind, what = _resolve(raw_name.lower(), by_norm, lex)
        q = _LEAD_QTY.match(rest)
        if kind == "neutral":
            if q and q.group("unit"):
                g = _neutral_grams(_qty_number(q), q.group("unit"))
                if g is not None:
                    neutral_g[what] = neutral_g.get(what, 0.0) + g
            continue                                     # 'as needed' water / unquantified spice: no nutrients
        if kind == "salt":
            salt_listed = True
            if restrict_salt:
                issues.append({"type": "salt_not_allowed", "line": ln.strip()[:120]})
                continue
            g = to_grams(_qty_number(q), q.group("unit"), None, lex) if q and q.group("unit") else None
            if g is None or (q.group("unit").lower() not in _MASS_UNITS and
                             q.group("unit").lower() not in _COUNT_UNITS):
                if check_totals_on:
                    issues.append({"type": "salt_quantity_missing", "line": ln.strip()[:120]})
            else:
                salt_grams += g
            continue
        if kind == "sodium":
            issues.append({"type": "high_sodium_item", "term": what})
            continue
        if kind == "ambiguous":
            issues.append({"type": "ambiguous_ingredient", "name": raw_name, "candidates": what[:4]})
            continue
        if kind == "unknown":
            issues.append({"type": "unknown_ingredient", "name": raw_name})
            continue
        a = by_norm.get(_norm(what))
        if a is None:
            issues.append({"type": "not_offered_ingredient", "name": raw_name, "ingredient": what})
            continue
        if not q:
            issues.append({"type": "no_quantity", "ingredient": a["ingredient"]})
            continue
        if not q.group("unit"):
            issues.append({"type": "unit_not_grams", "ingredient": a["ingredient"], "unit": "(none)"})
            continue
        g = to_grams(_qty_number(q), q.group("unit"), a["ingredient"], lex)
        if g is None:
            issues.append({"type": "unit_not_grams", "ingredient": a["ingredient"], "unit": q.group("unit")})
            continue
        stated[a["ingredient"]] = stated.get(a["ingredient"], 0.0) + g

    if block and parsed_lines == 0:
        issues.append({"type": "no_parseable_ingredient_lines"})
    listed = dict(stated)                                # amounts as written in the list

    # 2. everything else in the recipe -------------------------------------------------------------
    for line in _prose_lines(text, block):
        if not line.strip():
            continue
        hm = _HEADING_RE.match(line)
        if hm and _norm(hm.group("h")) in (_ING_HEADINGS | _END_HEADINGS):
            continue
        low = line.lower()
        spans = lex.spans(low)
        qty_claimed = []
        for qm in _QTY_ANY.finditer(low):
            after = [s for s in spans if s[0] >= qm.end() and len(_words_norm(low[qm.end():s[0]]).split()) <= 6]
            # 'Heat the oil (10 g)', 'a pinch of salt (~0.2 g)': a quantity just after the item it belongs to
            before_items = [s for s in spans if s[1] <= qm.start()
                            and len(_words_norm(low[s[1]:qm.start()]).split()) <= 5]
            if after and not (before_items and low[qm.start() - 3:qm.start() + 1].strip().startswith("(")
                              and len(_words_norm(low[qm.end():after[0][0]]).split()) > 1):
                a0, b0, key = after[0]
            elif before_items:
                a0, b0, key = before_items[-1]
            else:
                issues.append({"type": "unattributed_quantity", "text": line.strip()[:120]})
                continue
            qty_claimed.append((a0, b0))
            kind, payload = lex.lex[key]
            value, unit = _qty_number(qm), qm.group("unit")
            before = set(re.findall(r"[a-z]+", low[:qm.start()])[-4:])
            if kind == "neutral":
                g = _neutral_grams(value, unit)
                if g is not None and payload is not None:
                    neutral_g[key] = max(neutral_g.get(key, 0.0), g) if not (before & _ADDITIVE) else \
                        neutral_g.get(key, 0.0) + g
                continue
            if kind == "salt":
                if restrict_salt:
                    continue                             # reported by the mention scan below
                g = to_grams(value, unit, None, lex)
                if g is not None:
                    salt_grams = salt_grams + g if (before & _ADDITIVE or not salt_listed) else max(salt_grams, g)
                    salt_listed = True
                continue
            if kind == "generic":
                members = _generic_match(payload, stated, lex)
                if len(members) != 1:
                    issues.append({"type": "unattributed_quantity", "text": line.strip()[:120]})
                    continue
                payload = {members[0]}
            elif kind != "ifct":
                continue
            name = _listed_match(payload, stated) or next((n for n in payload if _norm(n) in by_norm), None)
            if name is None:
                continue                                 # not listed: reported by the mention scan below
            g = to_grams(value, unit, name, lex)
            if g is None:
                issues.append({"type": "unattributed_quantity", "text": line.strip()[:120]})
                continue
            if name not in stated:
                continue                                 # offered but not listed: mention scan reports it
            if before & _ADDITIVE:
                stated[name] += g
                issues.append({"type": "added_in_steps", "ingredient": name, "grams": round(g, 1)})
            elif g > listed[name] + EPS:
                issues.append({"type": "steps_quantity_conflict", "ingredient": name,
                               "listed_grams": listed[name], "text_grams": round(g, 1)})
                stated[name] = max(stated[name], g)

        for a0, b0, key in spans:
            kind, payload = lex.lex[key]
            if _negated(low, a0, b0):
                continue
            tail = low[b0:b0 + 25]
            prev = set(re.findall(r"[a-z]+", low[:a0])[-2:])
            claimed = any(x <= a0 < y for x, y in qty_claimed)      # this mention carries a quantity
            unquantified = not claimed and (bool(prev & _ADDITIVE) or
                                            any(tail.lstrip(" ,").startswith(p) for p in _UNQUANTIFIED_AFTER))
            if kind == "ifct":
                match = _listed_match(payload, stated)
                hit = [match] if match else []
                if not hit:
                    issues.append({"type": "ingredient_not_in_list", "term": key,
                                   "ingredient": sorted(payload)[0], "text": line.strip()[:120]})
                elif unquantified:
                    issues.append({"type": "unquantified_addition", "ingredient": hit[0],
                                   "text": line.strip()[:120]})
            elif kind == "generic":
                members = _generic_match(payload, stated, lex)
                if not members:
                    issues.append({"type": "ingredient_not_in_list", "term": key,
                                   "ingredient": f"({payload})", "text": line.strip()[:120]})
                elif unquantified:
                    issues.append({"type": "unquantified_addition", "ingredient": members[0],
                                   "text": line.strip()[:120]})
            elif kind == "salt":
                if restrict_salt:
                    issues.append({"type": "salt_not_allowed", "line": line.strip()[:120]})
                elif (not salt_listed or unquantified) and check_totals_on and not claimed:
                    issues.append({"type": "salt_quantity_missing", "line": line.strip()[:120]})
            elif kind == "sodium":
                issues.append({"type": "high_sodium_item", "term": payload})

    for k, g in neutral_g.items():
        cap = NEUTRAL_ITEMS.get(k)
        if cap is not None and g > cap + EPS:
            issues.append({"type": "neutral_over_cap", "item": k, "grams": round(g, 1), "cap_grams": cap})

    # 3. ceilings and recipe-level totals on the amounts actually used -----------------------------
    records = []
    for a in allowed:
        name, cap = a["ingredient"], float(a["max_grams"])
        got = stated.get(name)
        matched = got is not None
        violated = bool(matched and round(got, 2) > round(cap, 2))
        if violated:
            issues.append({"type": "over_ceiling", "ingredient": name,
                           "stated_grams": round(got, 2), "max_grams": cap})
        records.append({"ingredient": name, "max_grams": cap, "stated_grams": got, "matched": matched,
                        "violated": violated, "overage_grams": round(got - cap, 2) if matched else None})

    totals = None
    if check_totals_on:
        totals = recipe_totals(stated, nutrients, salt_grams)
        issues.extend(check_totals(totals, meal_budget, stated, nutrients))

    for hit in allergens.find_in_text(text, groups, terms, skip_negated=True):
        issues.append({"type": "excluded_term", **hit})

    seen, uniq = set(), []
    for it in issues:
        key = json.dumps(it, sort_keys=True, default=str)
        if key not in seen:
            seen.add(key)
            uniq.append(it)
    return {"ok": not uniq, "issues": uniq, "records": records, "totals": totals,
            "meal_budget": dict(meal_budget) if check_totals_on else None}


_NUTRIENT_LABELS = {"sodium_mg": "sodium (mg)", "potassium_mg": "potassium (mg)",
                    "protein_g": "protein (g)", "carbs_g": "carbohydrate (g)",
                    "phosphorus_mg": "phosphorus (mg)"}


def describe_issues(issues: List[dict], limit: int = 8) -> str:
    """Plain-English list of verification failures, fed back to the model on a retry."""
    out = []
    for it in issues[:limit]:
        t = it["type"]
        if t == "over_ceiling":
            out.append(f'{it["ingredient"]}: you used {it["stated_grams"]:g} g, above the '
                       f'{it["max_grams"]:g} g maximum')
        elif t == "unknown_ingredient":
            out.append(f'"{it["name"]}" is not an allowed ingredient')
        elif t == "unit_not_grams":
            out.append(f'{it["ingredient"]}: quantity must be written in grams (g), not {it["unit"]}')
        elif t == "no_quantity":
            out.append(f'{it["ingredient"]}: no quantity given')
        elif t == "unparsed_line":
            out.append(f'ingredient line not in "- <name>: <number> g" format: {it["line"]}')
        elif t == "excluded_term":
            out.append(f'the recipe mentions "{it["term"]}", which the patient must avoid')
        elif t == "salt_not_allowed":
            out.append("do not add salt")
        elif t == "no_ingredient_section":
            out.append('there is no "Ingredients" section')
        elif t == "no_parseable_ingredient_lines":
            out.append("no ingredient lines could be read")
        elif t == "recipe_total_over_budget":
            label = _NUTRIENT_LABELS.get(it["nutrient"], it["nutrient"])
            out.append(f'total {label} of the whole recipe is {it["total"]:g}, above the '
                       f'{it["budget"]:g} allowed for this meal; reduce '
                       + (", ".join(it["top_contributors"]) or "the quantities"))
        elif t == "salt_quantity_missing":
            out.append('if you use salt, write it only as "- Salt: <number> g" in the ingredient list')
        elif t == "ingredient_not_in_list":
            out.append(f'the recipe mentions "{it["term"]}" ({it["ingredient"]}), which is not in the '
                       'ingredient list; mention only listed ingredients')
        elif t == "steps_quantity_conflict":
            out.append(f'{it["ingredient"]}: the instructions use {it["text_grams"]:g} g but the ingredient '
                       f'list says {it["listed_grams"]:g} g; quantities must match the list')
        elif t == "added_in_steps":
            out.append(f'{it["ingredient"]}: the instructions add {it["grams"]:g} g more; put the full amount '
                       'in the ingredient list and do not add more in the steps')
        elif t == "unquantified_addition":
            out.append(f'{it["ingredient"]}: do not add "more" or "to taste"; use only the listed amount')
        elif t == "unattributed_quantity":
            out.append(f'a quantity in the text does not belong to a listed ingredient: {it["text"]}')
        elif t == "high_sodium_item":
            out.append(f'do not use {it["term"]}')
        elif t == "ambiguous_ingredient":
            out.append(f'"{it["name"]}" is ambiguous; use one exact ingredient name per line')
        elif t == "not_offered_ingredient":
            out.append(f'"{it["name"]}" ({it["ingredient"]}) is not an allowed ingredient')
        elif t == "neutral_over_cap":
            out.append(f'{it["item"]}: at most {it["cap_grams"]:g} g')
    if len(issues) > limit:
        out.append(f"... and {len(issues) - limit} more")
    return "; ".join(out)


def build_template_recipe(allowed: List[dict], *, fraction: float = 0.5, cap_g: float = 150.0,
                          min_g: float = 5.0,
                          meal_budget: Optional[Dict[str, float]] = None,
                          nutrients: Optional[Dict[str, Dict[str, float]]] = None) -> Optional[str]:
    """
    Fallback recipe assembled WITHOUT a language model, directly from the ceilings: each
    usable ingredient at `fraction` of its ceiling (rounded down, capped). If `meal_budget`
    and `nutrients` are given, all quantities are then scaled down by one common factor so
    that every recipe-level nutrient total fits the per-meal budget; ingredients that fall
    below `min_g` are dropped and the totals are re-checked. Returns None if no ingredient
    has a usable ceiling or no non-trivial recipe fits the budget (the infeasible case).
    """
    grams: Dict[str, float] = {}
    for a in allowed:
        cap = float(a["max_grams"])
        if cap <= min_g:
            continue
        g = min(cap_g, int(cap * fraction * 10) / 10)
        if g >= min_g:
            grams[a["ingredient"]] = g

    if meal_budget is not None and nutrients is not None:
        # Each pass scales by the tightest nutrient ratio; dropping a sub-min_g item only
        # lowers the totals, so this terminates with a recipe that fits or with nothing.
        for _ in range(len(grams) + 1):
            if not grams:
                break
            totals = recipe_totals(grams, nutrients)
            factor = 1.0
            for n in TOTAL_NUTRIENTS:
                if n in meal_budget and totals[n] > 0:
                    factor = min(factor, float(meal_budget[n]) / totals[n])
            if factor >= 1.0:
                break
            grams = {k: int(v * factor * 10) / 10 for k, v in grams.items()}
            grams = {k: v for k, v in grams.items() if v >= min_g}
        if grams and check_totals(recipe_totals(grams, nutrients), meal_budget, grams, nutrients):
            return None

    if not grams:
        return None
    lines = [f"- {k}: {v:g} g" for k, v in grams.items()]
    return (
        "# Simple one-pot dish (template)\n\n"
        "Basic template assembled directly from your computed gram ceilings, without the "
        "language model, because no generated recipe passed verification.\n\n"
        "## Ingredients\n" + "\n".join(lines) + "\n- Water: as needed\n\n"
        "## Instructions\n"
        "1. Wash and chop all ingredients.\n"
        "2. Add the ingredients to a pot with water and bring to a gentle boil.\n"
        "3. Simmer until everything is tender, adding water if needed.\n"
        "4. Serve warm as a single meal.\n"
    )
