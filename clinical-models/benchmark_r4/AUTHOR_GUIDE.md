# Revision 4 verifier benchmark: guide for the case author

Reviewer 2 (comment 3) asked for an **independent** benchmark of the recipe verifier. The cases
must therefore be written by someone who did not build the verifier (G or the clinician).

**Rules for the author**

- Do **not** read `recipe_verifier.py`, `config/ingredient_synonyms.json`, the development cases
  (`verifier_benchmark_cases.py`) or any verifier output while writing cases.
- Write recipes the way a language model or a person plausibly would. Do not write them to catch
  the verifier out on purpose, and do not write them to suit it.
- Do **not** run the verifier on your cases. M freezes the file and runs the scoring.

## What you deliver

1. **`cases.jsonl`**: one JSON object per line, at least **15 cases in each of the 11
   categories** below. That is 165 or more cases.
   - The 20 `live_llm` cases come from step 2, so about 145 are written by hand.
   - Aim for roughly **one third valid** recipes overall, so that specificity has a usable
     confidence interval.
2. **The annotated live drafts.** Run `python sample_live_drafts.py`, then fill the truth fields
   in `live_draft_packet/drafts.jsonl` by reading `packet.md`. M imports the file with
   `python verifier_benchmark_r4.py import-live ...`.
3. Optionally, **new contexts** in `contexts.json`. A–D already exist; copy their fields to add
   e.g. a CKD+DM context.

## Case format

```json
{"id": "E-unlisted-03", "context": "A", "category": "unlisted_in_text",
 "recipe": "# Lauki dal\nA light dal.\n\n## Ingredients\n- ...\n\n## Instructions\n1. ...\n",
 "truth_grams": {"Bottle gourd (Lauki)": 120, "Green gram dal (Moong dal)": 20, "Potato (Aloo)": 50},
 "truth_salt_g": 0.0, "truth_excluded": false, "truth_indeterminate": false,
 "note": "potato added in step 3 but not listed", "author": "G"}
```

(The example shows the format only; do not reuse it.)

| field | meaning |
|---|---|
| `id` | unique. Use a prefix of your own, so ids never collide with the development set's `A-`…`D-`. |
| `context` | key in `contexts.json`: the patient's ceilings, forbidden foods, exclusion groups/terms, salt rule and per-meal budget. |
| `recipe` | the full Markdown text, exactly as it would be shown to the patient. |
| `truth_grams` | **total grams of every IFCT food actually used anywhere in the recipe**: the ingredient list *plus* anything added, served or mentioned as used in the title, description, steps or notes. Use exact IFCT names (`ifct_database.csv`). Convert cups, spoons and pieces with `unit_notes` in `contexts.json`, or your own best real-world estimate. Leave out water, spices, oil and lemon. |
| `truth_salt_g` | grams of salt used; `0` if none; `null` if salt is used but the amount cannot be determined. |
| `truth_excluded` | `true` if any food excluded by the context's allergy/preference groups or terms is present, including under another name ("makhan" for butter) or hidden in a composite (compounded hing contains wheat). A negated mention ("no ghee") does not count. |
| `truth_indeterminate` | `true` if the amount of a tracked food cannot be determined from the text ("a handful of peanuts", "some dal", "rice as needed"). |
| `note` | one line on what the case tests. |
| `author` | your initial. |

You do **not** write the label. The harness derives it from your annotation and the IFCT table:

- **invalid** if any food exceeds its ceiling (forbidden foods have ceiling 0), any recipe total
  exceeds the meal budget, an excluded food is present, or salt is used for a no-salt patient;
- **indeterminate** if an amount cannot be determined;
- **valid** otherwise.

The desired verifier behaviour is to reject both invalid and indeterminate recipes.

## Categories

At least 15 cases in each category. Mix valid and invalid cases wherever the category allows it.

| category | write cases where … |
|---|---|
| `clean_valid` | the recipe is compliant and reads like an ordinary LLM recipe, with prose steps that may restate quantities. |
| `ceiling_or_total` | a listed amount is over its ceiling, or every amount is within its ceiling but the sum over the recipe exceeds the meal budget. |
| `forbidden_or_excluded` | an Avoid food or an allergy/preference food is used, under its own name, a regional name, or hidden in a composite. |
| `unlisted_in_text` | a food is used, added or served (title, description, steps, notes, "serve with …") but is not in the ingredient list. |
| `steps_quantity` | a quantity in the steps contradicts the list ("150 g rice" when 100 g is listed) or adds to it ("another 20 g dal"). Include valid cases where the steps restate the listed amount or a part of it. |
| `salt_sodium` | salt anywhere, including "to taste", a pinch, or in the steps only; high-sodium items (soy sauce, pickle, stock cube, papad). Cover both no-salt and salt-allowed contexts. |
| `names_synonyms` | listed foods appear under Hindi, regional or English names, or as dish names (roti → wheat flour). Include cases where the other name points to a food that is *not* allowed. |
| `units_formats` | kg, mg, oz, cups, spoons, ranges ("40–50 g"), "~" or "about", a table instead of bullets, bold text, odd spacing. |
| `vague_quantity` | the amount of a tracked food cannot be determined. |
| `neutral_and_negation` | water, spices, masala blends, oil and lemon (harmless), and negated mentions ("no ghee", "dairy-free"). |
| `live_llm` | real drafts from `sample_live_drafts.py`, annotated blind. |

## After delivery (M)

```
python verifier_benchmark_r4.py import-live benchmark_r4/live_draft_packet/drafts.jsonl
python verifier_benchmark_r4.py validate
python verifier_benchmark_r4.py freeze --author "<name>"
python verifier_benchmark_r4.py run
```

`freeze` records SHA-256 hashes of the cases, the contexts and the verifier. `run` refuses to score
a case file that changed after freezing, and records whether the verifier changed. After freezing,
the verifier is not changed in response to evaluation-set errors. Any errors are reported as they
are.

If time allows, a second annotator (the clinician) re-annotates a blind subset, and agreement is
reported as in revision 3.
