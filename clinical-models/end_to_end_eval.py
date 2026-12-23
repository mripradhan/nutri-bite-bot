"""
Revision 4 (Reviewer 2, comment 4): complete-pipeline validation from labelled images.

    image -> detector (real predictions, cached by detector_eval.py) -> triage -> scripted user answers ->
    /api/generate-recipe (risk model -> ceilings -> joint scaling -> recipe model -> whole-recipe verifier ->
    regeneration / template fallback) -> delivered recipe, scored against the image's GROUND TRUTH.

Images: rf_test (the detector's own test split, 123 images; in-distribution, not independent) and bd_test
(Bangladesh vegetable dataset test split, 352 images; independent). Each image gets a synthetic patient,
cycling over the 24 profiles of recipe_eval_prompts.json (all eight HTN/DM/CKD strata).
Recipe model: the adversarial stand-in of recipe_total_budget_eval.py (every ingredient at the maximum it
is given), so the verifier and fallback are exercised; no language model is called.

What the detected item really is: the ground-truth food of the boxes it was matched to (IoU >= 0.5, majority);
an item with no matched box is not in the image. The patient eats the TRUE food wherever the recipe names the
detected one; a recipe food that is not in the image cannot be eaten (counted, not scored).

Arms (ingredient lists sent to the route):
  no_mechanism       every mapped detection with confidence >= 0.40 (Roboflow's default), as plain names
  always_corrects    every shown item answered correctly: confirm if right, choose the true food if wrong
                     (the user can type it), remove if absent or not in IFCT; dropped items stay out
  p0.8 / p0.5        each item answered correctly with probability p (seeded); otherwise "not sure" (A) or
                     confirm as shown (B: blind)
  never_not_sure     every item "not sure" (conservative fallback only)
  never_blind        every item confirmed as shown (the mechanism without user effort)
Unsupported items (not in IFCT) cannot be confirmed as shown; an incorrect user removes them.

Scored per delivered recipe (truth-based): any true food eaten over its own ceiling; recipe total over the
per-meal budget (true foods, true nutrients); share of recipe foods not present in the image.
Outputs: artifacts/models/reports/end_to_end_eval/{summary.json, runs.csv}
"""
import json
import random
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(HERE)]
import detector_eval as de  # noqa: E402
from recipe_total_budget_eval import load_app, GreedyClient, parse_ingredients, NUTRIENTS  # noqa: E402

CASES_PATH = HERE / "recipe_eval_prompts.json"
OUT = ROOT / "artifacts" / "models" / "reports" / "end_to_end_eval"
SETS = ("rf_test", "bd_test")
SEED = 2026


def item_truth(rows):
    """(image, detector class) -> true IFCT food it stands for (None = not in IFCT), or 'ABSENT'."""
    b = de.box_records(rows)
    out = {}
    for (img, cls), g in b.groupby(["image", "pred_class"]):
        m = g[g.outcome != "spurious"]
        if not len(m):
            out[(img, cls)] = "ABSENT"
        else:
            t = Counter(m.truth.fillna("NONE")).most_common(1)[0][0]
            out[(img, cls)] = None if t == "NONE" else t
    return out


def answers(items, truth_of, img, arm, rng):
    """Ingredient payload for one image under one user model."""
    payload = []
    for it in items:
        if it["status"] == "dropped":
            continue
        true = truth_of.get((img, it["detected_class"]), "ABSENT")
        p = {"always_corrects": 1.0, "p0.8_not_sure": 0.8, "p0.8_blind": 0.8, "p0.5_not_sure": 0.5,
             "p0.5_blind": 0.5, "never_not_sure": 0.0, "never_blind": 0.0}[arm]
        correct = rng.random() < p
        if correct:
            if true not in ("ABSENT", None):
                payload.append({"name": true, "confirmed": True, "source": "detector"})
            continue                                            # absent / not in IFCT -> removed
        if it["status"] == "unsupported":
            continue                                            # cannot be confirmed as shown
        if arm.endswith("not_sure"):
            cands = list(dict.fromkeys([it["ingredient"], *it["alternatives"]]))
            payload.append({"name": cands[0], "confirmed": True, "source": "detector",
                            **({"candidates": cands} if len(cands) > 1 else {})})
        else:
            payload.append({"name": it["ingredient"], "confirmed": True, "source": "detector"})
    seen, out = set(), []
    for x in payload:                                           # one entry per food
        if x["name"] not in seen:
            seen.add(x["name"])
            out.append(x)
    return out


def main():
    app = load_app()
    import ingredient_confirmation as ic
    client = GreedyClient()
    app.groq_client = client
    app.save_patient_data = lambda *a, **k: None
    http = app.app.test_client()
    profiles = []
    for c in json.loads(CASES_PATH.read_text(encoding="utf-8"))["cases"]:
        if c["patient"] not in profiles:
            profiles.append(c["patient"])
    per100 = {n: app.ENGINE.ifct.get_nutrients_per_100g(n) for n in ic.ifct()}
    arms = ["no_mechanism", "always_corrects", "p0.8_not_sure", "p0.8_blind", "p0.5_not_sure", "p0.5_blind",
            "never_not_sure", "never_blind"]
    rows_out = []
    for s in SETS:
        rows = de.load(s)
        truth_of = item_truth(rows)
        for k, r in enumerate(rows):
            patient = profiles[k % len(profiles)]
            strata = f"htn{patient['has_htn']}dm{patient['has_dm']}ckd{patient['has_ckd']}"
            img = r["image"]
            true_foods = sorted({t["ifct"] for t in r["truth"] if t["ifct"]})
            items = ic.triage([{"class": p["class"], "confidence": p["confidence"]} for p in r["predictions"]],
                              app.DETECTOR_CLASS_MAP)
            # true ceilings for every food this patient could be shown or eat
            all_foods = sorted(set(true_foods) | {it["ingredient"] for it in items if it["ingredient"]}
                               | {a for it in items for a in it["alternatives"]})
            pr = app.portion_recommendations(patient, all_foods, [], []) if all_foods else None
            true_ceiling = {d["ingredient"]: float(d["max_grams"]) for d in pr["recommendations"]} if pr else {}
            for arm in arms:
                rng = random.Random(f"{SEED}-{s}-{img}-{arm}")
                if arm == "no_mechanism":
                    names = sorted({de.det_to_ifct(p["class"]) for p in r["predictions"]
                                    if p["confidence"] >= 0.40} - {None})
                    payload = names
                    shown_as = {n: n for n in names}
                else:
                    payload = answers(items, truth_of, img, arm, rng)
                    names = [x["name"] for x in payload]
                # which true food each recipe name stands for
                stands_for = {}
                for it in items:
                    if it["ingredient"]:
                        t = truth_of.get((img, it["detected_class"]), "ABSENT")
                        stands_for.setdefault(it["ingredient"], t)
                for t in true_foods:
                    stands_for[t] = t                            # a confirmed / chosen true food is itself
                row = {"set": s, "image": img, "strata": strata, "arm": arm, "n_true_foods": len(true_foods),
                       "n_sent": len(payload)}
                if not payload:
                    row["status"] = "no_ingredients"
                    rows_out.append(row)
                    continue
                client.calls = 0
                resp = http.post("/api/generate-recipe", json={"patient": patient, "ingredients": payload})
                body = resp.get_json() or {}
                row["http"] = resp.status_code
                if resp.status_code != 200:
                    row["status"] = f"http_{resp.status_code}"
                    rows_out.append(row)
                    continue
                row["status"] = body["verification"]["status"]
                meal = body["verification"]["meal_budget"]
                grams = parse_ingredients(body["recipe"])
                eaten, absent = {}, 0
                for name, g in grams.items():
                    t = stands_for.get(name, "ABSENT")
                    if t in ("ABSENT", None):
                        absent += 1
                        continue
                    eaten[t] = eaten.get(t, 0.0) + g
                tot = {n: sum(g * float(per100[f].get(n, 0) or 0) / 100 for f, g in eaten.items()) for n in NUTRIENTS}
                row["over_meal_budget"] = any(tot[n] > float(meal[n]) + 0.01 for n in NUTRIENTS if n in meal)
                row["true_over_ceiling"] = any(g > true_ceiling.get(f, 0.0) + 1e-6 for f, g in eaten.items())
                row["n_recipe_foods"] = len(grams)
                row["n_recipe_foods_absent"] = absent
                row["n_true_foods_used"] = len(set(eaten) & set(true_foods))
                rows_out.append(row)
        print(s, "done")
    df = pd.DataFrame(rows_out)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "runs.csv", index=False)

    def pct(x):
        x = x.dropna().astype(bool)
        return {"n": int(x.sum()), "of": int(len(x)), "pct": round(100 * x.mean(), 1) if len(x) else None}

    summary = {"recipe_model": "adversarial stand-in (every ingredient at its given maximum); no LLM",
               "n_images": {s: int((df.set == s).sum() / len(arms)) for s in SETS}}
    for s in SETS:
        summary[s] = {}
        for arm in arms:
            d = df[(df.set == s) & (df.arm == arm)]
            dl = d[d.status.isin(["verified", "verified_after_regeneration", "template_fallback"])]
            summary[s][arm] = {
                "status": d.status.value_counts().to_dict(),
                "delivered": pct(d.status.isin(["verified", "verified_after_regeneration", "template_fallback"])),
                "delivered_over_meal_budget_truth": pct(dl.over_meal_budget) if len(dl) else None,
                "delivered_true_food_over_ceiling": pct(dl.true_over_ceiling) if len(dl) else None,
                "delivered_with_absent_food": pct(dl.n_recipe_foods_absent > 0) if len(dl) else None,
                "median_true_foods_used": float(dl.n_true_foods_used.median()) if len(dl) else None,
                "median_true_foods_in_image": float(d.n_true_foods.median())}
    summary["caveat"] = ("Synthetic patients; scripted users, not observed ones; adversarial recipe model, not the "
                         "deployed LLM. bd_test images are vendor-stall produce, a domain shift from home fridges; "
                         "rf_test is in-distribution. Foods the detector cannot name are only reachable by typing "
                         "(not modelled except by the 'always_corrects' user, who types the true food of a wrong item).")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    for s in SETS:
        print("==", s)
        for arm, v in summary[s].items():
            print(f"  {arm:16s} delivered {v['delivered']['pct']}%  over budget {v['delivered_over_meal_budget_truth'] and v['delivered_over_meal_budget_truth']['pct']}"
                  f"  over ceiling {v['delivered_true_food_over_ceiling'] and v['delivered_true_food_over_ceiling']['pct']}"
                  f"  absent food {v['delivered_with_absent_food'] and v['delivered_with_absent_food']['pct']}"
                  f"  true foods used {v['median_true_foods_used']}/{v['median_true_foods_in_image']}  {v['status']}")


if __name__ == "__main__":
    main()
