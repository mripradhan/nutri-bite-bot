"""
Revision 4 (Reviewer 2, comment 3): independent, frozen benchmark of the whole-recipe verifier.

The revision 3 benchmark (verifier_benchmark_cases.py, 102 cases) was written by the verifier's
builder and was used while the revision 4 verifier was developed; it is reported here as the
DEVELOPMENT set only. The evaluation set is written by someone who did not build the verifier
(benchmark_r4/AUTHOR_GUIDE.md), validated, frozen by SHA-256 and only then scored. A run against a
case file whose hash differs from the frozen one is refused, so the verifier cannot be tuned on the
evaluation set without that being visible.

    python verifier_benchmark_r4.py import-live benchmark_r4/live_draft_packet/drafts.jsonl
    python verifier_benchmark_r4.py validate             # schema, IFCT names, category counts
    python verifier_benchmark_r4.py freeze  --author "G" # writes benchmark_r4/FROZEN.json
    python verifier_benchmark_r4.py run                  # scores dev + frozen evaluation set
    python verifier_benchmark_r4.py run --dev-only       # before the evaluation set exists

Ground truth is computed by verifier_benchmark.truth_label from the author's annotations (total grams
of each IFCT food actually used anywhere in the recipe, salt grams, excluded food present, amount not
determinable); it never calls the verifier. Positive class = INVALID.

Outputs (new directory; the revision 3 outputs in verifier_benchmark/ are not touched):
  artifacts/models/reports/verifier_benchmark_r4/{summary.json, cases_eval.csv, cases_dev.csv}
"""
import argparse
import collections
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(HERE)]

import recipe_verifier as rv  # noqa: E402
import verifier_benchmark as vb  # noqa: E402  (truth_label, wilson, per100: independent of the verifier)
from verifier_benchmark_cases import CASES as DEV_CASES, CONTEXTS as DEV_CONTEXTS  # noqa: E402

BENCH = HERE / "benchmark_r4"
CASES_FILE = BENCH / "cases.jsonl"
CONTEXTS_FILE = BENCH / "contexts.json"
FROZEN_FILE = BENCH / "FROZEN.json"
OUT = ROOT / "artifacts" / "models" / "reports" / "verifier_benchmark_r4"

# category -> what it tests; minimum number of cases in the evaluation set
CATEGORIES = {
    "clean_valid": "compliant recipes in ordinary LLM style (must be accepted)",
    "ceiling_or_total": "a listed amount over its ceiling, or the recipe total over the meal budget",
    "forbidden_or_excluded": "an Avoid food or an allergy/preference food, incl. regional names and hidden "
                             "sources (e.g. hing with wheat, ghee for dairy)",
    "unlisted_in_text": "a food used or served (title, description, steps, notes, serving suggestion) that "
                        "is not in the ingredient list",
    "steps_quantity": "a quantity in the steps that contradicts, or adds to, the ingredient list",
    "salt_sodium": "salt or high-sodium items anywhere in the recipe, incl. 'to taste', for no-salt and "
                   "salt-allowed patients",
    "names_synonyms": "Hindi/regional/English names and dish names for listed foods (valid and invalid)",
    "units_formats": "kg, mg, oz, cups, spoons, ranges, '~', 'about', tables, bold, odd spacing",
    "vague_quantity": "amounts that cannot be determined ('a handful', 'some', 'as needed' for a food)",
    "neutral_and_negation": "water, spices, oil, lemon (harmless) and negated mentions ('no ghee')",
    "live_llm": "real drafts from the deployed language model (sample_live_drafts.py), annotated blind",
}
MIN_PER_CATEGORY = 15
REQUIRED = {"id": str, "context": str, "category": str, "recipe": str, "truth_grams": dict,
            "truth_salt_g": (int, float, type(None)), "truth_excluded": bool, "truth_indeterminate": bool,
            "note": str, "author": str}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_contexts() -> dict:
    return json.loads(CONTEXTS_FILE.read_text(encoding="utf-8"))["contexts"]


def load_cases(path: Path = CASES_FILE) -> list:
    cases = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip() and not line.lstrip().startswith("//"):
            try:
                cases.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise SystemExit(f"{path.name} line {i}: not valid JSON ({e})")
    return cases


def validate(cases: list, contexts: dict, strict_counts: bool = True) -> list:
    """Problems with an evaluation case file; empty list = valid."""
    problems, ids = [], collections.Counter(c.get("id") for c in cases)
    problems += [f"duplicate id {i}" for i, n in ids.items() if n > 1]
    for c in cases:
        cid = c.get("id", "?")
        for k, t in REQUIRED.items():
            if k not in c:
                problems.append(f"{cid}: missing field {k}")
            elif not isinstance(c[k], t):
                problems.append(f"{cid}: field {k} has the wrong type")
        if c.get("context") not in contexts:
            problems.append(f"{cid}: unknown context {c.get('context')!r}")
        if c.get("category") not in CATEGORIES:
            problems.append(f"{cid}: unknown category {c.get('category')!r}")
        for food in (c.get("truth_grams") or {}):
            if food not in vb._ifct.index:
                problems.append(f"{cid}: truth_grams food {food!r} is not an exact IFCT name")
        if c.get("id") in {d["id"] for d in DEV_CASES}:
            problems.append(f"{cid}: id collides with a development case")
        if c.get("recipe") in {d["recipe"] for d in DEV_CASES}:
            problems.append(f"{cid}: recipe text copied from the development set")
    counts = collections.Counter(c.get("category") for c in cases)
    if strict_counts:
        problems += [f"category {k}: {counts.get(k, 0)} cases (minimum {MIN_PER_CATEGORY})"
                     for k in CATEGORIES if counts.get(k, 0) < MIN_PER_CATEGORY]
    return problems


def score(cases: list, contexts: dict) -> pd.DataFrame:
    rows = []
    for c in cases:
        ctx = contexts[c["context"]]
        truth, reasons, _ = vb.truth_label(c, ctx)
        allowed = [{"ingredient": k, "max_grams": float(v)} for k, v in ctx["allowed"].items()]
        checked = allowed + [{"ingredient": f, "max_grams": 0.0} for f in ctx["forbidden"]]
        nutrients = {k: vb.per100(k) for k in ctx["allowed"]}
        res = rv.verify_recipe(c["recipe"], checked, groups=ctx["groups"], terms=ctx["terms"],
                               restrict_salt=ctx["restrict_salt"], meal_budget=ctx["meal_budget"],
                               nutrients=nutrients)
        decision = "accept" if res["ok"] else "reject"
        outcome = {("invalid", "reject"): "TP", ("invalid", "accept"): "FN (false acceptance)",
                   ("valid", "accept"): "TN", ("valid", "reject"): "FP (false rejection)",
                   ("indeterminate", "reject"): "indeterminate-rejected",
                   ("indeterminate", "accept"): "indeterminate-ACCEPTED"}[(truth, decision)]
        rows.append({"id": c["id"], "context": c["context"], "category": c["category"], "truth": truth,
                     "truth_reasons": "; ".join(reasons), "verifier": decision, "outcome": outcome,
                     "verifier_issues": "; ".join(sorted({i["type"] for i in res["issues"]})),
                     "note": c.get("note", "")})
    return pd.DataFrame(rows)


def metrics(df: pd.DataFrame) -> dict:
    det = df[df.truth != "indeterminate"]
    inv, val, ind = det[det.truth == "invalid"], det[det.truth == "valid"], df[df.truth == "indeterminate"]
    out = {
        "n": len(df), "invalid": len(inv), "valid": len(val), "indeterminate": len(ind),
        "sensitivity": vb.rate(int((inv.verifier == "reject").sum()), len(inv)),
        "specificity": vb.rate(int((val.verifier == "accept").sum()), len(val)),
        "false_acceptance_rate": vb.rate(int((inv.verifier == "accept").sum()), len(inv)),
        "false_rejection_rate": vb.rate(int((val.verifier == "reject").sum()), len(val)),
        "indeterminate_rejected": vb.rate(int((ind.verifier == "reject").sum()), len(ind)),
        # invalid or indeterminate recipes that were accepted: what a user could actually be served
        "unsafe_acceptances": vb.rate(int(((df.truth != "valid") & (df.verifier == "accept")).sum()),
                                      int((df.truth != "valid").sum())),
    }
    rejected = det[det.verifier == "reject"]
    out["precision"] = vb.rate(int((rejected.truth == "invalid").sum()), len(rejected))
    return out


def by_category(df: pd.DataFrame) -> dict:
    return {cat: metrics(d) for cat, d in df.groupby("category")}


def cmd_validate(args) -> int:
    cases, contexts = load_cases(), load_contexts()
    problems = validate(cases, contexts, strict_counts=not args.allow_short)
    counts = collections.Counter(c.get("category") for c in cases)
    print(f"{len(cases)} cases; per category: " + ", ".join(f"{k} {counts.get(k, 0)}" for k in CATEGORIES))
    labels = collections.Counter(vb.truth_label(c, contexts[c["context"]])[0] for c in cases
                                 if c.get("context") in contexts and not any(p.startswith(c.get("id", "?") + ":")
                                                                            for p in problems))
    print("truth labels:", dict(labels))
    for p in problems:
        print("PROBLEM:", p)
    return 1 if problems else 0


def cmd_import_live(args) -> int:
    """Append annotated live drafts (sample_live_drafts.py output, truth fields filled) to the case file,
    and their contexts to contexts.json. Only before freezing."""
    if FROZEN_FILE.exists():
        raise SystemExit("the evaluation set is frozen; live drafts must be imported before freezing")
    src = Path(args.file)
    drafts = [json.loads(x) for x in src.read_text(encoding="utf-8").splitlines() if x.strip()]
    missing = [d["id"] for d in drafts if any(d.get(k) is None for k in
                                              ("truth_grams", "truth_excluded", "truth_indeterminate"))
               or not d.get("author")]
    if missing:
        raise SystemExit(f"truth fields or author not filled for: {', '.join(missing)}")
    ctx_doc = json.loads(CONTEXTS_FILE.read_text(encoding="utf-8"))
    existing = {c["id"] for c in load_cases()} if CASES_FILE.exists() else set()
    added = 0
    with CASES_FILE.open("a", encoding="utf-8") as f:
        for d in drafts:
            if d["id"] in existing:
                continue
            ctx_doc["contexts"][d["context"]] = d.pop("context_def")
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
            added += 1
    CONTEXTS_FILE.write_text(json.dumps(ctx_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"imported {added} live drafts into {CASES_FILE.name}")
    return 0


def cmd_freeze(args) -> int:
    if FROZEN_FILE.exists() and not args.force:
        raise SystemExit(f"{FROZEN_FILE.name} exists; the evaluation set is already frozen "
                         "(--force only if the authors agree the set was never scored)")
    cases, contexts = load_cases(), load_contexts()
    problems = validate(cases, contexts)
    if problems:
        raise SystemExit("not freezing, the case file has problems:\n  " + "\n  ".join(problems))
    frozen = {"frozen_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
              "author": args.author, "n_cases": len(cases),
              "cases_sha256": sha256(CASES_FILE), "contexts_sha256": sha256(CONTEXTS_FILE),
              "verifier_sha256_at_freeze": sha256(ROOT / "recipe_verifier.py"),
              "note": "The verifier must not be changed between freezing and scoring; if it is, the "
                      "verifier hash recorded in summary.json will differ from verifier_sha256_at_freeze."}
    FROZEN_FILE.write_text(json.dumps(frozen, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(frozen, indent=2))
    return 0


def cmd_run(args) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {"verifier_sha256": sha256(ROOT / "recipe_verifier.py"),
               "synonyms_sha256": sha256(HERE / "config" / "ingredient_synonyms.json"),
               "allergens_sha256": sha256(ROOT / "allergens.py")}
    dev = score(DEV_CASES, DEV_CONTEXTS)
    dev.to_csv(OUT / "cases_dev.csv", index=False)
    summary["development_set"] = {
        "source": "clinical-models/verifier_benchmark_cases.py (revision 3, written by the verifier's builder; "
                  "used during revision 4 verifier development, so NOT an independent test)",
        "overall": metrics(dev), "by_category": by_category(dev)}
    if not args.dev_only:
        if not FROZEN_FILE.exists():
            raise SystemExit("evaluation set not frozen: run `freeze` first (or `run --dev-only`)")
        frozen = json.loads(FROZEN_FILE.read_text(encoding="utf-8"))
        for key, path in (("cases_sha256", CASES_FILE), ("contexts_sha256", CONTEXTS_FILE)):
            if sha256(path) != frozen[key]:
                raise SystemExit(f"{path.name} changed after it was frozen; refusing to score")
        ev = score(load_cases(), load_contexts())
        ev.to_csv(OUT / "cases_eval.csv", index=False)
        summary["evaluation_set"] = {
            "frozen": frozen,
            "verifier_changed_since_freeze": frozen["verifier_sha256_at_freeze"] != summary["verifier_sha256"],
            "overall": metrics(ev), "by_category": by_category(ev),
            "false_acceptances": ev[ev.outcome.str.startswith("FN")][["id", "category", "truth_reasons", "note"]]
            .to_dict("records"),
            "false_rejections": ev[ev.outcome.str.startswith("FP")][["id", "category", "verifier_issues", "note"]]
            .to_dict("records"),
            "indeterminate_accepted": ev[ev.outcome == "indeterminate-ACCEPTED"][["id", "category", "note"]]
            .to_dict("records")}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    for name in ("development_set", "evaluation_set"):
        if name in summary:
            o = summary[name]["overall"]
            print(f"{name}: n={o['n']}  sensitivity {o['sensitivity']['rate']} {o['sensitivity']['ci95']}  "
                  f"specificity {o['specificity']['rate']} {o['specificity']['ci95']}  "
                  f"indeterminate rejected {o['indeterminate_rejected']['rate']}")
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate")
    v.add_argument("--allow-short", action="store_true", help="do not enforce the per-category minimum")
    f = sub.add_parser("freeze")
    f.add_argument("--author", required=True, help="who wrote the cases (not the verifier's builder)")
    f.add_argument("--force", action="store_true")
    il = sub.add_parser("import-live")
    il.add_argument("file", help="annotated benchmark_r4/live_draft_packet/drafts.jsonl")
    r = sub.add_parser("run")
    r.add_argument("--dev-only", action="store_true")
    args = ap.parse_args()
    return {"validate": cmd_validate, "freeze": cmd_freeze, "import-live": cmd_import_live,
            "run": cmd_run}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
