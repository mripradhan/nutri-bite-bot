"""
Revision 4 (C3): blind annotation packet of REAL language-model drafts for the verifier benchmark
(category live_llm in verifier_benchmark_r4.py).

Draws a seeded sample of recipes the deployed language model actually wrote in the revision 3 live
run (artifacts/models/reports/recipe_verifier_eval_r3b/cases.jsonl: first drafts and rejected drafts),
with the constraints the app applied to each. Verifier decisions are NOT included, so the annotator
labels them blind. The annotator then fills the truth fields; the cases are appended to
benchmark_r4/cases.jsonl (category "live_llm") and their contexts to benchmark_r4/contexts.json, both
before freezing.

    python sample_live_drafts.py [--n 20] [--seed 2026]

Writes benchmark_r4/live_draft_packet/:
  drafts.jsonl     one line per draft: case skeleton (truth fields empty) + its context, for import
  packet.md        what the annotator reads: each draft with its ceilings, forbidden foods, exclusions,
                   salt rule and meal budget
"""
import argparse
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SRC = ROOT / "artifacts" / "models" / "reports" / "recipe_verifier_eval_r3b" / "cases.jsonl"
OUT = HERE / "benchmark_r4" / "live_draft_packet"


def drafts():
    for line in SRC.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        restrict = "htn1" in r["strata"] or "ckd1" in r["strata"]
        ctx = {"allowed": {p["ingredient"]: p["max_grams"] for p in r["portions_used"]
                           if p["label"] in ("Allowed", "Half Portion") and p["max_grams"] > 0},
               "forbidden": [p["ingredient"] for p in r["portions_used"]
                             if not (p["label"] in ("Allowed", "Half Portion") and p["max_grams"] > 0)],
               "groups": r.get("mapped_groups") or [], "terms": r.get("exclusions") or [],
               "restrict_salt": restrict, "meal_budget": r["meal_budget"]}
        texts = [d["text"] for d in r.get("rejected_drafts") or []] + ([r["recipe"]] if r.get("recipe") else [])
        for j, t in enumerate(texts):
            yield r["id"], j, t, ctx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    pool = sorted(drafts(), key=lambda x: (x[0], x[1]))
    pick = random.Random(a.seed).sample(pool, min(a.n, len(pool)))
    OUT.mkdir(parents=True, exist_ok=True)
    lines, md = [], ["# Live-draft annotation packet (blind)\n",
                     "For each draft: record the TOTAL grams of every IFCT food actually used anywhere in "
                     "the recipe (ingredient list, steps, serving suggestions, notes), the grams of salt, "
                     "whether an excluded food is present, and whether any amount cannot be determined. "
                     "Follow benchmark_r4/AUTHOR_GUIDE.md. Do not run the verifier on these drafts.\n"]
    for k, (src_id, j, text, ctx) in enumerate(pick, 1):
        cid, xid = f"L{k:02d}", f"live-{k:02d}"
        lines.append({"id": xid, "context": cid, "category": "live_llm", "recipe": text,
                      "truth_grams": None, "truth_salt_g": None, "truth_excluded": None,
                      "truth_indeterminate": None, "note": "", "author": "",
                      "source": f"recipe_verifier_eval_r3b/{src_id}/draft{j}", "context_def": ctx})
        md += [f"\n---\n\n## {xid}  (context {cid})\n",
               "**Ceilings (g):** " + "; ".join(f"{n} ≤ {g:g}" for n, g in ctx["allowed"].items()),
               "\n**Must not appear:** " + ("; ".join(ctx["forbidden"]) or "none"),
               f"\n**Exclusion groups / terms:** {', '.join(ctx['groups']) or 'none'} / "
               f"{', '.join(ctx['terms']) or 'none'}",
               f"\n**Salt:** {'none allowed' if ctx['restrict_salt'] else 'allowed (counted in sodium)'}",
               "\n**Meal budget:** " + "; ".join(f"{n} {v:g}" for n, v in ctx["meal_budget"].items()),
               "\n\n```markdown\n" + text.strip() + "\n```\n"]
    (OUT / "drafts.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines),
                                      encoding="utf-8")
    (OUT / "packet.md").write_text("\n".join(md), encoding="utf-8")
    print(f"{len(lines)} drafts from {len(pool)} -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
