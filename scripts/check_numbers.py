"""
Revision 4 (C5): every number reported in the manuscript, supplement and response letter is checked
mechanically against the artifact that produced it.

Ledger: artifacts/numbers_ledger.yaml. One entry per number:
    - id: t9_xgb_within25            # used to tag the number in the documents
      value: "79.3"                  # exactly as printed (without % or units)
      file: artifacts/models/reports/evaluation/ceiling_sensitivity_summary.json
      path: [part_b, scenarios, xgboost, nutrient_bound_pairs, pct_within_25pct]
      decimals: 1                    # rounding applied to the artifact value
      scale: 1                       # optional: 100 turns a fraction into a percentage
      agg: min                       # optional, with a '*' in path: min | max | sum | count
      script: clinical-models/ceiling_sensitivity.py
  path segments: a dict key, a list index, '*' (every key / element), or a row selector
  {field: value, ...} that must match exactly one element of a list. CSV files: path is
  [{column: value, ...}, column_to_read].

Documents: numbers are tagged where they are printed:
    LaTeX     \\lnum{t9_xgb_within25}{79.3}      (define \\newcommand{\\lnum}[2]{#2}; \\num is siunitx's)
    Markdown  79.3<!--num:t9_xgb_within25-->
The checker fails if (1) an artifact no longer gives the ledger value, (2) a tagged number differs from
the ledger, or (3) a tag names an unknown id. --suggest lists untagged occurrences of ledger values in the
documents, to help tagging.

    python scripts/check_numbers.py [--docs FILE ...] [--suggest] [--json report.json]
"""
import argparse
import csv
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
LEDGER = ROOT / "artifacts" / "numbers_ledger.yaml"
TEX_TAG = re.compile(r"\\lnum\{(?P<id>[\w.-]+)\}\{(?P<val>[^}]*)\}")
MD_TAG = re.compile(r"(?P<val>[-+−]?\d[\d,]*(?:\.\d+)?)\s*%?\s*<!--num:(?P<id>[\w.-]+)-->")


class LedgerError(Exception):
    pass


def _select(node, seg):
    """Apply one path segment to a list of current nodes."""
    out = []
    for n in node:
        if seg == "*":
            out.extend(n.values() if isinstance(n, dict) else n)
        elif isinstance(seg, dict):
            if not isinstance(n, list):
                raise LedgerError(f"row selector {seg} applied to a non-list")
            hits = [r for r in n if isinstance(r, dict) and all(str(r.get(k)) == str(v) for k, v in seg.items())]
            if len(hits) != 1:
                raise LedgerError(f"row selector {seg} matched {len(hits)} rows")
            out.append(hits[0])
        elif isinstance(seg, int) and isinstance(n, list):
            out.append(n[seg])
        else:
            if not isinstance(n, dict) or str(seg) not in n:
                raise LedgerError(f"key {seg!r} not found")
            out.append(n[str(seg)])
    return out


def resolve(entry: dict) -> float:
    path = ROOT / entry["file"]
    if not path.exists():
        raise LedgerError(f"artifact missing: {entry['file']}")
    segs = list(entry["path"])
    if path.suffix == ".csv":
        with path.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        vals = [_select([rows], segs[0])[0][segs[1]]]
    else:
        vals = [json.loads(path.read_text(encoding="utf-8"))]
        for s in segs:
            vals = _select(vals, s)
    nums = []
    for v in vals:
        if isinstance(v, bool) or v is None:
            raise LedgerError(f"value is {v!r}, not a number")
        nums.append(float(v))
    agg = entry.get("agg")
    if agg:
        x = {"min": min, "max": max, "sum": sum, "count": len}[agg](nums)
    elif len(nums) == 1:
        x = nums[0]
    else:
        raise LedgerError(f"path gives {len(nums)} values; set agg")
    return x * float(entry.get("scale", 1))


def fmt(x: float, decimals: int) -> str:
    if math.isinf(x) or math.isnan(x):
        return str(x)
    q = round(x + (1e-12 if x >= 0 else -1e-12), decimals)       # round half away from zero
    return f"{q:.{decimals}f}" if decimals > 0 else str(int(round(q)))


def norm(s: str) -> str:
    return s.replace("−", "-").replace(",", "").replace("+", "").strip()


def git_commit(rel: str) -> str:
    try:
        h = subprocess.run(["git", "log", "-1", "--format=%h", "--", rel], cwd=ROOT, capture_output=True,
                           text=True, timeout=20).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", rel], cwd=ROOT, capture_output=True,
                               text=True, timeout=20).stdout.strip()
        return (h or "untracked") + ("+dirty" if dirty else "")
    except Exception:
        return "?"


def check(docs, suggest=False):
    ledger = yaml.safe_load(LEDGER.read_text(encoding="utf-8"))
    entries = ledger["numbers"]
    ids = [e["id"] for e in entries]
    problems, report = [], {"artifacts": {}, "documents": {}}
    dup = {i for i in ids if ids.count(i) > 1}
    problems += [f"duplicate ledger id {i}" for i in sorted(dup)]
    by_id = {e["id"]: e for e in entries}
    for e in entries:
        try:
            got = fmt(resolve(e), int(e.get("decimals", 0)))
        except LedgerError as exc:
            problems.append(f"{e['id']}: {exc}")
            continue
        if norm(got) != norm(str(e["value"])):
            problems.append(f"{e['id']}: ledger says {e['value']}, {e['file']} now gives {got}")
        report["artifacts"].setdefault(e["file"], git_commit(e["file"]))
    for d in docs or ledger.get("documents", []):
        p = ROOT / d
        if not p.exists():
            problems.append(f"document missing: {d}")
            continue
        text = p.read_text(encoding="utf-8")
        tags = [(m.group("id"), m.group("val"), text.count("\n", 0, m.start()) + 1)
                for rx in (TEX_TAG, MD_TAG) for m in rx.finditer(text)]
        for tid, val, line in tags:
            if tid not in by_id:
                problems.append(f"{d}:{line}: unknown ledger id {tid}")
            elif norm(val) != norm(str(by_id[tid]["value"])):
                problems.append(f"{d}:{line}: {tid} printed as {val}, ledger {by_id[tid]['value']}")
        report["documents"][d] = {"tagged": len(tags), "distinct_ids": len({t[0] for t in tags})}
        if suggest:
            tagged_ids = {t[0] for t in tags}
            # normalise for matching: unicode minus -> '-', thousands commas dropped (line numbers unchanged)
            text = re.sub(r"(?<=\d),(?=\d{3})", "\x00", text.replace("−", "-"))
            text = text.replace("\x00", "")
            for e in entries:
                if e["id"] in tagged_ids:
                    continue
                v = re.escape(str(e["value"]))
                for m in re.finditer(rf"(?<![\d.]){v}(?![\d])(?!\s*%?\s*<!--num:)", text):
                    line = text.count("\n", 0, m.start()) + 1
                    print(f"suggest {d}:{line}: {e['value']} could be tagged {e['id']}")
    report["n_ledger"] = len(entries)
    report["problems"] = problems
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--docs", nargs="*", help="documents to check (default: the ledger's documents list)")
    ap.add_argument("--suggest", action="store_true")
    ap.add_argument("--json", help="write the report here")
    a = ap.parse_args()
    rep = check(a.docs, a.suggest)
    if a.json:
        Path(a.json).write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    for d, s in rep["documents"].items():
        print(f"{d}: {s['tagged']} tagged numbers ({s['distinct_ids']} ids)")
    print(f"{rep['n_ledger']} ledger numbers checked against {len(rep['artifacts'])} artifacts")
    for p in rep["problems"]:
        print("MISMATCH:", p)
    print("OK" if not rep["problems"] else f"{len(rep['problems'])} problem(s)")
    return 1 if rep["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
