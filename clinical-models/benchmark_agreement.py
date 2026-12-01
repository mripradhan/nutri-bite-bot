"""
Inter-annotator agreement for the verifier benchmark (Reviewer 2, round 3, comment 3).

Compares a second annotator's blind labels (annotation_sheet_blind.csv, filled in) with the
first annotation (truth derived from annotated facts, cases.csv written by verifier_benchmark.py),
and re-scores the verifier against the second annotator's labels.

    python benchmark_agreement.py [--sheet PATH]

Outputs artifacts/models/reports/verifier_benchmark/agreement.json and disagreements.csv.
"""
import argparse
import json
import math
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DIR = ROOT / "artifacts" / "models" / "reports" / "verifier_benchmark"
COL = "annotator2_label (valid/invalid/indeterminate)"
LABELS = ["valid", "invalid", "indeterminate"]


def cohen_kappa(a, b, labels):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(l) / n) * (b.count(l) / n) for l in labels)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0, po


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0, c - h), 3), round(min(1, c + h), 3)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", type=Path, default=DIR / "annotation_sheet_blind.csv")
    args = ap.parse_args()
    sheet = pd.read_csv(args.sheet)
    sheet[COL] = sheet[COL].astype(str).str.strip().str.lower()
    bad = sheet[~sheet[COL].isin(LABELS)]
    if len(bad):
        raise SystemExit(f"{len(bad)} rows have no valid label (valid/invalid/indeterminate): {bad.id.tolist()[:10]}")
    cases = pd.read_csv(DIR / "cases.csv")
    m = cases.merge(sheet[["id", COL, "annotator2_reason"]], on="id", validate="one_to_one")
    a1, a2 = m.truth.tolist(), m[COL].tolist()
    kappa, po = cohen_kappa(a1, a2, LABELS)
    # binary (invalid vs not invalid), which is what the verifier decides
    b1, b2 = [x == "invalid" for x in a1], [x == "invalid" for x in a2]
    kb, pob = cohen_kappa(b1, b2, [True, False])
    confusion = pd.crosstab(m.truth, m[COL]).to_dict()

    # verifier re-scored against annotator 2 (determinate cases only)
    d = m[m[COL] != "indeterminate"]
    inv, val = d[d[COL] == "invalid"], d[d[COL] == "valid"]
    tp, tn = int((inv.verifier == "reject").sum()), int((val.verifier == "accept").sum())
    res = {"n": len(m),
           "cohen_kappa_3class": round(kappa, 3), "observed_agreement_3class": round(po, 3),
           "cohen_kappa_invalid_vs_rest": round(kb, 3), "observed_agreement_invalid_vs_rest": round(pob, 3),
           "confusion_annotator1_rows_x_annotator2_cols": confusion,
           "verifier_vs_annotator2": {
               "sensitivity": {"k": tp, "n": len(inv), "rate": round(tp / len(inv), 3) if len(inv) else None,
                               "ci95": wilson(tp, len(inv))},
               "specificity": {"k": tn, "n": len(val), "rate": round(tn / len(val), 3) if len(val) else None,
                               "ci95": wilson(tn, len(val))}}}
    (DIR / "agreement.json").write_text(json.dumps(res, indent=2))
    m[m.truth != m[COL]][["id", "category", "truth", "truth_reasons", COL, "annotator2_reason", "note"]] \
        .to_csv(DIR / "disagreements.csv", index=False)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
