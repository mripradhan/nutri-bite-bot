"""
SHA-256 checksums of the MIMIC-IV-derived, row-level outputs (Revision 4, Reviewer 2 comment 5).

The MIMIC-IV data-use agreement forbids redistributing patient-level data, and case-level
predictions on MIMIC patients count. So these files are NOT released. Instead the package ships the
scripts that regenerate them from MIMIC-IV v3.1 plus this checksum file, so a credentialed user
can confirm they reproduced exactly the same outputs.

Two hashes per file:
  file_sha256     the bytes on disk (can change with the parquet writer version even when the data is equal)
  content_sha256  row-order- and dtype-independent hash of the table's contents
                  (train_model1.frame_sha256; the same function the model manifests use)
Only the hashes, row counts and column names are written: no patient values.

    python mimic_checksums.py            # -> artifacts/mimic_output_checksums.json
    python mimic_checksums.py --verify   # recompute and compare against the committed file
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DERIVED = ROOT / "data" / "derived"
OUT = ROOT / "artifacts" / "mimic_output_checksums.json"
# file (relative to the repo) -> script that writes it
FILES = {
    "data/derived/cohort_v3.1.parquet": "clinical-models/mimic_extract.py",
    "data/derived/split_v3.1.parquet": "clinical-models/cohort_data.py",
    "data/derived/r4_test_predictions.parquet": "clinical-models/hpo_final_eval.py --stage preds",
}


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def describe(rel: str) -> dict | None:
    import pandas as pd
    from train_model1 import frame_sha256

    path = ROOT / rel
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    return {"generated_by": FILES[rel], "file_sha256": file_sha256(path),
            "content_sha256": frame_sha256(df, list(df.columns)), "n_rows": int(len(df)),
            "columns": list(df.columns)}


def main():
    ap = argparse.ArgumentParser(description="Checksums of MIMIC-derived row-level outputs (no data written)")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    current = {rel: d for rel in FILES if (d := describe(rel)) is not None}
    missing = [rel for rel in FILES if rel not in current]
    if args.verify:
        ref = json.loads(OUT.read_text())["files"]
        ok = True
        for rel, d in current.items():
            if rel not in ref:
                print(f"  ?  {rel}: not in the reference file")
                continue
            same = d["content_sha256"] == ref[rel]["content_sha256"]
            ok &= same
            print(f"  {'OK' if same else 'MISMATCH'}  {rel} (content), file bytes "
                  f"{'identical' if d['file_sha256'] == ref[rel]['file_sha256'] else 'differ'}")
        raise SystemExit(0 if ok else 1)
    OUT.write_text(json.dumps({"source": "MIMIC-IV v3.1 (PhysioNet credentialed access)",
                               "note": "row-level files are not distributed (PhysioNet DUA); regenerate with "
                                       "the listed scripts and compare with --verify",
                               "files": current, "not_present_when_generated": missing}, indent=2))
    for rel, d in current.items():
        print(f"{rel}: {d['n_rows']:,} rows, content {d['content_sha256'][:16]}…")
    if missing:
        print(f"not present (not hashed): {missing}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
