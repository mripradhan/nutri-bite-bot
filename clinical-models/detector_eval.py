"""
Revision 4 (Reviewer 2, comment 4): evaluation of the deployed ingredient detector (Roboflow
ingredient-detection-5uzov, version 5) on labelled public images, and the confidence thresholds and
look-alike pairs used by the confirmation step (ingredient_confirmation.py).

Sets (images are NOT redistributed; both datasets are CC BY 4.0, cited in the paper):
  rf_test   the detector's own version-5 test split (123 images). In-distribution: NOT independent.
  bd_valid  Vegetable Object Detection Dataset from Bangladesh (Mendeley, doi:10.17632/gnc4s3z2mf.3), valid
            split (354 images): used to CHOOSE the confidence thresholds.
  bd_test   same dataset, test split (352 images): independent; thresholds are only reported here.

    python detector_eval.py infer --set rf_test  --images <dir with test/ COCO export>
    python detector_eval.py infer --set bd_valid --images <dir with Pascal VOC .jpg/.xml>
    python detector_eval.py infer --set bd_test  --images <dir>
    python detector_eval.py score               # offline, from the cached predictions

infer calls the Roboflow serverless API (ROBOFLOW_API_KEY from .env, sent in the Authorization header) at
confidence 0.05 and caches every raw prediction in artifacts/models/reports/detector_eval/raw_<set>.jsonl,
so scoring is reproducible without the API or the images (the ground truth boxes are cached with them).

Scoring, at the IFCT level (detector classes and dataset labels mapped to IFCT names; unmapped = none):
  image level   per image, the set of predicted IFCT foods vs the true set: precision over all predicted
                foods; recall over true foods the detector can detect (coverage reported separately)
  box level     each prediction matched to a ground-truth box by IoU >= 0.5 (greedy by confidence): correct,
                confused (matched, different food: a confusion pair), or spurious (no box)
  thresholds    tau_high = lowest confidence at which box precision (correct / all predictions at or above it)
                is >= 0.95; tau_low = upper edge of the lowest confidence bins whose own precision is < 0.5.
                Chosen on bd_valid; if no confidence reaches 95% precision there, on rf_test (in-distribution,
                stated as such). Reported on all sets.
Outputs: artifacts/models/reports/detector_eval/{raw_*.jsonl, summary.json, confusions.csv, per_class.csv}
"""
import argparse
import base64
import collections
import json
import os
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "artifacts" / "models" / "reports" / "detector_eval"
CLASS_MAP = json.loads((HERE / "config" / "detector_class_map.json").read_text(encoding="utf-8"))["map"]
# label spellings in the detector's own export that differ from its class list
RF_LABEL_FIX = {"bringal": "brinjal", "bitter gaurd": "bitter gourd"}
BD_TO_IFCT = {
    "Cauliflower": "Cauliflower (Phool gobhi)", "Tomato": "Tomato, ripe", "Spring Onion": "Onion stalk (Spring onion)",
    "Green Papaya": None, "Snake gourd": None, "Green Beans": None, "Turnip": None, "Lemon": None,
    "Bitter Gourd": "Bitter gourd (Karela)", "Eggplant": "Brinjal (Eggplant)", "Pumpkin": "Pumpkin (Kaddu)",
    "Coriander leaves": "Coriander leaves (Dhania)", "Capsicum": "Capsicum, green (Bell pepper)",
    "Cucumber": "Cucumber", "Green Chilli": "Green chillies (Hari mirch)", "Carrots": "Carrot (Gajar)",
    "Radish": "Radish (Mooli)", "Potato": "Potato (Aloo)", "Bottle gourd": "Bottle gourd (Lauki)",
    "Beetroot": "Beetroot (Chukandar)", "Cabbage": "Cabbage", "Green Banana": "Plantain, green (Raw banana)"}
DETECTABLE = {v for v in CLASS_MAP.values() if v}
SETS = ("rf_test", "bd_valid", "bd_test")


def det_to_ifct(cls: str):
    c = RF_LABEL_FIX.get(cls.lower().strip(), cls.lower().strip())
    return CLASS_MAP.get(c)


# ── ground truth ───────────────────────────────────────────────────────────────
def truth_rf(images_dir: Path):
    coco = json.loads((images_dir / "test" / "_annotations.coco.json").read_text(encoding="utf-8"))
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    boxes = collections.defaultdict(list)
    for a in coco["annotations"]:
        x, y, w, h = a["bbox"]
        boxes[a["image_id"]].append({"label": cats[a["category_id"]], "ifct": det_to_ifct(cats[a["category_id"]]),
                                     "box": [x, y, x + w, y + h]})
    for im in coco["images"]:
        yield images_dir / "test" / im["file_name"], boxes.get(im["id"], [])


def truth_bd(images_dir: Path):
    for xml in sorted(images_dir.glob("*.xml")):
        root = ET.parse(xml).getroot()
        jpg = images_dir / root.findtext("filename", default=xml.with_suffix(".jpg").name)
        if not jpg.exists():
            jpg = xml.with_suffix(".jpg")
        bs = []
        for o in root.iter("object"):
            name = o.findtext("name").strip()
            bb = o.find("bndbox")
            bs.append({"label": name, "ifct": BD_TO_IFCT.get(name),
                       "box": [float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")]})
        yield jpg, bs


# ── inference (network) ───────────────────────────────────────────────────────
def cmd_infer(args):
    import requests
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    key = (os.getenv("ROBOFLOW_API_KEY") or "").strip().strip("\"'")
    if not key:
        raise SystemExit("ROBOFLOW_API_KEY not set in .env")
    images = Path(args.images)
    gen = truth_rf(images) if args.set == "rf_test" else truth_bd(images)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"raw_{args.set}.jsonl"
    done = set()
    if path.exists():
        done = {json.loads(x)["image"] for x in path.read_text(encoding="utf-8").splitlines() if x.strip()}
    n = 0
    with path.open("a", encoding="utf-8") as f:
        for jpg, boxes in gen:
            if jpg.name in done:
                continue
            body = base64.b64encode(jpg.read_bytes()).decode("ascii")
            for attempt in range(5):
                try:
                    r = requests.post("https://serverless.roboflow.com/ingredient-detection-5uzov/5",
                                      params={"confidence": 0.05, "overlap": 0.5}, data=body, timeout=90,
                                      headers={"Authorization": f"Bearer {key}",
                                               "Content-Type": "application/x-www-form-urlencoded"})
                    r.raise_for_status()
                    break
                except Exception:
                    if attempt == 4:
                        raise
                    time.sleep(3 * (attempt + 1))
            d = r.json()
            preds = [{"class": p["class"], "confidence": p["confidence"],
                      "box": [p["x"] - p["width"] / 2, p["y"] - p["height"] / 2,
                              p["x"] + p["width"] / 2, p["y"] + p["height"] / 2]} for p in d.get("predictions", [])]
            f.write(json.dumps({"image": jpg.name, "size": d.get("image"), "truth": boxes, "predictions": preds}) + "\n")
            n += 1
    print(f"{args.set}: {n} new images -> {path.relative_to(ROOT)}")


# ── scoring (offline) ─────────────────────────────────────────────────────────
def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def load(set_name):
    p = OUT / f"raw_{set_name}.jsonl"
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.exists() else []


def box_records(rows):
    """One record per prediction: confidence, predicted IFCT, matched truth IFCT (or None), outcome."""
    out = []
    for r in rows:
        used = set()
        for p in sorted(r["predictions"], key=lambda x: -x["confidence"]):
            best, bj = 0.0, None
            for j, t in enumerate(r["truth"]):
                if j in used:
                    continue
                v = iou(p["box"], t["box"])
                if v > best:
                    best, bj = v, j
            pred = det_to_ifct(p["class"])
            if best >= 0.5:
                used.add(bj)
                t = r["truth"][bj]
                same_raw = RF_LABEL_FIX.get(t["label"].lower(), t["label"].lower()) == \
                    RF_LABEL_FIX.get(p["class"].lower(), p["class"].lower())
                outcome = "correct" if ((pred is not None and pred == t["ifct"]) or
                                        (pred is None and t["ifct"] is None and same_raw)) else "confused"
                out.append({"image": r["image"], "conf": p["confidence"], "pred_class": p["class"], "pred": pred,
                            "truth_label": t["label"], "truth": t["ifct"], "outcome": outcome})
            else:
                out.append({"image": r["image"], "conf": p["confidence"], "pred_class": p["class"], "pred": pred,
                            "truth_label": None, "truth": None, "outcome": "spurious"})
    return pd.DataFrame(out)


def image_level(rows, tau):
    tp = fp = fn = 0
    n_true, n_true_covered = 0, 0
    for r in rows:
        truth = {t["ifct"] for t in r["truth"] if t["ifct"]}
        covered = truth & DETECTABLE
        pred = {det_to_ifct(p["class"]) for p in r["predictions"] if p["confidence"] >= tau} - {None}
        tp += len(pred & covered)
        fp += len(pred - truth)
        fn += len(covered - pred)
        n_true += len(truth)
        n_true_covered += len(covered)
    return {"precision": round(tp / (tp + fp), 3) if tp + fp else None,
            "recall_on_detectable": round(tp / (tp + fn), 3) if tp + fn else None,
            "true_foods": n_true, "true_foods_detectable": n_true_covered,
            "coverage": round(n_true_covered / n_true, 3) if n_true else None}


def choose_thresholds(b):
    """tau_high: lowest confidence c with precision >= 0.95 over all predictions at or above c.
    tau_low: upper edge of the contiguous run of 0.1-wide confidence bins, from the bottom, whose own precision
    is < 0.5 (bins with >= 20 predictions). None if no confidence reaches 95% precision."""
    b = b.sort_values("conf", ascending=False).reset_index(drop=True)
    correct = (b.outcome == "correct").to_numpy()
    prec_at = np.cumsum(correct) / np.arange(1, len(b) + 1)
    ok = np.where(prec_at >= 0.95)[0]
    tau_high = round(float(b.conf[ok.max()]), 2) if len(ok) else None
    tau_low = 0.05
    for lo in np.round(np.arange(0.05, 0.96, 0.1), 2):
        g = b[(b.conf >= lo) & (b.conf < lo + 0.1)]
        if len(g) >= 20 and (g.outcome == "correct").mean() < 0.5:
            tau_low = round(float(lo + 0.1), 2)
        else:
            break
    if tau_high is None:
        return None, None
    return min(tau_low, tau_high), tau_high


def precision_by_bin(b):
    out = []
    for lo in np.round(np.arange(0.05, 0.96, 0.1), 2):
        g = b[(b.conf >= lo) & (b.conf < lo + 0.1)]
        out.append({"conf_from": float(lo), "n": int(len(g)),
                    "precision": round(float((g.outcome == "correct").mean()), 3) if len(g) else None})
    return out


def cmd_score(args):
    rows = {s: load(s) for s in SETS}
    missing = [s for s, r in rows.items() if not r]
    if missing:
        print("not yet inferred:", missing)
    boxes = {s: box_records(r) for s, r in rows.items() if r}
    summary = {"detector": "ai-project-pji0a/ingredient-detection-5uzov v5 (Roboflow serverless), confidence >= 0.05",
               "n_images": {s: len(r) for s, r in rows.items()},
               "detector_classes_mapped_to_ifct": len(DETECTABLE)}
    tau_low, tau_high = choose_thresholds(boxes["bd_valid"]) if "bd_valid" in boxes else (None, None)
    summary["thresholds_chosen_on_bd_valid"] = {"tau_low": tau_low, "tau_high": tau_high}
    rf_low, rf_high = choose_thresholds(boxes["rf_test"]) if "rf_test" in boxes else (None, None)
    summary["thresholds_chosen_on_rf_test"] = {"tau_low": rf_low, "tau_high": rf_high,
                                               "note": "in-distribution; used when bd_valid gives no usable value"}
    if tau_high is None:
        tau_low, tau_high = rf_low, rf_high
    conf_rows, cls_rows = [], []
    for s, b in boxes.items():
        r = rows[s]
        entry = {"image_level": {f"tau_{t}": image_level(r, t) for t in (0.25, 0.4, 0.5, tau_low, tau_high) if t},
                 "box_outcomes": b.outcome.value_counts().to_dict(),
                 "box_precision_by_confidence": precision_by_bin(b),
                 "confidence_by_outcome": {o: {q: round(float(g.conf.quantile(x)), 3)
                                               for q, x in (("p10", .1), ("median", .5), ("p90", .9))}
                                           for o, g in b.groupby("outcome")}}
        if tau_high:
            hi = b[b.conf >= tau_high]
            entry["box_precision_at_tau_high"] = round(float((hi.outcome == "correct").mean()), 3) if len(hi) else None
            mid = b[(b.conf >= tau_low) & (b.conf < tau_high)]
            entry["box_precision_between_taus"] = round(float((mid.outcome == "correct").mean()), 3) if len(mid) else None
            lo = b[b.conf < tau_low]
            entry["box_precision_below_tau_low"] = round(float((lo.outcome == "correct").mean()), 3) if len(lo) else None
        # out-of-vocabulary: truth foods the detector cannot name, matched by a box anyway
        oov = b[(b.outcome == "confused") & (~b.truth.isin(DETECTABLE))]
        entry["boxes_on_undetectable_foods_named_as_something_else"] = int(len(oov))
        summary[s] = entry
        conf = b[b.outcome == "confused"].groupby(["truth_label", "pred_class"]).size().reset_index(name="n")
        conf["set"] = s
        conf_rows.append(conf)
        for t, g in b[b.truth.notna()].groupby("truth"):
            cls_rows.append({"set": s, "truth": t, "detectable": t in DETECTABLE, "matched_boxes": len(g),
                             "correct": int((g.outcome == "correct").sum())})
    confusions = pd.concat(conf_rows).sort_values("n", ascending=False) if conf_rows else pd.DataFrame()
    confusions.to_csv(OUT / "confusions.csv", index=False)
    pd.DataFrame(cls_rows).to_csv(OUT / "per_class.csv", index=False)
    # IFCT-level confusion pairs seen at least 3 times on bd_valid + rf_test (bd_test held out)
    pairs = collections.Counter()
    for s in ("bd_valid", "rf_test"):
        if s in boxes:
            c = boxes[s][(boxes[s].outcome == "confused") & boxes[s].truth.notna() & boxes[s].pred.notna()]
            for t, p in zip(c.truth, c.pred):
                pairs[tuple(sorted((t, p)))] += 1
    summary["observed_confusion_pairs_ge3"] = [[a, b, n] for (a, b), n in pairs.most_common() if n >= 3]
    summary["caveat"] = ("rf_test is the detector's own test split (in-distribution). bd sets are independent but "
                         "cover only part of the detector's classes (and contain foods it cannot name); produce "
                         "photographed at vendor stalls, not in home kitchens. Thresholds were chosen on bd_valid only.")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("infer")
    i.add_argument("--set", choices=SETS, required=True)
    i.add_argument("--images", required=True)
    sub.add_parser("score")
    a = ap.parse_args()
    {"infer": cmd_infer, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
