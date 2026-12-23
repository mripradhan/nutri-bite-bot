"""
Revision 4 (Reviewer 2, comment 4): confirmation of detected ingredients before they reach the portion
engine, and a conservative fallback for anything left uncertain.

  triage(detections)        detector output -> one item per detected food, each with a status:
      prefilled     confidence >= tau_high and not in a confusable group: shown ticked, still needs the
                    user's confirmation
      confirm       tau_low <= confidence < tau_high, OR in a confusable group whose members differ a lot in
                    nutrients (whatever the confidence): shown as "please confirm", with alternatives
      dropped       confidence < tau_low: not used; listed as "not recognised"
      unsupported   the detector's class has no IFCT entry: blocked; the nearest IFCT items are suggested
                    and need confirmation
  resolve(items, choices)   the user's answers -> confirmed ingredient entries for the API:
      "confirm"            the suggested food
      {"choose": name}     a different IFCT food (e.g. an alternative)
      "not_sure"           conservative: the food is treated as ANY of its candidates
      "remove"             not used
  conservative_merge(...)   for a "not sure" item: the minimum ceiling and the worst label over its candidates
                    (for the portion engine), and the element-wise maximum nutrient vector (for the recipe
                    totals check). If the true food is among the candidates, the shown ceiling never exceeds
                    the true food's ceiling and the counted nutrients never underestimate it.
  validate_payload(...)     the API-side rule: every ingredient must be confirmed. A plain string is an item the
                    user typed (manual entry, user-confirmed by construction). An object must carry
                    "confirmed": true; detector items without it are refused (HTTP 400).

Thresholds and confusable groups: config/confirmation.json (provisional until the detector evaluation).
"""
from __future__ import annotations

import csv
import difflib
import json
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, List, Optional

HERE = Path(__file__).resolve().parent
CONFIG = HERE / "config" / "confirmation.json"
NUTRIENTS = ("sodium_mg", "potassium_mg", "phosphorus_mg", "protein_g", "carbs_g")
_NEGLIGIBLE = {"sodium_mg": 20.0, "potassium_mg": 20.0, "phosphorus_mg": 20.0, "protein_g": 2.0, "carbs_g": 2.0}
LABEL_RANK = {"Excluded": 0, "Not Found": 0, "Avoid": 1, "Half Portion": 2, "Allowed": 3}


@lru_cache(maxsize=1)
def config() -> dict:
    return json.loads(CONFIG.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def ifct() -> Dict[str, Dict[str, float]]:
    """IFCT name -> per-100 g values of the five tracked nutrients."""
    out = {}
    with open(HERE / "ifct_database.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out[r["ingredient"]] = {n: float(r[f"{n.rsplit('_', 1)[0]}_{n.rsplit('_', 1)[1]}_per_100g"] or 0)
                                    for n in NUTRIENTS}
    return out


def profiles_differ(a: str, b: str, threshold: Optional[float] = None) -> bool:
    """True if the two foods differ by >= threshold (relative) in at least one tracked nutrient."""
    t = config()["profile_divergence_threshold"] if threshold is None else threshold
    na, nb = ifct()[a], ifct()[b]
    for n in NUTRIENTS:
        hi = max(na[n], nb[n])
        if hi >= _NEGLIGIBLE[n] and abs(na[n] - nb[n]) / hi >= t:
            return True
    return False


def _groups() -> List[List[str]]:
    """Curated look-alike groups plus the confusion pairs observed in the detector evaluation
    (config "observed_confusions", from detector_eval.py on bd_valid + rf_test), restricted to IFCT names."""
    names = set(ifct())
    groups = [[m for m in members if m in names] for gid, members in config()["confusable_groups"].items()
              if not gid.startswith("_")]
    groups += [[a, b] for a, b, *_ in config().get("observed_confusions", []) if a in names and b in names]
    return groups


@lru_cache(maxsize=1)
def confusable_map() -> Dict[str, List[str]]:
    """IFCT name -> look-alikes (curated group or observed confusion) whose nutrient profiles differ a lot."""
    out: Dict[str, List[str]] = {}
    for members in _groups():
        for m in members:
            for o in members:
                if o != m and profiles_differ(m, o):
                    out.setdefault(m, []).append(o)
    return {k: sorted(set(v)) for k, v in out.items()}


@lru_cache(maxsize=1)
def lookalike_map() -> Dict[str, List[str]]:
    """IFCT name -> every other member of its look-alike group(s), whatever their nutrients."""
    out: Dict[str, List[str]] = {}
    for members in _groups():
        for m in members:
            out.setdefault(m, []).extend(o for o in members if o != m)
    return {k: sorted(set(v)) for k, v in out.items()}


def nearest_ifct(raw: str, n: int = 3) -> List[str]:
    """Nearest IFCT names for a detector class or typed name (suggestions only, never auto-mapped)."""
    names = list(ifct())
    low = raw.lower().strip()
    exact = [x for x in names if x.lower() == low]
    if exact:
        return exact
    contains = [x for x in names if low and (low in x.lower() or x.lower().split(" (")[0] in low)]
    close = difflib.get_close_matches(raw, names, n=n, cutoff=0.5)
    out = []
    for x in contains + close:
        if x not in out:
            out.append(x)
    return out[:n]


def triage(detections: Iterable[dict], class_map: Optional[Dict[str, Optional[str]]] = None) -> List[dict]:
    """
    detections: [{"class": detector class, "confidence": float}, ...] (one per box; boxes of one class are merged,
    keeping the highest confidence). class_map: detector class -> IFCT name (None = no IFCT entry); classes not in
    the map are looked up by exact IFCT name only.
    """
    cfg = config()
    lo, hi, k = cfg["tau_low"], cfg["tau_high"], cfg["top_k"]
    best: Dict[str, float] = {}
    for d in detections:
        c = str(d["class"])
        best[c] = max(best.get(c, 0.0), float(d.get("confidence", 0.0)))
    items = []
    for cls, conf in sorted(best.items(), key=lambda x: -x[1]):
        mapped = (class_map or {}).get(cls, cls if cls in ifct() else None)
        item = {"detected_class": cls, "confidence": round(conf, 3), "ingredient": mapped,
                "alternatives": [], "confirmed": False}
        if mapped is None:
            item.update(status="unsupported", alternatives=nearest_ifct(cls, k),
                        message=f'"{cls}" is not in the nutrient database; choose the nearest supported food or '
                                "remove it.")
        elif conf < lo:
            item.update(status="dropped", message="not recognised with enough confidence; add it by hand if present")
        else:
            look = confusable_map().get(mapped, [])
            others = [o for o in lookalike_map().get(mapped, []) if o not in look]
            item["alternatives"] = (look + others)[: k]
            if conf >= hi and not look:
                item["status"] = "prefilled"
            else:
                item["status"] = "confirm"
                item["reason"] = ("looks like foods with very different nutrients" if look
                                  else "medium detection confidence")
        items.append(item)
    return items


def resolve(items: List[dict], choices: Dict[str, object]) -> List[dict]:
    """
    choices: detected_class -> "confirm" | {"choose": IFCT name} | "not_sure" | "remove". An item with no answer is
    NOT confirmed and is left out (nothing reaches the portion engine unconfirmed); a dropped item is left out.
    Returns API ingredient entries: {"name", "confirmed": True, "source": "detector"[, "candidates": [...]]}.
    """
    out = []
    for it in items:
        ans = choices.get(it["detected_class"])
        if ans is None or ans == "remove" or it["status"] == "dropped":
            continue
        if isinstance(ans, dict) and "choose" in ans:
            name = ans["choose"]
            if name not in ifct():
                raise ValueError(f"{name!r} is not an IFCT food")
            out.append({"name": name, "confirmed": True, "source": "detector"})
        elif ans == "confirm":
            if it["status"] == "unsupported":
                raise ValueError(f'"{it["detected_class"]}" is unsupported: choose a supported food or remove it')
            out.append({"name": it["ingredient"], "confirmed": True, "source": "detector"})
        elif ans == "not_sure":
            cands = ([it["ingredient"]] if it.get("ingredient") else []) + list(it.get("alternatives") or [])
            cands = [c for i, c in enumerate(cands) if c and c not in cands[:i]]
            if not cands:
                continue
            out.append({"name": cands[0], "confirmed": True, "source": "detector", "candidates": cands})
        else:
            raise ValueError(f"unknown answer {ans!r} for {it['detected_class']!r}")
    return out


class PayloadError(ValueError):
    pass


def validate_payload(ingredients: list) -> tuple:
    """
    API rule. Returns (names, uncertain) where names is the list of IFCT names to assess (every candidate of an
    uncertain item included) and uncertain maps the item's display name to its candidates. Raises PayloadError
    for an unconfirmed or malformed item.
    """
    names, uncertain = [], {}
    for x in ingredients:
        if isinstance(x, str):
            names.append(x)                               # typed by the user: manual entry
            continue
        if not isinstance(x, dict) or not x.get("name"):
            raise PayloadError(f"ingredient entry not understood: {x!r}")
        if x.get("confirmed") is not True:
            raise PayloadError(f'"{x["name"]}" has not been confirmed by the user; detected ingredients must be '
                               "confirmed before portions are computed")
        cands = x.get("candidates") or []
        if cands:
            unknown = [c for c in cands if c not in ifct()]
            if unknown:
                raise PayloadError(f"candidates not in the nutrient database: {unknown}")
            uncertain[x["name"]] = list(dict.fromkeys([x["name"], *cands]))
            names.extend(uncertain[x["name"]])
        else:
            names.append(x["name"])
    return list(dict.fromkeys(names)), uncertain


def conservative_merge(recs: List[dict], uncertain: Dict[str, List[str]]) -> List[dict]:
    """
    Replace the candidates of each uncertain item by ONE entry: the display name, the minimum ceiling and the worst
    label over the candidates (an excluded candidate excludes the item). Other recommendations are unchanged.
    """
    by = {r["ingredient"]: r for r in recs}
    used = {c for cands in uncertain.values() for c in cands}
    merged = []
    for name, cands in uncertain.items():
        rs = [by[c] for c in cands if c in by]
        worst = min(rs, key=lambda r: (LABEL_RANK.get(r["label"], 0), float(r.get("max_grams", 0))))
        cap = min(float(r.get("max_grams", 0)) for r in rs)
        merged.append({**by.get(name, worst), "ingredient": name, "label": worst["label"], "max_grams": cap,
                       "uncertain_candidates": cands,
                       "uncertainty_note": ("not confirmed; the most restrictive limit of "
                                            + ", ".join(cands) + " is used")})
    rest = [r for r in recs if r["ingredient"] not in used]
    return rest + merged


def worst_case_nutrients(uncertain: Dict[str, List[str]], table: Dict[str, Dict[str, float]]) -> Dict[str, Dict]:
    """Element-wise maximum per-100 g nutrient vector over each uncertain item's candidates."""
    out = {}
    for name, cands in uncertain.items():
        vecs = [table[c] for c in cands if c in table]
        if vecs:
            out[name] = {n: max(float(v.get(n, 0.0) or 0.0) for v in vecs) for n in set().union(*vecs)}
    return out
