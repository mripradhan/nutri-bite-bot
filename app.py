"""
NutriBiteBot — Flask API Backend
=================================
Serves outcome-risk stratification with one model per target (deployed: monotone ordinal XGBoost;
the backend is named in artifacts/models/manifest.json). The four targets
are retrospective outcome-risk PROXIES (not measured dietary responses); the identifiers
are kept for traceability:
  - sodium_sensitivity      (proxy: follow-up blood pressure)
  - potassium_sensitivity   (proxy: hyperkalaemia)
  - protein_restriction     (proxy: acute kidney injury)
  - carb_sensitivity        (proxy: hyperglycaemia)

Gram quantities are computed guideline-constrained ceilings. They have NOT been validated
by dietitians or shown to be patient-specific safety limits (research prototype).

Model 1 predictions come from the artifact set in artifacts/models/
(see clinical-models/model1_artifacts.py).
"""

import json
import os
import re
import sys
import base64
import tempfile
from pathlib import Path
import requests as http_requests
from difflib import get_close_matches

import numpy as np
from PIL import Image
from dotenv import load_dotenv

from supabase_client import save_patient_data, save_recipe, save_recipe_adherence
from groq import Groq
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

# ── paths ──────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "artifacts", "models")
REPORTS_DIR = os.path.join(MODEL_DIR, "reports")
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")
IFCT_CSV = os.path.join(BASE_DIR, "clinical-models", "ifct_database.csv")

# ── load ML models at startup ─────────────────────────────────────
# One model per target, loaded from the portable artifact set in artifacts/models.
sys.path.insert(0, os.path.join(BASE_DIR, "clinical-models"))
from model1_artifacts import TARGETS  # noqa: E402
import allergens  # noqa: E402
import recipe_verifier  # noqa: E402
import ingredient_confirmation  # noqa: E402
from train_model2 import Model2Config, PortionControlModel  # noqa: E402

# ── pluggable risk estimator (Revision 4) ─────────────────────────
# With neither RISK_MODEL nor RISK_MODEL_DIR set, the deployed artifact set in artifacts/models is
# served, whatever backend its manifest names (from revision 4: the tuned ordinal XGBoost).
# RISK_MODEL=tabnet|xgboost picks a backend explicitly; RISK_MODEL_DIR overrides where its artifacts live.
with open(os.path.join(MODEL_DIR, "manifest.json"), encoding="utf-8") as _f:
    DEPLOYED_BACKEND = json.load(_f).get("backend", "tabnet")
RISK_MODEL = (os.getenv("RISK_MODEL") or DEPLOYED_BACKEND).strip().lower()
_DEFAULT_RISK_DIRS = {
    "tabnet": os.path.join(BASE_DIR, "artifacts", "models_r4", "tabnet_tuned"),
    # the tuned ordinal XGBoost was promoted, byte-identical, to artifacts/models
    "xgboost": MODEL_DIR,
}
_DEFAULT_RISK_DIRS[DEPLOYED_BACKEND] = MODEL_DIR
if RISK_MODEL not in _DEFAULT_RISK_DIRS:
    raise RuntimeError(f"RISK_MODEL must be one of {sorted(_DEFAULT_RISK_DIRS)}, got {RISK_MODEL!r}")
RISK_MODEL_DIR = os.path.abspath(os.getenv("RISK_MODEL_DIR") or _DEFAULT_RISK_DIRS[RISK_MODEL])

# Model 2 (portion engine) owns the Model 1 predictor, so both endpoints and the
# research code share one implementation. Requests use it statelessly (use_ledger=False).
print(f"Loading Model 1 ({RISK_MODEL} from {RISK_MODEL_DIR}) + Model 2 (portion engine) …")
ENGINE = PortionControlModel(Model2Config(model1_dir=Path(RISK_MODEL_DIR)))
PREDICTOR = ENGINE.model1.predictor
if PREDICTOR.backend != RISK_MODEL:
    raise RuntimeError(f"RISK_MODEL={RISK_MODEL} but {RISK_MODEL_DIR} holds a {PREDICTOR.backend} model")
TARGET_NAMES = list(TARGETS)
FEATURE_NAMES = PREDICTOR.feature_names
MODEL_MANIFEST = PREDICTOR.manifest
print(f"  ✓ {len(TARGET_NAMES)} targets, {len(FEATURE_NAMES)} features, "
      f"trained {MODEL_MANIFEST['created_utc']} on {MODEL_MANIFEST['data']['source']}\n")


# ── Revision 4 (C4, plan item 5): required and missing clinical inputs ─────────────
with open(os.path.join(BASE_DIR, "clinical-models", "config", "missing_input_policy.json"), encoding="utf-8") as _f:
    INPUT_POLICY = json.load(_f)
# "conservative" (deployed): a missing lab gets a guideline threshold on the risk side, with a warning.
# "median": the revision 3 behaviour (training-median imputation); kept for evaluation only.
MISSING_INPUT_MODE = os.getenv("MISSING_INPUT_MODE", "conservative")


class InputError(ValueError):
    """A required input is missing or an input is not a plausible number (-> HTTP 400)."""


def apply_input_policy(raw: dict) -> tuple:
    """Validated patient {feature: float or None} and the warnings to show for every missing input."""
    patient, warnings_, problems = {}, [], []
    for f in FEATURE_NAMES:
        v = raw.get(f)
        if v is None or (isinstance(v, str) and not v.strip()):
            patient[f] = None
            continue
        try:
            x = float(v)
        except (TypeError, ValueError):
            problems.append(f"{f}: not a number ({v!r})")
            continue
        lo, hi = INPUT_POLICY["plausible_range"].get(f, [-np.inf, np.inf])
        if not (lo <= x <= hi) or not np.isfinite(x):
            problems.append(f"{f}: {x:g} is outside the plausible range {lo}-{hi}")
            continue
        patient[f] = x
    missing_required = [f for f in INPUT_POLICY["required"] if patient.get(f) is None and f not in
                        [p.split(":")[0] for p in problems]]
    if missing_required:
        problems.insert(0, f"required inputs missing: {missing_required}")
    if problems:
        raise InputError("; ".join(problems))
    for f in FEATURE_NAMES:
        if patient[f] is not None or f in INPUT_POLICY["required"]:
            continue
        rule = INPUT_POLICY["conservative_default"].get(f, {"value": None, "basis": "training median"})
        for flag, over in INPUT_POLICY["condition_overrides"].items():
            if patient.get(flag) == 1 and f in over:
                rule = over[f]
        if MISSING_INPUT_MODE == "median" or rule["value"] is None:
            warnings_.append({"input": f, "used": "training median", "basis": rule["basis"],
                              "message": f"{f} was not provided; the training-population median was used."})
            continue
        patient[f] = float(rule["value"])
        warnings_.append({"input": f, "used": rule["value"], "basis": rule["basis"],
                          "message": f"{f} was not provided; a conservative value ({rule['value']:g}) was used, "
                                     "so limits may be stricter than necessary. Enter the measured value if known."})
    return patient, warnings_


def predict_risk(patient: dict) -> dict:
    """Per-target {label, severity_score, confidence, proba, feature_attribution}."""
    return PREDICTOR.predict({f: patient.get(f) for f in FEATURE_NAMES})


# ── load reference data ────────────────────────────────────────────
THRESHOLDS = {}
thresholds_path = os.path.join(REPORTS_DIR, "nutrient_thresholds_reference.json")
if os.path.exists(thresholds_path):
    with open(thresholds_path, "r") as f:
        THRESHOLDS = json.load(f)


# Outcome-risk proxy descriptions. These describe the PREDICTED OUTCOME RISK, not a dietary
# prescription: the models are trained on observed outcomes, not on dietary response.
RISK_DESCRIPTIONS = {
    "sodium_sensitivity": {
        "name": "Sodium proxy (follow-up blood pressure)",
        "low": "Lower predicted risk of raised follow-up blood pressure.",
        "moderate": "Moderate predicted risk of raised follow-up blood pressure (systolic 141-160 mmHg range).",
        "high": "Higher predicted risk of raised follow-up blood pressure (systolic >160 mmHg range).",
    },
    "potassium_sensitivity": {
        "name": "Potassium proxy (hyperkalaemia)",
        "low": "Lower predicted risk of raised serum potassium.",
        "moderate": "Moderate predicted risk of raised serum potassium (5.1-5.5 mmol/L range).",
        "high": "Higher predicted risk of raised serum potassium (>5.5 mmol/L range).",
    },
    "protein_restriction": {
        "name": "Protein proxy (acute kidney injury)",
        "low": "Lower predicted risk of acute kidney injury.",
        "moderate": "Moderate predicted risk of acute kidney injury (KDIGO stage 1 range).",
        "high": "Higher predicted risk of acute kidney injury (KDIGO stage 2 or above).",
    },
    "carb_sensitivity": {
        "name": "Carbohydrate proxy (hyperglycaemia)",
        "low": "Lower predicted risk of raised blood glucose.",
        "moderate": "Moderate predicted risk of raised blood glucose (181-250 mg/dL range).",
        "high": "Higher predicted risk of raised blood glucose (>250 mg/dL range).",
    },
}

DISCLAIMER = (
    "Research prototype. Risk tiers are model predictions of retrospective outcome proxies, "
    "and gram quantities are computed guideline-constrained ceilings. They have not been "
    "validated by dietitians or shown to be safe for an individual patient, and must not be "
    "used for clinical decisions without review by a qualified clinician or dietitian."
)


# ══════════════════════════════════════════════════════════════════
#  MODEL 2 — PORTION RECOMMENDATION (clinical-models/train_model2.py)
# ══════════════════════════════════════════════════════════════════

# ── IFCT nutritional database ─────────────────────────────────────
print("Loading IFCT nutritional database …")
_ifct_df = pd.read_csv(IFCT_CSV)
_ifct_df["ingredient_norm"] = _ifct_df["ingredient"].str.lower().str.strip()
_ifct_idx = _ifct_df.set_index("ingredient_norm")
IFCT_INGREDIENTS = _ifct_df["ingredient"].tolist()
_ifct_ingredients_lower = [i.lower() for i in IFCT_INGREDIENTS]
print(f"  ✓ IFCT database: {len(_ifct_df)} ingredients loaded\n")


def ifct_search(query: str, n: int = 8) -> list:
    """Fuzzy search for ingredients matching query."""
    q = query.lower().strip()
    # Exact match
    if q in _ifct_ingredients_lower:
        idx = _ifct_ingredients_lower.index(q)
        return [IFCT_INGREDIENTS[idx]]
    # Partial match
    matches = [
        IFCT_INGREDIENTS[i]
        for i, low in enumerate(_ifct_ingredients_lower)
        if q in low or low in q
    ]
    if matches:
        return matches[:n]
    # Fuzzy
    close = get_close_matches(q, _ifct_ingredients_lower, n=n, cutoff=0.4)
    return [IFCT_INGREDIENTS[_ifct_ingredients_lower.index(m)] for m in close]


# ── Portion recommendations via the single Model 2 engine ────────
_LABEL_API = {"Half portion": "Half Portion"}
_NUTRIENT_KEYS = ["sodium_mg", "potassium_mg", "protein_g", "carbs_g", "phosphorus_mg", "calories"]


def _api_decision(rec: dict) -> dict:
    """Engine PortionDecision dict → the API shape the frontends expect."""
    n = ENGINE.ifct.get_nutrients_per_100g(rec["ingredient"])
    factor = rec["max_grams"] / 100.0
    key = rec["ingredient"].lower().strip()
    return {
        "ingredient": rec["ingredient"],
        "category": str(_ifct_idx.loc[key].get("category", "")) if key in _ifct_idx.index else "",
        "max_grams": round(float(rec["max_grams"]), 1),
        "label": _LABEL_API.get(rec["label"], rec["label"]),
        "binding_constraint": rec["binding_constraint"],
        "explanation": rec.get("explanation", ""),
        "nutrient_load": {k: round(n[k] * factor, 1) for k in _NUTRIENT_KEYS},
        "nutrients_per_100g": {k: n[k] for k in _NUTRIENT_KEYS},
        "substitutes": [{**sub, "label": _LABEL_API.get(sub["label"], sub["label"])}
                        for sub in rec.get("substitutes", [])],
    }


def _not_found(ingredient: str) -> dict:
    suggestions = ifct_search(ingredient)
    return {
        "ingredient": ingredient, "max_grams": 0, "label": "Not Found", "binding_constraint": "unknown",
        "explanation": f"Not in IFCT database. Try: {', '.join(suggestions)}" if suggestions else "Not in IFCT database.",
        "nutrient_load": {}, "nutrients_per_100g": {}, "suggestions": suggestions,
    }


def _parse_exclusions(data: dict) -> tuple:
    """(allergen group ids, free-text terms) from a request body; unknown groups ignored."""
    return (allergens.normalize_groups(data.get("allergies")),
            allergens.normalize_terms(data.get("exclusion_terms")))


def _excluded_stub(ingredient: str, category: str, reason: str) -> dict:
    return {
        "ingredient": ingredient, "category": category, "max_grams": 0, "label": "Excluded",
        "binding_constraint": "patient exclusion",
        "explanation": f"Excluded for this patient: {reason}. Not used in portions, substitutes or recipes.",
        "excluded_reason": reason, "nutrient_load": {}, "nutrients_per_100g": {}, "substitutes": [],
    }


def _category_of(name: str) -> str:
    key = name.lower().strip()
    return str(_ifct_idx.loc[key].get("category", "")) if key in _ifct_idx.index else ""


def _confirmed_ingredients(raw: list):
    """Revision 4 (C4): API-side confirmation rule. Returns (names, uncertain) or raises
    ingredient_confirmation.PayloadError (-> HTTP 400). Plain strings are user-typed entries; objects
    (detector items) must carry "confirmed": true; "candidates" marks an item the user was not sure of."""
    return ingredient_confirmation.validate_payload(raw)


def portion_recommendations(patient_data: dict, ingredients: list,
                            groups=(), terms=(), uncertain=None) -> dict:
    """
    Validates the inputs (apply_input_policy) and computes the ceilings. When a missing input was filled with a
    conservative value, the ceilings are also computed with the training median for it, and the stricter of the
    two is used for every ingredient: a target that is not constrained in that input could otherwise move the
    other way (e.g. potassium risk vs fasting glucose), so every ceiling stays at or below the median-imputation
    ceiling.
    """
    patient, input_warnings = apply_input_policy(patient_data)
    filled = [w["input"] for w in input_warnings if w["used"] != "training median"]
    res = _portion_core(patient, ingredients, groups, terms, uncertain)
    if filled:
        alt = _portion_core({**patient, **{f: None for f in filled}}, ingredients, groups, terms, uncertain)
        other = {r["ingredient"]: r for r in alt["recommendations"]}
        rank = ingredient_confirmation.LABEL_RANK
        merged = []
        for r in res["recommendations"]:
            o = other.get(r["ingredient"])
            if o is not None and (rank.get(o["label"], 0), float(o.get("max_grams", 0))) < \
                    (rank.get(r["label"], 0), float(r.get("max_grams", 0))):
                r = {**o, "missing_input_note": "stricter result with the median for the missing input(s) used"}
            merged.append(r)
        res["recommendations"] = merged
    res["input_warnings"] = input_warnings
    return res


def _portion_core(patient: dict, ingredients: list, groups=(), terms=(), uncertain=None) -> dict:
    """
    Model 1 risk -> daily budget -> per-ingredient gram ceilings, all from
    train_model2.PortionControlModel.

    Allergy / preference exclusions are a hard filter applied FIRST: an excluded ingredient
    never reaches the portion engine or the recipe prompt, and excluded items are also
    removed from every ingredient's substitute list.
    """

    excluded = {}
    for i in ingredients:
        reason = allergens.exclusion_reason(i, _category_of(i), groups, terms)
        if reason:
            excluded[i] = reason
    candidates = [i for i in ingredients if i not in excluded]

    known = [i for i in candidates if i.lower().strip() in ENGINE.ifct.idx.index]
    if known:
        res = ENGINE.get_recommendations(patient, known, include_substitutes=True, use_ledger=False)
        risk, budget, warnings_ = res["risk_levels"], res["daily_budget"], res["clinical_warnings"]
        by_name = {r["ingredient"]: _api_decision(r) for r in res["recommendations"]}
        for dec in by_name.values():
            dec["substitutes"] = [
                sub for sub in dec.get("substitutes", [])
                if not allergens.exclusion_reason(sub.get("ingredient", ""),
                                                  _category_of(sub.get("ingredient", "")),
                                                  groups, terms)
            ]
    else:
        risk, by_name, warnings_ = ENGINE.model1.predict_risk_levels(patient), {}, []
        b = ENGINE.budget_calc.get_daily_budget(has_ckd=patient.get("has_ckd") == 1,
                                                has_htn=patient.get("has_htn") == 1,
                                                has_dm=patient.get("has_dm") == 1)
        budget = {"sodium_mg": b.sodium_mg_remaining, "potassium_mg": b.potassium_mg_remaining,
                  "protein_g": b.protein_g_remaining, "carbs_g": b.carbs_g_remaining,
                  "phosphorus_mg": b.phosphorus_mg_remaining}
    recs = []
    for i in ingredients:
        if i in excluded:
            recs.append(_excluded_stub(i, _category_of(i), excluded[i]))
        else:
            recs.append(by_name[i] if i in by_name else _not_found(i))
    if uncertain:
        # "not sure" items: the most restrictive ceiling / label over their candidates (C4 fallback)
        recs = ingredient_confirmation.conservative_merge(recs, uncertain)
    return {"risk_levels": risk, "daily_budget": budget, "recommendations": recs,
            "clinical_warnings": warnings_, "excluded": excluded, "uncertain": dict(uncertain or {})}


# ── Flask app ──────────────────────────────────────────────────────
app = Flask(__name__, static_folder=FRONTEND_DIR)
CORS(app)

load_dotenv()
# Tolerate the common copy-paste mistakes (surrounding quotes, spaces, trailing newline).
GROQ_API_KEY = (os.getenv("GROQ_API_KEY") or "").strip().strip("\"'").strip()
try:
    groq_client = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None
except Exception:
    groq_client = None
print(f"  GROQ_API_KEY: {'set' if GROQ_API_KEY else 'MISSING'}, length {len(GROQ_API_KEY)}, "
      f"starts with 'gsk_': {GROQ_API_KEY.startswith('gsk_')}")

ROBOFLOW_API_KEY = os.getenv("ROBOFLOW_API_KEY", "")
# detector class -> IFCT name (null = no IFCT entry); written from the detector's class list
_CLASS_MAP_PATH = os.path.join(BASE_DIR, "clinical-models", "config", "detector_class_map.json")
DETECTOR_CLASS_MAP = (json.load(open(_CLASS_MAP_PATH, encoding="utf-8")).get("map", {})
                      if os.path.exists(_CLASS_MAP_PATH) else {})


@app.route("/")
def serve_frontend():
    """Serve the main frontend page."""
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.route("/<path:path>")
def serve_static(path):
    """Serve static frontend files (CSS, JS, images)."""
    return send_from_directory(FRONTEND_DIR, path)


@app.route("/api/predict", methods=["POST"])
def predict():
    """
    Run all 4 ML models on patient data.

    Expects JSON body with keys:
      age, sex_male, has_htn, has_dm, has_ckd,
      serum_sodium, serum_potassium, creatinine, egfr,
      hba1c, fbs, sbp, dbp, bmi

    Returns risk_levels from MODEL PREDICTIONS (not thresholds).
    """
    data = request.get_json(force=True)

    try:
        patient, input_warnings = apply_input_policy(data)
    except InputError as exc:
        return jsonify({"error": str(exc)}), 400
    risk_levels = {}
    for target, r in predict_risk(patient).items():
        label = r["label"]
        risk_levels[target] = {
            "label": label,
            "confidence": round(r["confidence"] * 100, 2),
            # calibrated outcome probabilities; the tier label comes from the balanced decision scores
            "probabilities": {k: round(v * 100, 2) for k, v in r["proba"].items()},
            "severity_score": r["severity_score"],
            "feature_attribution": r["feature_attribution"],
            "display_name": RISK_DESCRIPTIONS[target]["name"],
            "clinical_note": RISK_DESCRIPTIONS[target][label],
        }

    # Look up applicable nutrient thresholds based on conditions
    condition_key = (
        f"htn={int(data.get('has_htn', 0))}_"
        f"dm={int(data.get('has_dm', 0))}_"
        f"ckd={int(data.get('has_ckd', 0))}"
    )
    applicable_thresholds = THRESHOLDS.get(condition_key, {})

    return jsonify({
        "risk_levels": risk_levels,
        "input_warnings": input_warnings,
        "patient_summary": {
            "age": data.get("age"),
            "sex": "Male" if data.get("sex_male", 0) == 1 else "Female",
            "conditions": {
                "Hypertension": bool(int(data.get("has_htn", 0))),
                "Diabetes": bool(int(data.get("has_dm", 0))),
                "CKD": bool(int(data.get("has_ckd", 0))),
            },
            "key_labs": {
                "eGFR": data.get("egfr"),
                "HbA1c": data.get("hba1c"),
                "Serum Potassium": data.get("serum_potassium"),
                "Serum Sodium": data.get("serum_sodium"),
                "Creatinine": data.get("creatinine"),
                "FBS": data.get("fbs"),
                "SBP/DBP": f"{data.get('sbp')}/{data.get('dbp')}",
                "BMI": data.get("bmi"),
            },
        },
        "nutrient_thresholds": applicable_thresholds,
        "condition_key": condition_key,
        "disclaimer": DISCLAIMER,
    })


@app.route("/api/model-info", methods=["GET"])
def model_info():
    """Return model metadata; metrics come from the training manifest (held-out real patients)."""
    test = (MODEL_MANIFEST.get("metrics") or {}).get("test") or {}

    def mean_of(key):
        vals = [m[key] for m in test.values() if key in m]
        return round(float(np.mean(vals)), 4) if vals else None

    return jsonify({
        "models": {
            target: {
                "display_name": RISK_DESCRIPTIONS[target]["name"],
                "type": "TabNetClassifier" if RISK_MODEL == "tabnet" else "XGBClassifier",
                "classes": ["low", "moderate", "high"],
                "features_used": list(FEATURE_NAMES),
                "test_metrics": test.get(target),
            }
            for target in TARGET_NAMES
        },
        "accuracy_metrics": {
            "evaluated_on": "held-out real MIMIC-IV patients",
            "mean_f1_macro": mean_of("f1_macro"),
            "mean_balanced_accuracy": mean_of("balanced_accuracy"),
            "mean_auroc_ovr": mean_of("auroc_ovr_macro"),
            "mean_accuracy": mean_of("accuracy"),
            "mean_cohen_kappa": mean_of("cohen_kappa"),
        },
        "trained": MODEL_MANIFEST.get("created_utc"),
        "data_source": MODEL_MANIFEST["data"]["source"],
        "feature_count": len(FEATURE_NAMES),
        "feature_names": list(FEATURE_NAMES),
        "preprocessing": (["median imputation", "z-score scaling", "per-target isotonic monotonic transform"]
                          if RISK_MODEL == "tabnet" else
                          ["median imputation", "z-score scaling", "native XGBoost monotone constraints"]),
        "model_backend": ("TabNet (pytorch_tabnet), one model per target" if RISK_MODEL == "tabnet"
                          else "XGBoost (ordinal: two monotone binary models per target)"),
        "targets_note": "Targets are retrospective outcome-risk proxies, not measured dietary responses.",
        "disclaimer": DISCLAIMER,
    })


@app.route("/api/thresholds", methods=["GET"])
def thresholds():
    """
    Return nutrient thresholds reference (supplementary info only).
    These are NOT used for prediction — they are clinical reference
    values displayed alongside ML model predictions.
    """
    return jsonify(THRESHOLDS)


# ══════════════════════════════════════════════════════════════════
#  MODEL 2 API — PORTION RECOMMENDATION ENDPOINTS
# ══════════════════════════════════════════════════════════════════

@app.route("/api/ingredients", methods=["GET"])
def ingredients_list():
    """Return full ingredient list + search for autocomplete."""
    query = request.args.get("q", "").strip()
    if query:
        results = ifct_search(query)
        return jsonify({"ingredients": results})
    # Full list grouped by category
    grouped = {}
    for _, row in _ifct_df.iterrows():
        cat = row["category"]
        if cat not in grouped:
            grouped[cat] = []
        grouped[cat].append(row["ingredient"])
    return jsonify({"ingredients": IFCT_INGREDIENTS, "by_category": grouped})


@app.route("/api/recommend", methods=["POST"])
def recommend():
    """
    Full Model1→Model2 pipeline: predict risk, then recommend portions.

    Expects JSON body:
    {
        "patient": { age, sex_male, has_htn, has_dm, has_ckd, ... },
        "ingredients": ["Banana, ripe", "Rice, milled (white)", ...]
    }

    Returns risk_levels + portion recommendations for each ingredient.
    """
    data = request.get_json(force=True)
    patient_data = data.get("patient", {})
    ingredient_list = data.get("ingredients", [])

    if not ingredient_list:
        return jsonify({"error": "No ingredients provided"}), 400

    try:
        ingredient_list, uncertain = _confirmed_ingredients(ingredient_list)
    except ingredient_confirmation.PayloadError as exc:
        return jsonify({"error": str(exc)}), 400
    groups, terms = _parse_exclusions(data)
    try:
        result = portion_recommendations(patient_data, ingredient_list, groups, terms, uncertain)
    except InputError as exc:
        return jsonify({"error": str(exc)}), 400
    # severity scores are those the engine actually used (after any caloric reconciliation)
    risk_levels, severity_scores = {}, {}
    for target in TARGET_NAMES:
        r = result["risk_levels"][target]
        risk_levels[target] = {
            "label": r["label"],
            "confidence": round(r["confidence"] * 100, 2),
            "display_name": RISK_DESCRIPTIONS[target]["name"],
        }
        severity_scores[target] = r["severity_score"]
    recommendations = result["recommendations"]
    has_ckd = bool(int(patient_data.get("has_ckd", 0)))
    has_htn = bool(int(patient_data.get("has_htn", 0)))
    has_dm = bool(int(patient_data.get("has_dm", 0)))

    # Sort: Avoid first, then Half Portion, then Allowed
    label_order = {"Excluded": 0, "Avoid": 1, "Half Portion": 2, "Allowed": 3, "Not Found": 4}
    recommendations.sort(key=lambda r: (label_order.get(r["label"], 99), r["max_grams"]))

    return jsonify({
        "risk_levels": risk_levels,
        "severity_scores": {k: round(v, 4) for k, v in severity_scores.items()},
        "daily_budget": result["daily_budget"],
        "recommendations": recommendations,
        "clinical_warnings": result["clinical_warnings"],
        "patient_conditions": {
            "has_ckd": has_ckd, "has_htn": has_htn, "has_dm": has_dm,
        },
        "exclusions": {"groups": groups, "terms": terms, "excluded_ingredients": result["excluded"]},
        "input_warnings": result["input_warnings"],
        "disclaimer": DISCLAIMER,
    })


# ══════════════════════════════════════════════════════════════════
#  PHASE 3 — FRIDGE DETECTION & RECIPE GENERATION
# ══════════════════════════════════════════════════════════════════

@app.route("/api/detect", methods=["POST"])
def detect_ingredients():
    """Takes an image, runs Roboflow CV, and maps to IFCT database."""
    if not ROBOFLOW_API_KEY:
        return jsonify({"error": "Roboflow API key not configured"}), 500

    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    image_file = request.files["image"]

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
            image = Image.open(image_file).convert("RGB")
            image.save(tmp.name)

            with open(tmp.name, "rb") as bf:
                encoded_image = base64.b64encode(bf.read()).decode("ascii")

        # Call Roboflow HTTP API (Model: ingredient-detection-5uzov/5)
        upload_url = "".join([
            "https://detect.roboflow.com/ingredient-detection-5uzov/5",
            f"?api_key={ROBOFLOW_API_KEY}",
            "&name=image.jpg"
        ])

        response = http_requests.post(
            upload_url,
            data=encoded_image,
            headers={"Content-Type": "application/x-www-form-urlencoded"}
        )

        if response.status_code != 200:
            return jsonify({"error": f"Roboflow API error: {response.text}"}), 500

        result = response.json()
        predictions = result.get("predictions", [])
        os.remove(tmp.name)

        # Revision 4 (C4): nothing is mapped silently. Each detected class is triaged by its
        # confidence and by look-alike foods; every item must then be confirmed, changed, marked
        # "not sure" or removed by the user before /api/recommend or /api/generate-recipe accept it.
        items = ingredient_confirmation.triage(
            [{"class": p["class"], "confidence": p.get("confidence", 0.0)} for p in predictions],
            DETECTOR_CLASS_MAP)
        return jsonify({
            "detected_raw": sorted({p["class"] for p in predictions}),
            "items": items,
            "thresholds": {k: ingredient_confirmation.config()[k] for k in ("tau_low", "tau_high")},
            "note": "Confirm, change, mark 'not sure' or remove each item; unconfirmed items are not used.",
        })
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


# Groq decommissioned llama-3.3-70b-versatile for free/developer tiers on 2026-08-16;
# openai/gpt-oss-120b is Groq's recommended replacement. The rules engine computes the
# gram ceilings upstream of this call, so the ceiling computation is model-agnostic.
RECIPE_LLM_MODEL = "openai/gpt-oss-120b"

# Verification is deterministic and strict: no tolerance above a ceiling. Kept as a named
# constant because clinical-models/recipe_adherence_eval.py reads it.
RECIPE_ADHERENCE_TOLERANCE = 0.0
RECIPE_MAX_ATTEMPTS = 3
RECIPE_MAX_TOKENS = 3000
RECIPE_REASONING_EFFORT = "medium"
# Share of the patient's daily nutrient budget that one generated recipe (one meal) may use
# in total, summed over all its ingredients. 1/3 = three equal main meals; a design
# parameter, not a clinically fitted value.
MEAL_BUDGET_SHARE = 1.0 / 3.0


def _meal_budget(daily_budget: dict) -> dict:
    return {n: round(float(v) * MEAL_BUDGET_SHARE, 2) for n, v in daily_budget.items()
            if n in recipe_verifier.TOTAL_NUTRIENTS}


def _nutrient_table(names: list) -> dict:
    return {n: ENGINE.ifct.get_nutrients_per_100g(n) for n in names}


def _build_recipe_messages(patient_flags: dict, usable: list, forbidden: list,
                           equipment: str, cuisine: str, time_limit: str,
                           clinical_warnings: list, feedback: str = "",
                           meal_budget: dict = None) -> list:
    """Prompt for the recipe-writing call; requires the fixed ingredient-line format that
    recipe_verifier parses."""
    ingredient_lines = []
    for rec in usable:
        line = f"- {rec['ingredient']}: MAXIMUM {rec['max_grams']}g permitted"
        if rec.get("binding_constraint"):
            line += f" (limiting constraint: {rec['binding_constraint']})"
        ingredient_lines.append(line)
    clinical_context = [
        f"- CKD Status: {'Positive' if patient_flags['has_ckd'] else 'Negative'}",
        f"- HTN Status: {'Positive' if patient_flags['has_htn'] else 'Negative'}",
        f"- DM Status: {'Positive' if patient_flags['has_dm'] else 'Negative'}",
    ]
    for w in clinical_warnings or []:
        # The gram ceilings already reflect these relaxed severities (Algorithm 2's
        # caloric-floor relaxation fired upstream); context only, not an extra constraint.
        clinical_context.append(
            f"- Caloric-adequacy relaxation applied to {w['constraint']}: "
            f"severity {w['old_severity']:.2f}->{w['new_severity']:.2f} "
            f"(sodium/potassium were never relaxed)"
        )
    no_salt = patient_flags["has_htn"] or patient_flags["has_ckd"]
    system_prompt = (
        "You write a recipe that strictly respects provided ingredient quantity ceilings. "
        "This is a research prototype and not medical advice.\n\n"
        "CRITICAL RULES:\n"
        "1. You MUST NOT exceed the 'MAXIMUM permitted' grams for ANY ingredient.\n"
        "2. Use ONLY the listed ingredients" +
        (", plus water, black pepper and oil. Do NOT add salt." if no_salt
         else ", plus water, salt, black pepper and oil.") + "\n"
        "3. Do not use any ingredient listed under DO NOT USE.\n"
        "3a. The maxima already account for the whole meal's nutrient budget, so you may use "
        "any amount up to each maximum. " + ("" if no_salt else "If you use salt, write it as "
        "'- Salt: <number> g' and use at most 1 g. ") + "Do not add any ingredient, spice or "
        "garnish that is not listed.\n"
        "4. Output Markdown with: a Title, a one-line description, then a section headed "
        "'## Ingredients' where EVERY line is exactly '- <exact ingredient name as listed>: "
        "<number> g' (grams only, no cups or spoons, no sub-bullets), then a section headed "
        "'## Instructions' with numbered steps.\n"
        "5. Do not make health or safety claims.\n"
        "6. The WHOLE recipe is checked, not only the ingredient list: the title, description and "
        "instructions must not mention any food that is not in your ingredient list (no 'serve with rice "
        "or roti', no garnish, no optional extras), must not add 'more', 'extra' or '<food> to taste', and "
        "must not state a quantity that differs from the ingredient list. Refer to ingredients in the "
        "instructions by name only, without repeating quantities."
    )
    user_prompt = (
        "Patient Clinical Context:\n" + "\n".join(clinical_context) + "\n\n"
        "Allowed ingredients with gram ceilings (use exact names):\n" + "\n".join(ingredient_lines) + "\n\n"
        + ("DO NOT USE: " + ", ".join(forbidden) + "\n\n" if forbidden else "")

        + f"Available Equipment: {equipment}\nCuisine Preference: {cuisine}\n"
        f"Time Constraint: {time_limit}\n\n"
        + (f"Your previous attempt was rejected by an automatic check: {feedback}. "
           "Fix every problem listed.\n\n" if feedback else "")
        + "Generate the recipe now."
    )
    return [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]


@app.route("/api/health", methods=["GET"])
def health():
    """Configuration check that never reveals a secret: only whether keys look well-formed."""
    return jsonify({
        "groq_key_configured": bool(GROQ_API_KEY),
        "groq_key_length": len(GROQ_API_KEY),
        "groq_key_prefix_ok": GROQ_API_KEY.startswith("gsk_"),
        "roboflow_key_configured": bool(ROBOFLOW_API_KEY),
        "recipe_model": RECIPE_LLM_MODEL,
    })


@app.route("/api/allergen-groups", methods=["GET"])
def allergen_groups():
    """Allergy / preference groups the UI offers for hard exclusion."""
    return jsonify({"groups": allergens.group_options()})


@app.route("/api/generate-recipe", methods=["POST"])
def generate_recipe():
    """
    Generates a recipe within the patient's computed gram ceilings.

    Allergy / preference exclusions are removed before portion computation and the prompt.
    Every generated recipe is then checked by a deterministic parser (recipe_verifier);
    a failing recipe is regenerated up to RECIPE_MAX_ATTEMPTS times and finally replaced by
    a template recipe built directly from the ceilings. An unverified recipe is never returned.
    """
    if not groq_client:
        return jsonify({"error": "Groq client not configured"}), 500

    data = request.get_json(force=True)
    patient_data = data.get("patient", {})
    ingredients = data.get("ingredients", [])
    equipment = data.get("equipment", "Standard kitchen")
    time_limit = data.get("time_limit", "Any")
    cuisine = data.get("cuisine", "Any")

    if not ingredients:
        return jsonify({"error": "No ingredients provided"}), 400

    try:
        flags = {
            "has_ckd": bool(int(patient_data.get("has_ckd", 0))),
            "has_htn": bool(int(patient_data.get("has_htn", 0))),
            "has_dm": bool(int(patient_data.get("has_dm", 0))),
        }
        try:
            ingredients, uncertain = _confirmed_ingredients(ingredients)
        except ingredient_confirmation.PayloadError as exc:
            return jsonify({"error": str(exc)}), 400
        groups, terms = _parse_exclusions(data)
        try:
            portion_result = portion_recommendations(patient_data, ingredients, groups, terms, uncertain)
        except InputError as exc:
            return jsonify({"error": str(exc)}), 400
        recs = portion_result["recommendations"]
        clinical_warnings = portion_result["clinical_warnings"]

        # Only Allowed / Half Portion ingredients may appear in a recipe. Avoid, Excluded and
        # Not Found ingredients are forbidden outright (ceiling 0), not merely capped.
        usable = [r for r in recs if r["label"] in ("Allowed", "Half Portion") and r["max_grams"] > 0]
        forbidden = [r["ingredient"] for r in recs if r not in usable]
        # Excluded (allergy / preference) ingredients are never named to the model; the
        # others tell it explicitly not to use them.
        avoid_names = [r["ingredient"] for r in recs
                       if r not in usable and r["label"] in ("Avoid", "Not Found")]
        if not usable:
            return jsonify({
                "error": "No ingredient is permitted for this patient (all are excluded, "
                         "marked Avoid or not found), so no recipe can be generated.",
                "portions_used": recs,
                "exclusions": {"groups": groups, "terms": terms,
                               "excluded_ingredients": portion_result["excluded"]},
            }), 422
        allowed = [{"ingredient": r["ingredient"], "max_grams": r["max_grams"]} for r in usable]
        # Forbidden ingredients get a ceiling of 0 so any use is a recorded violation.
        checked = allowed + [{"ingredient": n, "max_grams": 0.0} for n in forbidden]
        restrict_salt = flags["has_htn"] or flags["has_ckd"]
        # Recipe-level check: the sum of each nutrient over all listed ingredients must fit
        # the per-meal share of the daily budget, not only each ingredient's own ceiling.
        meal_budget = _meal_budget(portion_result["daily_budget"])
        nutrients = _nutrient_table([a["ingredient"] for a in allowed])
        if uncertain:
            # an unconfirmed item counts with the worst-case nutrient vector of its candidates
            cand_table = _nutrient_table(sorted({c for cs in uncertain.values() for c in cs}))
            nutrients.update({k: v for k, v in
                              ingredient_confirmation.worst_case_nutrients(uncertain, cand_table).items()
                              if k in nutrients})
        vkw = dict(groups=groups, terms=terms, restrict_salt=restrict_salt,
                   meal_budget=meal_budget, nutrients=nutrients)
        # The model is given per-ingredient maxima scaled so that using all of them together
        # fits the meal budget; it then never has to do nutrient arithmetic. The verifier
        # still checks the original ceilings AND the recipe totals, so any genuinely
        # compliant recipe passes.
        joint = {a["ingredient"]: a for a in
                 recipe_verifier.joint_feasible_ceilings(allowed, meal_budget, nutrients)}
        usable_prompt = [{**r, "max_grams": joint[r["ingredient"]]["max_grams"]} for r in usable
                         if joint[r["ingredient"]]["max_grams"] >= 1.0]

        recipe, result, status, feedback, attempts = None, None, "template_fallback", "", 0
        last_issues = []
        # no ingredient survives the joint scaling -> skip the model; the template decides
        for attempts in range(1, (RECIPE_MAX_ATTEMPTS if usable_prompt else 0) + 1):
            completion = groq_client.chat.completions.create(
                messages=_build_recipe_messages(flags, usable_prompt, avoid_names, equipment, cuisine,
                                                time_limit, clinical_warnings, feedback,
                                                meal_budget),
                model=RECIPE_LLM_MODEL,
                # gpt-oss is a reasoning model: hidden reasoning tokens count toward
                # max_tokens. At 900 the reasoning could use the whole budget and return an
                # empty recipe; "low" effort plus 3000 tokens leaves room for the answer.
                max_tokens=RECIPE_MAX_TOKENS,
                reasoning_effort=RECIPE_REASONING_EFFORT,
                temperature=0.6 if attempts == 1 else 0.3,
            )
            candidate = completion.choices[0].message.content or ""
            check = recipe_verifier.verify_recipe(candidate, checked, **vkw)
            if check["ok"]:
                recipe, result = candidate, check
                status = "verified" if attempts == 1 else "verified_after_regeneration"
                break
            last_issues = check["issues"]
            feedback = recipe_verifier.describe_issues(check["issues"])
            app.logger.warning(f"Recipe attempt {attempts} rejected: {feedback}")

        if recipe is None:
            recipe = recipe_verifier.build_template_recipe(allowed, meal_budget=meal_budget,
                                                           nutrients=nutrients)
            if recipe is None:
                return jsonify({"error": "Could not produce a verified recipe: no combination of "
                                          "the permitted ingredients fits both the per-ingredient "
                                          "ceilings and the per-meal nutrient totals (infeasible "
                                          "constraints).",
                                "meal_budget": meal_budget, "portions_used": recs}), 422
            result = recipe_verifier.verify_recipe(recipe, checked, **vkw)
            if not result["ok"]:  # the template must itself pass; refuse rather than return it
                return jsonify({"error": "Template recipe failed verification; no recipe returned."}), 500

        adherence = result["records"]
        patient_id = save_patient_data(patient_data)
        recipe_id = save_recipe(patient_id, recs, recipe) if patient_id else None
        if recipe_id:
            save_recipe_adherence(recipe_id, adherence)

        return jsonify({
            "recipe": recipe,
            "portions_used": recs,
            "input_warnings": portion_result["input_warnings"],
            "adherence": adherence,
            "verification": {
                "method": "deterministic_parser",
                "status": status,
                "attempts": attempts,
                "rejected_issues": [] if status == "verified" else last_issues,
                "recipe_totals": result["totals"],
                "meal_budget": meal_budget,
                "meal_budget_share": MEAL_BUDGET_SHARE,
                "recipe_ceilings": [{"ingredient": k, "max_grams": v["max_grams"]} for k, v in joint.items()],
                "joint_scale_factor": next(iter(joint.values()))["scale_factor"] if joint else None,
                "note": ("Verified: every quantity against its gram ceiling, every food named anywhere in "
                         "the text against the permitted list and the exclusions, and the recipe's "
                         "nutrient totals against the per-meal budget."),
            },
            "exclusions": {"groups": groups, "terms": terms,
                           "excluded_ingredients": portion_result["excluded"]},
            "clinical_warnings": clinical_warnings,
            "disclaimer": DISCLAIMER,
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    print("Starting NutriBiteBot server on http://localhost:5000")
    app.run(debug=True, host="0.0.0.0", port=5000)
