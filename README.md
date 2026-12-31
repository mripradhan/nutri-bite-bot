---
title: Nutri Bite Bot
emoji: 🥗
colorFrom: green
colorTo: blue
sdk: docker
pinned: false
---

# NutriBiteBot: Ingredient-Level Dietary Portion Ceilings for Patients with HTN, T2DM and CKD

NutriBiteBot is a research prototype that derives 14 clinical features from EHR-style inputs and generates ingredient-level dietary portion ceilings for patients with hypertension (HTN), Type 2 Diabetes (T2DM) and Chronic Kidney Disease (CKD), whether presenting independently or as co-existing conditions. Four ordinal gradient-boosted (XGBoost) classifiers with monotone constraints predict clinically observed outcome-risk proxies (follow-up blood pressure, hyperkalaemia, acute kidney injury, hyperglycaemia) used as stand-ins for sodium, potassium, protein and carbohydrate sensitivity; these are not measured dietary responses. Their severity scores feed a sigmoid portion engine that computes guideline-constrained gram ceilings against a daily nutrient budget grounded in IFCT 2017, and a hierarchy of guideline rules reconciles conflicts across conditions. Allergy exclusions are applied as hard filters, a fridge-photo interface suggests ingredients that the user must confirm, and a bounded LLM generates recipes that a deterministic verifier checks in full (every quantity, every food named anywhere in the text, and the recipe's nutrient totals) before anything is shown.

> **Status and limitations.** The computed gram ceilings have **not** been validated by dietitians and are not shown to be patient-specific safety limits; no patient-outcome data exist. The classifiers are trained retrospectively on MIMIC-IV (a US hospital cohort) and their absolute performance is modest. This software is not a medical device and must not be used to make clinical or dietary decisions. The validation that would be required is set out in [`dietitian_validation_protocol.md`](dietitian_validation_protocol.md).

**Live deployment:** [nutribitebot.vercel.app](https://nutribitebot.vercel.app) (Next.js on Vercel) · Flask API on [Render](https://nutri-bite-bot.onrender.com/api/health)

---

## Table of Contents

1. [Features](#features)
2. [System Architecture](#system-architecture)
3. [Risk Model Architecture](#risk-model-architecture)
4. [Deployment](#deployment)
5. [Running Locally](#running-locally)
6. [Using the App](#using-the-app)
7. [API Reference](#api-reference)
8. [Project Structure](#project-structure)
9. [Troubleshooting](#troubleshooting)
10. [Clinical Guidelines Referenced](#clinical-guidelines-referenced)

---

## Features

- **Outcome-Risk Stratification (ordinal XGBoost)** — Predicts outcome-risk proxies for sodium, potassium, protein and carbohydrate sensitivity from 14 EHR-derived features, trained on observed MIMIC-IV v3.1 outcomes (not measured dietary responses). Mean macro-F1 0.443 and mean macro-AUROC 0.737 on a 74,663-admission held-out test set, above a deterministic guideline-rule baseline (macro-F1 0.349) on every target. Chosen over a tuned TabNet in a tuned-vs-tuned comparison (equal or higher macro-F1 on every target). Absolute performance is modest.
- **Sigmoid Portion Engine** — Converts continuous severity scores into ingredient-specific computed guideline-constrained gram ceilings (not validated safety limits) against a condition-specific daily nutrient budget (stateless per request), grounded in IFCT 2017.
- **Hierarchical Guideline Rules** — Resolves conflicting dietary guidelines across co-existing conditions. Priority: Renal (KDIGO) > Cardiac (AHA/ACC) > Metabolic (ADA).
- **Fridge Scanner with ingredient confirmation** — Upload a fridge photo; a Roboflow detector suggests ingredients. Nothing is used until the user answers each one (yes / one of the look-alike alternatives / not sure / not present). "Not sure" uses the most restrictive limit among the candidates. Evaluated on the detector's own test split and on an independent public dataset, where it transfers poorly (see `artifacts/models/reports/detector_eval/`).
- **Bounded Recipe Generation (Groq / `openai/gpt-oss-120b`)** — Generates recipes strictly within pre-computed per-ingredient gram limits. The ceilings are enforced by the verifier below, not by the prompt alone.
- **Deterministic Whole-Recipe Verifier** — Every generated recipe is read by a rule-based verifier (`recipe_verifier.py`, no LLM): each quantity against its gram ceiling, every food named in the title, list, steps or serving notes against the permitted list and the exclusions, quantities in the steps against the list, salt and high-sodium items, and the recipe's nutrient totals against the per-meal budget. A failing recipe is regenerated (up to a fixed number of attempts) and finally replaced by a template recipe built directly from the ceilings, so an unverified recipe is never returned. It is not a guarantee of clinical safety.
- **Allergy / Preference Exclusions** — Optional hard exclusions (`allergens.py`, `clinical-models/allergen_filter.py`, `allergen_map.json`) applied before portion computation: an excluded ingredient gets a 0 g ceiling, is never proposed as a substitute, and is never offered to the LLM. Resolution is a curated table lookup plus name matching; it does not model cross-reactivity or trace contamination.
- **Missing or implausible clinical inputs** — Age, sex and the three condition flags are required; implausible values are refused. A missing laboratory value gets a guideline value on the risk side (e.g. eGFR 45, or 30 with CKD), never the healthy training median, and the response and UI say which values were assumed (`clinical-models/config/missing_input_policy.json`).
- **Caloric Sufficiency Safeguard** — If a recommendation set would fall below 1,200 kcal, severity is progressively relaxed (protein → carbohydrate → phosphorus, KDIGO-prioritised) until adequacy is restored. Sodium and potassium severity are never relaxed.
- **Optional Local Storage** — Supabase (PostgreSQL) instance for persisting patient data, recipes, and clinical-warning/adherence logs. Gracefully disabled if not configured.

---

## System Architecture

```
[Vercel Frontend (Next.js)]
         |  HTTPS
         v
[Render — Flask API]
    |           |           |
    v           v           v
[XGBoost    [Portion    [Groq LLM]
 risk model] Engine]    (Recipe Gen)
    |           |
    v           v
[IFCT Nutrient DB]   [Roboflow CV API]
         |
         v
[Supabase] ← optional, stores patients + recipes
```

**Stack**

| Layer | Technology | Hosting |
|---|---|---|
| Frontend | Next.js 14, React, Tailwind (`frontend-next/`) | Vercel |
| Backend | Python 3.10+, Flask, Gunicorn | Render |
| ML Model | XGBoost (ordinal, monotone-constrained); TabNet kept as the comparison model | Bundled with the backend |
| Nutritional DB | IFCT 2017 CSV (101 ingredients) | Bundled with the backend |
| Computer Vision | Roboflow API | External API |
| LLM | Groq API (`openai/gpt-oss-120b`) | External API |
| Database | Supabase (PostgreSQL) | Optional / local |

---

## Risk Model Architecture

### Overview

Four independent models are trained, one per clinical sensitivity target. Each takes the same 14-feature input
vector and outputs a 3-class probability distribution (Low / Moderate / High). Revision 4 deploys a tuned
**ordinal XGBoost**: per target, two binary boosters estimate P(y ≥ Moderate) and P(y ≥ High), each with native
monotone constraints (`clinical-models/config/monotonic_constraints.json`), and the class probabilities are
their differences. A tuned TabNet is kept as the comparison model (`artifacts/models_r4/tabnet_tuned`).

### Input Features (14)

| Feature | Description | Clinical Basis |
|---|---|---|
| `age` | Patient age in years | Demographics |
| `sex_male` | Binary sex flag | Demographics |
| `bmi` | Body mass index (kg/m²) | Metabolic |
| `sbp` / `dbp` | Systolic / diastolic BP (mmHg) | AHA/ACC |
| `has_htn` | Hypertension diagnosis flag | AHA/ACC |
| `has_dm` | Type 2 Diabetes flag | ADA 2024 |
| `has_ckd` | Chronic Kidney Disease flag | KDIGO 2024 |
| `serum_sodium` | Serum Na (mEq/L) | AHA/ACC |
| `serum_potassium` | Serum K (mmol/L) | KDIGO 2024 |
| `creatinine` | Serum creatinine (mg/dL) | KDIGO 2024 |
| `egfr` | Estimated GFR (mL/min/1.73m²) | KDIGO 2024 |
| `hba1c` | Glycated haemoglobin (%) | ADA 2024 |
| `fbs` | Fasting blood sugar (mg/dL) | ADA 2024 |

### Output Targets (4)

| Target | Dominant Features | Guideline |
|---|---|---|
| `sodium_sensitivity` | serum Na, SBP, has\_htn | AHA/ACC |
| `potassium_sensitivity` | eGFR, serum K | KDIGO 2024 |
| `protein_restriction` | eGFR, creatinine, has\_ckd | KDIGO 2024 |
| `carb_sensitivity` | HbA1c, FBS, has\_dm | ADA 2024 |

Each model outputs class probabilities `[P(Low), P(Moderate), P(High)]`. A continuous severity score is derived as:

```
severity = 0·P(Low) + 1·P(Moderate) + 2·P(High)   →   s ∈ [0, 2]
```

This score feeds directly into the sigmoid portion engine, preserving sub-threshold severity gradients.

### Preprocessing Pipeline

1. **Input policy** — required inputs and plausible ranges are checked in the API (`missing_input_policy.json`); a missing laboratory value is filled with a conservative guideline value. Inside the model any value still missing is replaced with the training median.
2. **Z-score scaling** — all features standardised (mean 0, std 1)
3. **Per-target monotonic transformer** — isotonic maps enforce physiologically correct feature directionality (e.g. declining eGFR → higher restriction, rising HbA1c → higher carb restriction), with native monotone constraints in the boosters. Monotonicity is checked by ICE sweeps (`artifacts/models/reports/monotonicity/`).
4. **Calibration** — the ordinal boosters are trained on balanced data; a per-target margin shift restores the observed class priors (calibrated ECE 0.010–0.029).

### Attribution

Per-patient attribution is TreeSHAP |contribution| (XGBoost `pred_contribs`). Test-set summaries
(`attribution_summary.py`, seeded 5,000-patient sample per target) put each target's condition flag or key
laboratory value first: sodium — has_htn, SBP; potassium — serum K, creatinine; protein — has_ckd;
carbohydrate — has_dm, FBS.

### Training and Selection

| Parameter | Value |
|---|---|
| Model | XGBoost, ordinal (two cumulative binary boosters per target), native monotone constraints |
| Tuning | Optuna, 25 trials per target per model, mean inner-fold macro-F1; TabNet tuned the same way |
| Selection | tuned-vs-tuned comparison: Nadeau–Bengio corrected CV test, paired bootstrap and DeLong on test, Holm correction |
| Training device | GPU where available |
| Inference device | CPU (Docker), 1 thread |
| Training data | MIMIC-IV v3.1, patient-level `StratifiedGroupKFold` split (no patient in both train and test) |
| Targets | Clinically observed outcomes measured after a 24 h baseline window (hyperkalaemia, AKI, hyperglycaemia, follow-up BP), not rule-derived labels |
| Classes per target | 3 (Low / Moderate / High) |

### Performance (Held-Out Test Split — 74,663 admissions / 32,330 patients)

Deployed XGBoost vs. a deterministic guideline-rule baseline, macro-F1 [95% patient-cluster bootstrap CI].

| Target | XGBoost macro-F1 | Rules macro-F1 | XGBoost AUROC |
|---|---|---|---|
| sodium\_sensitivity | 0.420 [0.413, 0.428] | 0.371 | 0.758 |
| potassium\_sensitivity | 0.424 [0.419, 0.431] | 0.386 | 0.732 |
| protein\_restriction | 0.414 [0.409, 0.420] | 0.321 | 0.678 |
| carb\_sensitivity | 0.513 [0.507, 0.519] | 0.317 | 0.780 |
| **Mean** | **0.443** | **0.349** | **0.737** |

**Tuned TabNet (same split).** Test macro-F1 0.389 / 0.414 / 0.405 / 0.508. XGBoost is equal or higher on every
target, by 0.005–0.032; no target gives TabNet a significant macro-F1 advantage. Protein is a genuine
trade-off: TabNet separates the high-risk class better (high-vs-rest AUROC 0.657 vs 0.611) and has higher
balanced accuracy. Full results: `artifacts/models/reports/hpo/model_comparison_stats.csv`.

Performance is limited by what the 14 admission-time features can predict about later outcomes. Full
methodology and robustness results (measurement-noise sweep, missing-data test, subgroups, missingness,
ceiling sensitivity, deployed-vs-TabNet-vs-rules disagreement analysis) are in `clinical-models/evaluate_model1.py`,
`robustness_test.py`, `missingness_report.py`, `ceiling_sensitivity.py`, `error_propagation_eval.py` and
`disagreement_analysis.py`. Every reported number is listed with its source in `artifacts/numbers_ledger.yaml`
and checked by `scripts/check_numbers.py`.

### Model Artifacts

One portable format shared by training and deployment (`clinical-models/model1_artifacts.py`) — no joblib/sklearn pickles, and a missing file is a hard error rather than a silent fallback:

```
artifacts/models/                          # deployed model (backend recorded in manifest.json)
├── manifest.json                          # provenance, training config, held-out test metrics
├── preprocessing.json                     # feature order, imputer medians, scaler params,
│                                           # per-target isotonic (monotonic) maps, class priors, ordinal shifts
├── xgboost/
│   ├── sodium_sensitivity/
│   │   ├── model_ge1.json                 # P(y >= Moderate) booster
│   │   └── model_ge2.json                 # P(y >= High) booster
│   ├── potassium_sensitivity/  ...
│   ├── protein_restriction/    ...
│   └── carb_sensitivity/       ...        # ~61 MB in total
└── reports/                               # evaluation, robustness, monotonicity, hpo, detector,
                                            # end-to-end, verifier and budget evaluations
artifacts/models_r4/tabnet_tuned/          # comparison model, same layout with tabnet/<target>/network.pt
```

### Recipe Verifier Evaluation

The deployed whole-recipe verifier was exercised through the unmodified `/api/generate-recipe` route over 240
synthetic illustrative profiles (24 profiles x 10 ingredient sets, 72 with exclusions; not MIMIC-IV patients) with
`openai/gpt-oss-120b` (`clinical-models/recipe_verifier_eval_at_scale.py`; results in
`artifacts/models/reports/recipe_verifier_eval_r4/`):

- The model's first draft failed the verifier in 17/240 cases (7.1%, 95% CI 4.5–11.1%), mostly a food not in the ingredient list; no first-draft quantity exceeded its ceiling and no first draft exceeded the meal budget.
- Delivered: 223 verified first time, 17 verified after regeneration, 0 template fallbacks.
- 0/1,389 quantities in delivered recipes exceeded a ceiling and 0 recipes exceeded the meal budget. Because delivered recipes pass the verifier by construction, this is not independent evidence; the independent benchmark is in `clinical-models/benchmark_r4/`.

This is an engineering check that the generator respects the *computed* ceilings. It does not show the ceilings are clinically appropriate: no dietitian rating or outcome data have been collected. See `dietitian_validation_protocol.md`.

---

## Deployment

### Current Setup

| Component | Platform | URL |
|---|---|---|
| Backend (Flask + risk model) | Render | `https://nutri-bite-bot.onrender.com` |
| Frontend (Next.js, `frontend-next/`) | Vercel, production branch `main` | `https://nutribitebot.vercel.app` |

An older Hugging Face Space (`gayathri-27-nutri-bite-bot.hf.space`) still runs a pre-revision model and is not used by the site.

Deploy the backend before, or together with, the frontend: the fridge scanner needs the Revision 4 `/api/detect` response.

### Backend

Needs Python 3.10 or newer (XGBoost 3.2). `requirements.txt` installs a CPU-only XGBoost and no torch, so the API peaks at about 300 MB of memory. The `Dockerfile` builds the same thing as a container on port 7860.

```bash
pip install -r requirements.txt
gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --timeout 120
```

| Environment variable | Purpose |
|---|---|
| `GROQ_API_KEY` | Recipe generation via `openai/gpt-oss-120b` |
| `ROBOFLOW_API_KEY` | Fridge ingredient detection |
| `SUPABASE_URL` | Optional — cloud Supabase instance |
| `SUPABASE_SERVICE_ROLE_KEY` | Optional — cloud Supabase auth |

`GET /api/model-info` reports which model a running backend serves (`model_backend`, `trained`).

### Frontend

The Vercel project's **Root Directory** is `frontend-next`. The API address is `NEXT_PUBLIC_API_BASE`, defaulting to the Render URL (`frontend-next/lib/api.ts`).

```bash
cd frontend-next && npm ci && npm run dev
```

`frontend/` is an older static page that `app.py` serves at `/`; it is not what Vercel deploys.

---

## Running Locally

Supabase is optional — the app is fully functional without it (patient/recipe storage is simply skipped).

### 1. Clone and install

```bash
git clone <repo-url>
cd nutri-bite-bot
pip install -r requirements.txt
```

### 2. Create `.env`

```env
GROQ_API_KEY="your_groq_api_key"
ROBOFLOW_API_KEY="your_roboflow_api_key"

# Optional — leave blank to skip storage
SUPABASE_URL=
SUPABASE_SERVICE_ROLE_KEY=
```

### 3. Run the backend

```bash
python app.py
```

Expected startup output:

```
Loading Model 1 + Model 2 (portion engine) …
============================================================
INITIALIZING MODEL2: PORTION CONTROL SYSTEM
============================================================
✓ Loaded IFCT database with 101 ingredients
✓ Loaded Model1 components from ../artifacts/models
✓ Model2 initialization complete
============================================================
  ✓ 4 targets, 14 features, trained <timestamp> on MIMIC-IV v3.1 (PhysioNet credentialed access)

Loading IFCT nutritional database …
  ✓ IFCT database: 101 ingredients loaded

Starting NutriBiteBot server on http://localhost:5000
```

Open **http://localhost:5000** — the backend serves the frontend SPA directly.

### 4. (Optional) Local Supabase database

If you want local persistent storage, start Supabase with Docker Desktop running:

```bash
npx --yes supabase start
```

Copy the printed `API URL` and `service_role key` into `.env`:

```env
SUPABASE_URL="http://127.0.0.1:54331"
SUPABASE_SERVICE_ROLE_KEY="<printed service_role key>"
```

Restart `app.py`. Stop the containers when done:

```bash
npx --yes supabase stop
```

---

## Using the App

### Phase 1 — Clinical Risk Assessment

Enter the patient's lab values and click **Run Risk Assessment**. The risk model predicts sodium sensitivity, potassium sensitivity, protein restriction, and carbohydrate sensitivity (Low / Moderate / High) with confidence scores and a continuous severity score per nutrient.

| Field | Unit |
|---|---|
| Age | years |
| Sex | Male / Female |
| Has HTN / DM / CKD | checkbox |
| Serum Sodium | mEq/L |
| Serum Potassium | mEq/L |
| Creatinine | mg/dL |
| eGFR | mL/min/1.73m² |
| HbA1c | % |
| FBS | mg/dL |
| SBP / DBP | mmHg |
| BMI | kg/m² |

### Phase 2 — Ingredient Selection

- **Upload a fridge photo** — Roboflow CV detects ingredients and maps them to IFCT automatically.
- **Select manually** — search the 101-ingredient IFCT database.

### Phase 3 — Portions & Recipe

Click **Get Portions** to compute per-ingredient computed gram ceilings (not validated safety limits). Each ingredient is labelled:

| Label | Condition |
|---|---|
| Allowed | g* > 75 g |
| Half Portion | 5 g < g* ≤ 75 g |
| Avoid | g* ≤ 5 g |

Click **Generate Recipe**. The Groq-hosted model generates a recipe that strictly respects every gram limit. Results are saved to Supabase if configured.

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Serves the frontend SPA |
| `POST` | `/api/predict` | Risk assessment (returns `input_warnings` for assumed values) |
| `GET` | `/api/model-info` | Model metadata and accuracy |
| `GET` | `/api/thresholds` | Clinical nutrient reference thresholds |
| `GET` | `/api/ingredients?q=<query>` | Search IFCT ingredient list |
| `POST` | `/api/recommend` | Full pipeline: risk + portions |
| `POST` | `/api/detect` | Fridge image → Roboflow → IFCT |
| `GET` | `/api/allergen-groups` | Allergy / preference groups offered for hard exclusion |
| `POST` | `/api/generate-recipe` | Bounded, verified recipe via Groq LLM |
| `GET` | `/api/health` | Configuration check (whether keys are set and well-formed; never returns a key) |

**`POST /api/predict` payload:**
```json
{
  "age": 68, "sex_male": 1, "has_htn": 1, "has_dm": 1, "has_ckd": 1,
  "serum_sodium": 138, "serum_potassium": 4.2, "creatinine": 1.8,
  "egfr": 52, "hba1c": 7.8, "fbs": 145, "sbp": 148, "dbp": 88, "bmi": 27.4
}
```

**`POST /api/recommend` payload:**
```json
{
  "patient": { "age": 68, "sex_male": 1, ... },
  "ingredients": ["Banana, ripe", "Rice, milled (white)", "Carrot"]
}
```

Both `/api/recommend` and `/api/generate-recipe` return a `clinical_warnings` array —
non-empty only when the caloric-sufficiency safety mechanism fired (projected session
calories fell below 1,200 kcal), logging which constraint's severity was relaxed and by
how much. Sodium and potassium severity are never relaxed by this mechanism.

**`POST /api/generate-recipe` response:**
```json
{
  "recipe": "## Spiced Paneer & Dal Bowl\n...",
  "portions_used": [ { "ingredient": "Paneer", "max_grams": 24.9, "binding_constraint": "phosphorus", ... } ],
  "clinical_warnings": [
    { "constraint": "protein_restriction", "old_severity": 1.8, "new_severity": 1.5,
      "projected_kcal_after": 1240.0, "rationale": "KDIGO 2024: malnutrition risk outweighs CKD progression; protein restriction is the first target to relax." }
  ],
  "adherence": [
    { "ingredient": "Paneer", "max_grams": 24.9, "stated_grams": 25.0, "matched": true,
      "violated": false, "overage_grams": 0.1 }
  ]
}
```
`adherence` is a second, structured-output Groq call that independently extracts what
the recipe text actually says it used and checks it against `max_grams` — the
recipe-writing call is never trusted to have followed its own prompt limits. Both
`clinical_warnings` and `adherence` entries are also logged to Supabase
(`recipes` and `recipe_adherence` tables) when configured.

---

## Project Structure

```
nutri-bite-bot/
├── app.py                        # Flask backend — inference, routing, startup
├── allergens.py                  # Allergy / preference groups and exclusion resolution for the API
├── recipe_verifier.py            # Deterministic recipe verifier (gram ceilings + exclusions)
├── supabase_client.py            # Supabase REST bindings (optional)
├── requirements.txt              # Deployed API (CPU-only XGBoost, no torch)
├── requirements-common.txt       # Shared by the API and training requirements
├── Dockerfile                    # Container build of the API
├── .env                          # API keys — never committed
│
├── frontend/                     # Older static page (served by app.py at /)
│   ├── index.html
│   ├── script.js
│   ├── style.css
│   └── vercel.json
├── frontend-next/                # Next.js/React/TypeScript frontend (actively developed;
│                                  # see remaining_work.md — not yet reconciled with app.py's
│                                  # static-serving, which still points at frontend/)
│
├── artifacts/models/             # Model 1 (deployed XGBoost) portable artifact set — see
│                                  # "Model Artifacts" above for the real layout
│
├── clinical-models/              # Training/evaluation pipeline (not needed to run the app)
│   ├── ifct_database.csv         # IFCT 2017 — 102 Indian food ingredients
│   ├── mimic_extract.py          # Raw MIMIC-IV v3.1 -> cohort parquet (DuckDB)
│   ├── cohort_data.py            # Patient-level split, India reweighting, synthetic ablation
│   ├── train_model1.py           # Model 1 training (XGBoost or TabNet backend)
│   ├── train_model2.py           # Portion engine + caloric-sufficiency validator (Model 2)
│   ├── evaluate_model1.py        # Held-out test metrics, bootstrap CIs, calibration
│   ├── repeated_cv.py            # 5x5 repeated patient-grouped cross-validation
│   ├── robustness_test.py        # Measurement-noise + missing-data robustness comparison
│   ├── test_model2.py            # Portion engine / caloric reconciliation test scenarios
│   ├── baselines_gbm.py          # XGBoost reference models + bootstrap CIs
│   ├── tune_tabnet.py            # TabNet hyper-parameter tuning
│   ├── missingness_report.py     # Missingness / informative-missingness analysis
│   ├── ceiling_sensitivity.py    # Sensitivity of gram ceilings to severity score
│   ├── attribution_summary.py    # attribution summaries (TreeSHAP, or TabNet masks)
│   ├── disagreement_analysis.py  # deployed model vs TabNet vs rules disagreement analysis
│   ├── allergen_filter.py        # Hard exclusions (+ allergen_map.json); tests in test_exclusions.py
│   ├── recipe_adherence_eval.py  # Earlier model-checked adherence experiment
│   ├── recipe_verifier_eval_at_scale.py  # 240-case evaluation of the deployed verifier
│   ├── json_recipe_verifier.py   # Prototype LLM JSON verifier (not deployed; see _prototype/)
│   ├── dietitian_rating_sheet.py # Rating sheet generator for the validation protocol
│   ├── model1_artifacts.py       # Shared artifact read/write format (training <-> deployment)
│   └── output_formatter.py       # Pretty-printer for Model 2 output (manual testing)
│
├── supabase/
│   ├── config.toml
│   └── migrations/               # PostgreSQL schema (patients, recipes, recipe_adherence)
│
├── tests/                        # Backend tests
├── dietitian_validation_protocol.md  # Protocol for clinical validation of the ceilings (no data collected)
└── remaining_work.md             # Repo audit + open items (legacy files, deployment
                                   # questions, manuscript/response-letter status)
```

---

## Troubleshooting

**`ModuleNotFoundError: No module named 'pytorch_tabnet'`**
Only needed for the TabNet comparison model and its analyses. Run `pip install pytorch_tabnet torch` separately, then retry.

**Risk model fails to load on startup**
Ensure `artifacts/models/manifest.json`, `artifacts/models/preprocessing.json`, and each `artifacts/models/xgboost/<target>/{model_ge1,model_ge2}.json` exist and have not been moved — `load_predictor` (`clinical-models/model1_artifacts.py`) reads the backend from the manifest and treats any missing file as a hard error.

**UnicodeEncodeError on Windows at startup**
Set `PYTHONIOENCODING=utf-8` before running: `set PYTHONIOENCODING=utf-8 && python app.py`

**Groq API error during recipe generation**
Check `GROQ_API_KEY` in `.env`. Free-tier keys at https://console.groq.com.

**Roboflow returns no detections**
Ensure `ROBOFLOW_API_KEY` is set and the image is a clear, well-lit photo of raw ingredients. Model: `ingredient-detection-5uzov/5`.

**Backend cold start**
The Render service sleeps when idle, and the first request can take a few minutes. The frontend shows a wake-up notice until it answers.

**Supabase credentials missing (non-fatal)**
`Supabase credentials not found` is a warning, not an error. The app works fully without Supabase; storage is silently skipped.

---

## Clinical Guidelines Referenced

| Guideline | Scope |
|---|---|
| KDIGO 2024 | CKD staging, potassium and protein limits, eGFR thresholds |
| KDOQI 2020 | CKD nutrition — phosphorus and protein |
| AHA/ACC 2017 | Hypertension — sodium limits, BP targets |
| ADA 2024 | Type 2 Diabetes — carbohydrate and glycaemic targets |
