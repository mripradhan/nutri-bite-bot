# Data sources, licences and what this repository releases

Each source below lists what we use, its licence or access terms, and what this repository and the
supplementary archive contain from it. Anything marked **action needed** must be settled before the Zenodo release.

## MIMIC-IV v3.1 (clinical cohort for the risk model)

- **Source:** Johnson A. et al., MIMIC-IV (version 3.1), PhysioNet. Credentialed access.
- **Terms:** PhysioNet Credentialed Health Data License 1.5.0 and the data use agreement signed by each user.
  Row-level data must not be redistributed.
- **Released here:** code only (`clinical-models/mimic_extract.py`, `cohort_data.py`, training and evaluation scripts) plus
  aggregate results. Counts below 10 are reported as "<10". The cohort parquet, the splits and any per-patient
  output stay local (`data/derived/` is git-ignored).
- **Trained weights: action needed.** PhysioNet's guidance for MIMIC-IV says derived datasets and models should be
  treated as containing sensitive information and, if shared, shared on PhysioNet under the same agreement as the
  source data (checked 2026-12-23; see the MIMIC-IV and Clinical-T5 / ClinicalBERT pages on physionet.org).
  The weights in `artifacts/models/` (deployed XGBoost), `artifacts/models/_legacy_pre_revision*` and
  `artifacts/models_r4/` (tuned TabNet) are trained on MIMIC-IV, and the GitHub repository is public; the
  Hugging Face Space also serves the deployed model. Options, for the authors to decide:
  1. Publish the weights on PhysioNet as a credentialed-access model and remove them from the public repository,
     Space and Zenodo package (keep code, configs, aggregate reports and checksums). Removing them from git
     history needs a history rewrite.
  2. Ask PhysioNet (or the MIMIC team) whether small tabular models on 14 aggregate features may be released
     openly, and keep them public only with that answer in writing.
  Until then, leave the weights out of the Zenodo release.
- **No MIMIC data goes to the language model:** every recipe case sent to Groq is a synthetic profile (the data
  use agreement forbids sending MIMIC data to third-party APIs).
- **Reproduction:** with PhysioNet access, `./run_all.sh`; without it, `./run_all.sh --skip-mimic` regenerates
  everything that does not need the cohort, and `artifacts/mimic_output_checksums.json` (SHA-256 of the MIMIC-derived outputs) covers the rest.

## IFCT 2017 (nutrient values)

- **Source:** Longvah T., Ananthan R., Bhaskarachary K., Venkaiah K. *Indian Food Composition Tables 2017*.
  National Institute of Nutrition (ICMR), Hyderabad.
- **Used:** per-100 g values of 101 foods (`clinical-models/ifct_database.csv`) for energy, protein,
  carbohydrate, sodium, potassium and phosphorus, extracted by `clinical-models/extract_ifct.py`.
- **Terms: action needed.** The book's copyright notice (© 2017 NIN, ICMR) forbids storing or reproducing the
  tables electronically to create a product without NIN's prior written permission. Free access to the PDF is not
  a licence. `clinical-models/ifct_database.csv` (101 foods) is in the public repository and the Docker image.
  Options: request written permission from NIN, Hyderabad (preferred, since the app needs the values); or, for the
  Zenodo package, ship only `extract_ifct.py` and the IFCT food codes so users build the CSV from their own copy.

## Ingredient detector: Roboflow project `ingredient-detection-5uzov`, version 5

- **Source:** Roboflow Universe, workspace `ai-project-pji0a`, project `ingredient-detection-5uzov`, version 5
  (1,260 images: 887 train / 250 valid / 123 test; 26 classes).
- **Licence:** CC BY 4.0 (as listed on the project). Attribute the project and its authors in the paper.
- **Used:** the deployed detector is the project's hosted model (serverless API). Its own test split
  (`rf_test`) is used for the in-distribution evaluation and is **not independent** of the detector.
- **Released here:** cached predictions and ground-truth boxes (`artifacts/models/reports/detector_eval/raw_rf_test.jsonl`),
  class mapping (`clinical-models/config/detector_class_map.json`, including two label spelling fixes) and
  aggregate scores. **Images are not redistributed.**

## Vegetable Object Detection Dataset from Bangladesh (independent detector evaluation)

- **Source:** Mendeley Data, doi:10.17632/gnc4s3z2mf.3 (valid and test splits used: 354 and 352 images).
- **Licence:** CC BY 4.0. Cite the dataset DOI and its authors in the paper.
- **Used:** `bd_valid` to try to choose confidence thresholds (none could be chosen there), `bd_test` as the
  independent test set. Class names were mapped to IFCT foods (`BD_TO_IFCT` in `clinical-models/detector_eval.py`).
  Only partial class overlap with the detector, which the paper must state.
- **Released here:** cached predictions and ground-truth boxes (`raw_bd_valid.jsonl`, `raw_bd_test.jsonl`), the
  mapping and aggregate scores. **Images are not redistributed.** The train split was not downloaded or used.

## Groq-hosted language model (recipe drafts)

- **Model:** `openai/gpt-oss-120b` through the Groq API (as recorded in each run's summary).
- **Released here:** the synthetic cases, the drafts the evaluation scripts logged and their verdicts. No patient
  data is sent to the API: every recipe case is a synthetic profile.
- **Terms: low risk, keep a note.** gpt-oss-120b is released under Apache 2.0. Groq's Services Agreement counts
  data derived from the customer's use as Customer Data; no clause found that restricts publishing outputs, but no
  explicit ownership clause either (checked 2026-12-23, console.groq.com/docs/legal). Publishing the synthetic
  drafts for research is reasonable; re-check the terms at release.

## Material written for this project

- Synthetic profiles and ingredient sets (`clinical-models/recipe_eval_prompts.json`), the
  verifier development cases and, once delivered, the independent benchmark (`clinical-models/benchmark_r4/`,
  written by the co-author and the clinician, not generated) — released under the repository licence.
- Clinician sign-offs (`verify: true` entries in `clinical-models/config/*.json`) are recorded with the name and
  date in the configuration once given.
