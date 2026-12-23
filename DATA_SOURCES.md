# Data sources, licences and what this repository releases

Each source below lists what we use, its licence or access terms, and what this repository and the
supplementary archive contain from it. Anything marked **to verify** must be checked before the Zenodo release.

## MIMIC-IV v3.1 (clinical cohort for the risk model)

- **Source:** Johnson A. et al., MIMIC-IV (version 3.1), PhysioNet. Credentialed access.
- **Terms:** PhysioNet Credentialed Health Data License 1.5.0 and the data use agreement signed by each user.
  Row-level data must not be redistributed.
- **Released here:** code only (`clinical-models/mimic_extract.py`, `cohort_data.py`, training and evaluation scripts) plus
  aggregate results. Counts below 10 are reported as "<10". The cohort parquet, the splits and any per-patient
  output stay local (`data/derived/` is git-ignored). Trained model weights are released. They are fitted on
  MIMIC-IV, so **to verify:** that releasing them is consistent with the data use agreement (PhysioNet's guidance on
  sharing models trained on credentialed data).
- **Reproduction:** with PhysioNet access, `./run_all.sh`; without it, `./run_all.sh --skip-mimic` regenerates
  everything that does not need the cohort, and `artifacts/mimic_output_checksums.json` (SHA-256 of the MIMIC-derived outputs) covers the rest.

## IFCT 2017 (nutrient values)

- **Source:** Longvah T., Ananthan R., Bhaskarachary K., Venkaiah K. *Indian Food Composition Tables 2017*.
  National Institute of Nutrition (ICMR), Hyderabad.
- **Used:** per-100 g values of 101 foods (`clinical-models/ifct_database.csv`) for energy, protein,
  carbohydrate, sodium, potassium and phosphorus, extracted by `clinical-models/extract_ifct.py`.
- **Terms: to verify.** The tables are a copyrighted NIN publication. Confirm that redistributing a 101-food
  extract with citation is permitted, or release the extraction script and food codes instead of the values.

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
- Model and API terms apply to the outputs; **to verify** that publishing logged drafts is permitted under the
  provider's terms in force at release time.

## Material written for this project

- Synthetic profiles and ingredient sets (`clinical-models/recipe_eval_prompts.json`), the
  verifier development cases and, once delivered, the independent benchmark (`clinical-models/benchmark_r4/`,
  written by the co-author and the clinician, not generated) — released under the repository licence.
- Clinician sign-offs (`verify: true` entries in `clinical-models/config/*.json`) are recorded with the name and
  date in the configuration once given.
