#!/usr/bin/env bash
# Revision 4: regenerate every model-dependent number in dependency order (Reviewer 2, comments 1, 2, 5).
#
#   ./run_all.sh <stage> [--skip-mimic]
#
# Stages (run in this order; each one only reads what the earlier ones wrote):
#   test        unit/regression tests (no MIMIC needed)
#   train       per-target-constraint retrain of both backends -> artifacts/models_r4/{tabnet,xgboost}
#   hpo         equal-budget Optuna search, XGBoost then TabNet, one target per process (resumable;
#               HPO_TRIALS, default 25) and export of best_configs.json
#   final       tuned winners: artifacts/models_r4/{tabnet,xgboost}_tuned (+ single test evaluation),
#               repeated 3x3 paired CV, test predictions, statistics, monotonicity checks
#   promote     copy a chosen artifact set into the deployed artifacts/models after backing the current
#               one up to artifacts/models/_legacy_pre_revision4/. Needs PROMOTE_FROM=<dir>. Changes what
#               app.py serves by default: run it deliberately, not as part of "all".
#   rescore     test predictions, statistics and monotonicity of the saved tuned models (no refitting)
#   downstream  rescore, then every analysis that reads artifacts/models (the deployed set), in dependency order
#   checksums   SHA-256 of MIMIC-derived row-level outputs (artifacts/mimic_output_checksums.json)
#   all         test train hpo final  (stops before promote; then run promote, downstream, checksums)
#
# --skip-mimic  for people without PhysioNet access: runs only the steps that need no MIMIC-IV data.
# Fixed seeds everywhere (see each script); pinned training deps in requirements-train.txt.
set -euo pipefail
# UTF-8 stdout (the scripts print ✓; Windows would otherwise use cp1252 when output is redirected) and unbuffered logs
export PYTHONUTF8=1 PYTHONUNBUFFERED=1

STAGE="${1:-}"
SKIP_MIMIC=0
[[ "${2:-}" == "--skip-mimic" || "${1:-}" == "--skip-mimic" ]] && SKIP_MIMIC=1
[[ "$STAGE" == "--skip-mimic" ]] && STAGE="${2:-test}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CM="$ROOT/clinical-models"
PY="${PYTHON:-python}"
HPO_TRIALS="${HPO_TRIALS:-25}"
TARGETS="sodium_sensitivity potassium_sensitivity protein_restriction carb_sensitivity"
LOGS="$ROOT/artifacts/logs_r4"
mkdir -p "$LOGS"

run() {  # run <log-name> <command...>   (from clinical-models/, output tee'd to a log)
  local name="$1"; shift
  echo "==> $name: $*"
  (cd "$CM" && "$@") 2>&1 | tee "$LOGS/$name.log"
}

need_mimic() {
  if [[ $SKIP_MIMIC == 1 ]]; then echo "    (skipped: needs MIMIC-IV)"; return 1; fi
  [[ -f "$ROOT/data/derived/cohort_v3.1.parquet" ]] || { echo "missing data/derived/cohort_v3.1.parquet (MIMIC-IV)"; exit 1; }
}

stage_test()  { (cd "$ROOT" && $PY -m pytest tests -q); }

stage_train() { need_mimic || return 0; run train_r4 $PY train_r4_models.py --backend both; }

stage_hpo() {
  need_mimic || return 0
  # XGBoost first: ~4 s per fit on the GPU, so the full budget takes minutes
  for t in $TARGETS; do
    run "hpo_xgboost_${t}" $PY hpo_search.py --model xgboost --target "$t" --n-trials "$HPO_TRIALS"
  done
  # TabNet: ~7-8 min per fit on the laptop GPU. Round-robin, one more trial per target per round, so all
  # four targets always have the same number of trials whenever the run stops. One process at a time
  # (each CUDA process commits ~4 GB; two at once exhaust the Windows commit limit on this laptop).
  # HPO_STOP_AT (local ISO time, e.g. 2026-12-21T09:30): no new trial starts after it. Re-running this
  # stage resumes from the SQLite studies.
  local stop_args=()
  [[ -n "${HPO_STOP_AT:-}" ]] && stop_args=(--stop-at "$HPO_STOP_AT")
  for round in $(seq 1 "$HPO_TRIALS"); do
    for t in $TARGETS; do
      if [[ -n "${HPO_STOP_AT:-}" ]] && [[ "$($PY -c "import datetime as d;print(d.datetime.now()>=d.datetime.fromisoformat('$HPO_STOP_AT'))")" == "True" ]]; then
        echo "reached HPO_STOP_AT=$HPO_STOP_AT before round $round / $t"; break 2
      fi
      (cd "$CM" && $PY hpo_search.py --model tabnet --target "$t" --n-trials "$round" "${stop_args[@]}") \
        2>&1 | tee -a "$LOGS/hpo_tabnet_${t}.log"
    done
  done
  # equal budget: both models' winners are picked from the same number of trials per target
  run hpo_export $PY hpo_search.py --export
}

stage_final() {
  need_mimic || return 0
  local best="$ROOT/artifacts/models/reports/hpo/best_configs.json"
  run train_tuned $PY train_r4_models.py --backend both --configs "$best" --name-suffix _tuned --evaluate-test
  run final_cv $PY hpo_final_eval.py --stage cv --n-repeats 3 --n-folds 3
  run final_preds $PY hpo_final_eval.py --stage preds
  run stats $PY model_comparison_stats.py
  run mono_deployed $PY monotonicity_check.py --model-dir ../artifacts/models --label deployed_tabnet_legacy
  for m in tabnet xgboost tabnet_tuned xgboost_tuned; do
    [[ -d "$ROOT/artifacts/models_r4/$m" ]] && run "mono_$m" $PY monotonicity_check.py --model-dir "../artifacts/models_r4/$m" --label "r4_$m"
  done
}

stage_promote() {
  : "${PROMOTE_FROM:?set PROMOTE_FROM=artifacts/models_r4/<set> (revision 4 deploys xgboost_tuned)}"
  local src="$ROOT/$PROMOTE_FROM" dst="$ROOT/artifacts/models" bak="$ROOT/artifacts/models/_legacy_pre_revision4"
  [[ -f "$src/manifest.json" ]] || { echo "no manifest.json in $src"; exit 1; }
  if [[ ! -d "$bak" ]]; then
    mkdir -p "$bak"
    cp -r "$dst/manifest.json" "$dst/preprocessing.json" "$dst/tabnet" "$bak/"
    echo "backed up the deployed model to $bak"
  fi
  rm -rf "$dst/tabnet" "$dst/xgboost"
  cp -r "$src/"* "$dst/"
  echo "promoted $PROMOTE_FROM -> artifacts/models"
}

stage_downstream() {
  # Revision 4: artifacts/models holds the deployed tuned ordinal XGBoost (promoted from
  # artifacts/models_r4/xgboost_tuned); the tuned TabNet (artifacts/models_r4/tabnet_tuned) is the comparison model.
  # repeated_cv.py (TabNet retrained per fold) and baselines_gbm.py (revision-3 XGBoost reference) describe
  # revision 3's deployed TabNet and are no longer part of this stage: the tuned-vs-tuned comparison comes from
  # stage "final" (hpo_final_eval.py + model_comparison_stats.py), refreshed here by "rescore". The deployed
  # model's repeated CV against the rules (deployed_vs_rules_cv.py) reuses those CV folds.
  local mimic=1; [[ $SKIP_MIMIC == 1 ]] && mimic=0
  if [[ $mimic == 1 ]]; then
    stage_rescore
    run evaluate_model1        $PY evaluate_model1.py --tag v3.1
    run parameter_sensitivity  $PY parameter_sensitivity.py
    run ceiling_sensitivity    $PY ceiling_sensitivity.py --n-patients 3000   # revision 3 sample (Table 9)
    run error_propagation      $PY error_propagation_eval.py
    run tabnet_vs_xgb          $PY tabnet_vs_xgb_downstream.py --tabnet-dir ../artifacts/models_r4/tabnet_tuned \
                                   --xgb-dir ../artifacts/models
    # deployed configuration vs rules on the 3x3 folds of final_cv_scores.csv (rules scored, nothing refitted)
    run deployed_vs_rules_cv   $PY deployed_vs_rules_cv.py
    # revision 3's TabNet-only analyses, now on the deployed model (and TabNet as the comparison arm)
    run robustness             $PY robustness_test.py
    run disagreement           $PY disagreement_analysis.py
    run attribution            $PY attribution_summary.py --max-patients 5000
    run footprint              $PY deployment_footprint.py --repeats 200
  else
    run error_propagation      $PY error_propagation_eval.py --skip-mimic
  fi
  run recipe_total_budget      $PY recipe_total_budget_eval.py
  run usecase_report           $PY usecase_report.py
  run export_supplement        $PY export_supplement_tables.py
  run export_r4_supplement     $PY export_r4_supplement.py
  run export_provenance        $PY export_provenance_tables.py
  run recipe_adequacy          $PY recipe_adequacy_eval.py
  run confirmation_errors      $PY confirmation_error_eval.py   # needs error_propagation first
  run detector_eval_score      $PY detector_eval.py score        # offline, from cached predictions
  run end_to_end               $PY end_to_end_eval.py           # from cached detector predictions
  run export_c34_supplement    $PY export_c34_supplement.py     # tables S7-S13 (C3/C4)
  run check_numbers            $PY ../scripts/check_numbers.py  # every reported number vs its artifact
  # whole-recipe verifier benchmark: the frozen independent set when it exists, else the dev set only
  if [ -f benchmark_r4/FROZEN.json ]; then
    run verifier_benchmark_r4  $PY verifier_benchmark_r4.py run
  else
    run verifier_benchmark_r4  $PY verifier_benchmark_r4.py run --dev-only
  fi
}

stage_rescore() {
  # Test-set predictions, statistics and monotonicity for the saved tuned models (no refitting), so the
  # comparison tables describe exactly the artifact sets that are deployed / compared.
  need_mimic || return 0
  run final_preds $PY hpo_final_eval.py --stage preds
  run stats $PY model_comparison_stats.py
  run mono_deployed $PY monotonicity_check.py --model-dir ../artifacts/models --label deployed_xgboost
  run mono_legacy_tabnet $PY monotonicity_check.py --model-dir ../artifacts/models/_legacy_pre_revision4 \
                                --label deployed_tabnet_legacy
  run mono_tabnet_tuned $PY monotonicity_check.py --model-dir ../artifacts/models_r4/tabnet_tuned --label r4_tabnet_tuned
  # the tuned XGBoost lives in artifacts/models after promotion (byte-identical); same label as before
  run mono_xgboost_tuned $PY monotonicity_check.py --model-dir ../artifacts/models --label r4_xgboost_tuned
}

stage_checksums() { need_mimic || return 0; run checksums $PY mimic_checksums.py; }

case "$STAGE" in
  test|train|hpo|final|promote|rescore|downstream|checksums) "stage_$STAGE" ;;
  all) stage_test; stage_train; stage_hpo; stage_final
       echo "done up to 'final'. Next, deliberately: PROMOTE_FROM=artifacts/models_r4/xgboost_tuned ./run_all.sh promote; ./run_all.sh downstream; ./run_all.sh checksums" ;;
  *) sed -n '2,24p' "$0"; exit 2 ;;
esac
