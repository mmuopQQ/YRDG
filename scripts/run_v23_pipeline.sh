#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python}"
PLAN_CSV="${PLAN_CSV:-configs/v23/v23_plan.csv}"
RUN_PROJECT="${RUN_PROJECT:-runs/v23}"
LOG_DIR="${LOG_DIR:-logs/v23}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/v23}"

# Default resource profile for this project (7 GPUs DDP).
NPROC_PER_NODE="${NPROC_PER_NODE:-7}"
DEVICE="${DEVICE:-0,1,2,3,4,5,6}"

# Stage controls
BASELINE_EXPS="${BASELINE_EXPS:-baseline,v23_base}"
QUICK_SEED="${QUICK_SEED:-1}"
FULL_SEEDS="${FULL_SEEDS:-1,2,3}"
TOPK="${TOPK:-6}"
MIN_SUCCESS_SEEDS="${MIN_SUCCESS_SEEDS:-1}"
REQUIRE_ALL_BASELINE_SEEDS="${REQUIRE_ALL_BASELINE_SEEDS:-1}"
REQUIRE_ALL_FINAL_SEEDS="${REQUIRE_ALL_FINAL_SEEDS:-1}"
STOP_ON_FAIL="${STOP_ON_FAIL:-0}"
DRY_RUN="${DRY_RUN:-0}"

# Promotion gate controls
GATE_ENABLE="${GATE_ENABLE:-1}"
GATE_REFERENCE_EXPS="${GATE_REFERENCE_EXPS:-$BASELINE_EXPS}"
GATE_MIN_SUCCESS_SEEDS="${GATE_MIN_SUCCESS_SEEDS:-1}"
GATE_SCORE_W_MAP95="${GATE_SCORE_W_MAP95:-1.0}"
GATE_SCORE_W_MAP50="${GATE_SCORE_W_MAP50:-0.10}"
GATE_SCORE_W_RECALL="${GATE_SCORE_W_RECALL:-0.25}"
QUICK_GATE_MIN_DELTA="${QUICK_GATE_MIN_DELTA:-0.002}"
QUICK_GATE_STRICT="${QUICK_GATE_STRICT:-1}"
FINAL_GATE_MIN_DELTA="${FINAL_GATE_MIN_DELTA:-0.006}"
FINAL_GATE_STRICT="${FINAL_GATE_STRICT:-0}"

export NPROC_PER_NODE DEVICE

mkdir -p "$RUN_PROJECT" "$LOG_DIR" "$OUTPUT_DIR" "$(dirname "$PLAN_CSV")"
FAILED_LOG="${LOG_DIR}/_failed_v23.txt"
: > "$FAILED_LOG"

contains_csv_item() {
  local item="$1"
  local csv="$2"
  local token
  IFS=',' read -r -a _tokens <<< "$csv"
  for token in "${_tokens[@]}"; do
    token="${token//[[:space:]]/}"
    if [ "$item" = "$token" ]; then
      return 0
    fi
  done
  return 1
}

is_valid_results_csv() {
  local f="$1"
  if [ ! -s "$f" ]; then
    return 1
  fi
  local n
  n=$(wc -l < "$f" || echo 0)
  [ "$n" -gt 1 ]
}

run_one_exp_seed() {
  local exp_name="$1"
  local p2_head="$2"
  local wbifpn="$3"
  local af_head="$4"
  local tal_assign="$5"
  local dfl_qfl="$6"
  local selective_attention="$7"
  local wbifpn_depth2="$8"
  local p2_lite_inject="$9"
  local c3tr_p5="${10}"
  local repconv_neck="${11}"
  local attn_high_only="${12}"
  local seed="${13}"

  local run_name="${exp_name}_s${seed}"
  local results_csv="${RUN_PROJECT}/${run_name}/results.csv"

  if is_valid_results_csv "$results_csv"; then
    echo "[SKIP] ${run_name} already finished (valid results.csv exists)."
    return 0
  fi

  if [ "$DRY_RUN" = "1" ]; then
    echo "[DRY-RUN] scripts/run_single_exp_v23.sh ${exp_name} ${p2_head} ${wbifpn} ${af_head} ${tal_assign} ${dfl_qfl} ${selective_attention} ${wbifpn_depth2} ${p2_lite_inject} ${c3tr_p5} ${repconv_neck} ${attn_high_only} ${seed}"
    return 0
  fi

  set +e
  bash scripts/run_single_exp_v23.sh \
    "$exp_name" "$p2_head" "$wbifpn" "$af_head" "$tal_assign" "$dfl_qfl" "$selective_attention" \
    "$wbifpn_depth2" "$p2_lite_inject" "$c3tr_p5" "$repconv_neck" "$attn_high_only" "$seed"
  local status=$?
  set -e

  if [ "$status" -ne 0 ]; then
    echo "${run_name},${status}" | tee -a "$FAILED_LOG"
    echo "[WARN] ${run_name} failed with code ${status}."
    if [ "$STOP_ON_FAIL" = "1" ]; then
      echo "[ERROR] STOP_ON_FAIL=1, aborting pipeline."
      exit "$status"
    fi
  fi

  return "$status"
}

run_plan_with_seeds() {
  local plan_file="$1"
  local seeds_csv="$2"
  local filter_csv="${3:-}"

  local line_no=0
  local exp_name p2_head wbifpn af_head tal_assign dfl_qfl selective_attention wbifpn_depth2 p2_lite_inject c3tr_p5 repconv_neck attn_high_only enabled_count

  while IFS=, read -r exp_name p2_head wbifpn af_head tal_assign dfl_qfl selective_attention wbifpn_depth2 p2_lite_inject c3tr_p5 repconv_neck attn_high_only enabled_count; do
    line_no=$((line_no + 1))
    if [ "$line_no" -eq 1 ]; then
      continue
    fi

    exp_name="${exp_name//$'\r'/}"
    if [ -z "$exp_name" ]; then
      continue
    fi

    if [ -n "$filter_csv" ] && ! contains_csv_item "$exp_name" "$filter_csv"; then
      continue
    fi

    IFS=',' read -r -a seed_arr <<< "$seeds_csv"
    for seed in "${seed_arr[@]}"; do
      seed="${seed//[[:space:]]/}"
      if [ -z "$seed" ]; then
        continue
      fi
      echo "[RUN] exp=${exp_name} seed=${seed}"
      run_one_exp_seed "$exp_name" "$p2_head" "$wbifpn" "$af_head" "$tal_assign" "$dfl_qfl" "$selective_attention" "$wbifpn_depth2" "$p2_lite_inject" "$c3tr_p5" "$repconv_neck" "$attn_high_only" "$seed"
    done
  done < "$plan_file"
}

run_stage_gate() {
  local stage_label="$1"
  local summary_csv="$2"
  local ref_summary_csv="$3"
  local min_delta="$4"
  local strict_mode="$5"
  local out_json="$6"

  if [ "$GATE_ENABLE" != "1" ]; then
    echo "[GATE:${stage_label}] disabled (GATE_ENABLE=${GATE_ENABLE})."
    return 0
  fi

  if [ "$DRY_RUN" = "1" ]; then
    echo "[DRY-RUN] skip gate ${stage_label}: summary=${summary_csv} ref=${ref_summary_csv} min_delta=${min_delta}"
    return 0
  fi

  set +e
  "$PYTHON_BIN" tools/evaluate_stage_gate.py \
    --summary "$summary_csv" \
    --reference-summary "$ref_summary_csv" \
    --reference-exps "$GATE_REFERENCE_EXPS" \
    --exclude-references \
    --min-delta "$min_delta" \
    --min-success-seeds "$GATE_MIN_SUCCESS_SEEDS" \
    --w-map95 "$GATE_SCORE_W_MAP95" \
    --w-map50 "$GATE_SCORE_W_MAP50" \
    --w-recall "$GATE_SCORE_W_RECALL" \
    --label "$stage_label" \
    --out-json "$out_json"
  local gate_status=$?
  set -e

  if [ "$gate_status" -ne 0 ]; then
    echo "[WARN] Gate failed at stage=${stage_label} (strict=${strict_mode})."
    if [ "$strict_mode" = "1" ]; then
      echo "[ERROR] Strict gate enabled. Stop pipeline to save GPU time."
      exit 20
    fi
  fi
}

echo "[V23] Generating fixed V23 plan..."
"$PYTHON_BIN" tools/gen_v23_plan.py --out "$PLAN_CSV"

echo "[V23] Resource profile: NPROC_PER_NODE=${NPROC_PER_NODE}, DEVICE=${DEVICE}"

echo "[V23] Stage-0 references (multi-seed): ${BASELINE_EXPS} seeds=${FULL_SEEDS}"
run_plan_with_seeds "$PLAN_CSV" "$FULL_SEEDS" "$BASELINE_EXPS"

echo "[V23] Stage-0 seeded summary..."
BASE_SUMMARY_CMD=(
  "$PYTHON_BIN" tools/summarize_seeded_results.py
  --plan "$PLAN_CSV"
  --runs-dir "$RUN_PROJECT"
  --seeds "$FULL_SEEDS"
  --out-seed "${OUTPUT_DIR}/stage0_seeded.csv"
  --out-agg "${OUTPUT_DIR}/stage0_agg.csv"
  --out-pretty "${OUTPUT_DIR}/stage0_pretty.txt"
  --topk "$TOPK"
)
if [ "$REQUIRE_ALL_BASELINE_SEEDS" = "1" ]; then
  BASE_SUMMARY_CMD+=(--require-all-seeds)
fi
"${BASE_SUMMARY_CMD[@]}"

echo "[V23] Stage-1 quick screen (single seed=${QUICK_SEED})"
run_plan_with_seeds "$PLAN_CSV" "$QUICK_SEED"

echo "[V23] Stage-1 summary + top-k selection..."
"$PYTHON_BIN" tools/summarize_seeded_results.py \
  --plan "$PLAN_CSV" \
  --runs-dir "$RUN_PROJECT" \
  --seeds "$QUICK_SEED" \
  --out-seed "${OUTPUT_DIR}/quick_seeded.csv" \
  --out-agg "${OUTPUT_DIR}/quick_agg.csv" \
  --out-pretty "${OUTPUT_DIR}/quick_pretty.txt" \
  --topk "$TOPK"

"$PYTHON_BIN" tools/select_topk_plan.py \
  --agg "${OUTPUT_DIR}/quick_agg.csv" \
  --plan "$PLAN_CSV" \
  --out "${OUTPUT_DIR}/topk_plan.csv" \
  --topk "$TOPK" \
  --min-success-seeds "$MIN_SUCCESS_SEEDS"

run_stage_gate \
  "quick" \
  "${OUTPUT_DIR}/quick_agg.csv" \
  "${OUTPUT_DIR}/quick_agg.csv" \
  "$QUICK_GATE_MIN_DELTA" \
  "$QUICK_GATE_STRICT" \
  "${OUTPUT_DIR}/quick_gate.json"

echo "[V23] Stage-2 top-k multi-seed rerun: seeds=${FULL_SEEDS}"
run_plan_with_seeds "${OUTPUT_DIR}/topk_plan.csv" "$FULL_SEEDS"

echo "[V23] Stage-3 final seeded summary..."
SUMMARY_CMD=(
  "$PYTHON_BIN" tools/summarize_seeded_results.py
  --plan "${OUTPUT_DIR}/topk_plan.csv"
  --runs-dir "$RUN_PROJECT"
  --seeds "$FULL_SEEDS"
  --out-seed "${OUTPUT_DIR}/final_seeded.csv"
  --out-agg "${OUTPUT_DIR}/final_agg.csv"
  --out-pretty "${OUTPUT_DIR}/final_pretty.txt"
  --topk "$TOPK"
)
if [ "$REQUIRE_ALL_FINAL_SEEDS" = "1" ]; then
  SUMMARY_CMD+=(--require-all-seeds)
fi
"${SUMMARY_CMD[@]}"

run_stage_gate \
  "final" \
  "${OUTPUT_DIR}/final_agg.csv" \
  "${OUTPUT_DIR}/stage0_agg.csv" \
  "$FINAL_GATE_MIN_DELTA" \
  "$FINAL_GATE_STRICT" \
  "${OUTPUT_DIR}/final_gate.json"

echo "[V23] Stage-4 selecting best combo + exporting structure..."
"$PYTHON_BIN" tools/select_best_combo.py \
  --summary "${OUTPUT_DIR}/final_agg.csv" \
  --out-json "${OUTPUT_DIR}/best_combo.json" \
  --out-txt "${OUTPUT_DIR}/best_combo.txt"

"$PYTHON_BIN" tools/export_best_structure.py \
  --best-json "${OUTPUT_DIR}/best_combo.json" \
  --generated-model-dir "configs/model/generated" \
  --generated-hyp-dir "configs/hyp/generated" \
  --out-model "configs/model/final_best_combo.yaml" \
  --out-hyp "configs/hyp/final_best_combo.yaml" \
  --out-txt "${OUTPUT_DIR}/final_best_structure.txt"

echo "[DONE] V23 staged pipeline complete."
echo "[DONE] Plan: ${PLAN_CSV}"
echo "[DONE] Quick summary: ${OUTPUT_DIR}/quick_agg.csv"
echo "[DONE] Final summary: ${OUTPUT_DIR}/final_agg.csv"
echo "[DONE] Best combo: ${OUTPUT_DIR}/best_combo.json"
