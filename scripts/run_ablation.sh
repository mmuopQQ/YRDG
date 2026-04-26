#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PLAN_CSV="${PLAN_CSV:-configs/ablation/ablation_plan.csv}"
RUN_PROJECT="${RUN_PROJECT:-runs/v22}"
LOG_DIR="${LOG_DIR:-logs/v22}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/v22}"
MAX_COMB_SIZE="${MAX_COMB_SIZE:--1}"
STOP_ON_FAIL="${STOP_ON_FAIL:-0}"

mkdir -p "$LOG_DIR" "$OUTPUT_DIR" "$RUN_PROJECT"

echo "[INFO] Generating ablation plan..."
python tools/gen_ablation_plan.py --out "$PLAN_CSV" --max-comb-size "$MAX_COMB_SIZE"

echo "[INFO] Running experiments from: $PLAN_CSV"
FAILED_LOG="${LOG_DIR}/_failed.txt"
: > "$FAILED_LOG"

line_no=0
while IFS=, read -r exp_name p2_head wbifpn af_head tal_assign dfl_qfl selective_attention enabled_count; do
  line_no=$((line_no + 1))
  if [ "$line_no" -eq 1 ]; then
    continue
  fi

  if [ -z "$exp_name" ]; then
    continue
  fi

  if [ -f "${RUN_PROJECT}/${exp_name}/results.csv" ]; then
    echo "[SKIP] ${exp_name} already finished (results.csv exists)."
    continue
  fi

  echo "[RUN] ${exp_name}"
  set +e
  bash scripts/run_single_exp.sh "$exp_name" "$p2_head" "$wbifpn" "$af_head" "$tal_assign" "$dfl_qfl" "$selective_attention"
  status=$?
  set -e

  if [ "$status" -ne 0 ]; then
    echo "${exp_name},${status}" | tee -a "$FAILED_LOG"
    echo "[WARN] ${exp_name} failed with code ${status}, continue next."
    if [ "$STOP_ON_FAIL" = "1" ]; then
      echo "[ERROR] STOP_ON_FAIL=1, aborting pipeline."
      exit "$status"
    fi
  fi
done < "$PLAN_CSV"

echo "[INFO] Summarizing results..."
python tools/summarize_results.py --plan "$PLAN_CSV" --runs-dir "$RUN_PROJECT" --out "${OUTPUT_DIR}/summary.csv"
python tools/select_best_combo.py --summary "${OUTPUT_DIR}/summary.csv" --out-json "${OUTPUT_DIR}/best_combo.json" --out-txt "${OUTPUT_DIR}/best_combo.txt"
python tools/export_best_structure.py \
  --best-json "${OUTPUT_DIR}/best_combo.json" \
  --generated-model-dir "configs/model/generated" \
  --generated-hyp-dir "configs/hyp/generated" \
  --out-model "configs/model/final_best_combo.yaml" \
  --out-hyp "configs/hyp/final_best_combo.yaml" \
  --out-txt "${OUTPUT_DIR}/final_best_structure.txt"

echo "[DONE] Ablation pipeline complete."
echo "[DONE] Summary: ${OUTPUT_DIR}/summary.csv"
echo "[DONE] Pretty summary: ${OUTPUT_DIR}/summary_pretty.txt"
echo "[DONE] Best combo: ${OUTPUT_DIR}/best_combo.json"
