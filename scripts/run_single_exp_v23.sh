#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 12 ]; then
  echo "Usage: $0 <exp_name> <p2_head> <wbifpn> <af_head> <tal_assign> <dfl_qfl> <selective_attention> <wbifpn_depth2> <p2_lite_inject> <c3tr_p5> <repconv_neck> <attn_high_only> [seed]"
  exit 2
fi

EXP_NAME="$1"
P2_HEAD="$2"
WBIFPN="$3"
AF_HEAD="$4"
TAL_ASSIGN="$5"
DFL_QFL="$6"
SELECTIVE_ATTENTION="$7"
WBIFPN_DEPTH2="$8"
P2_LITE_INJECT="$9"
C3TR_P5="${10}"
REPCONV_NECK="${11}"
ATTN_HIGH_ONLY="${12}"
SEED="${13:-1}"

RUN_NAME="${EXP_NAME}_s${SEED}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

DATA="${DATA:-data/MyShip3200.yaml}"
HYP_BASE="${HYP_BASE:-data/hyps/hyp.scratch-low.yaml}"
EPOCHS="${EPOCHS:-500}"
BATCH_SIZE="${BATCH_SIZE:-224}"
IMGSZ="${IMGSZ:-640}"
DEVICE="${DEVICE:-0,1,2,3,4,5,6}"
WORKERS="${WORKERS:-8}"
NPROC_PER_NODE="${NPROC_PER_NODE:-7}"
PLAIN_LOG="${PLAIN_LOG:-1}"
IOU_LOSS="${IOU_LOSS:-0}"
REPCONV="${REPCONV:-0}"
INIT_WEIGHTS="${INIT_WEIGHTS:-checkpoints/yolov5-odconvnext.pt}"

RUN_PROJECT="${RUN_PROJECT:-runs/v23}"
LOG_DIR="${LOG_DIR:-logs/v23}"
MODEL_OUT_DIR="${MODEL_OUT_DIR:-configs/model/generated}"
HYP_OUT_DIR="${HYP_OUT_DIR:-configs/hyp/generated}"

CFG_OUT="${MODEL_OUT_DIR}/${EXP_NAME}.yaml"
HYP_OUT="${HYP_OUT_DIR}/${EXP_NAME}.yaml"
LOG_FILE="${LOG_DIR}/${RUN_NAME}.txt"
RUN_DIR="${RUN_PROJECT}/${RUN_NAME}"

mkdir -p "$(dirname "$CFG_OUT")" "$(dirname "$HYP_OUT")" "$LOG_DIR" "$RUN_DIR"

(
  echo "[START] $(date '+%F %T')"
  echo "EXP_NAME=${EXP_NAME}"
  echo "RUN_NAME=${RUN_NAME}"
  echo "SEED=${SEED}"
  echo "FLAGS: p2_head=${P2_HEAD} wbifpn=${WBIFPN} af_head=${AF_HEAD} tal_assign=${TAL_ASSIGN} dfl_qfl=${DFL_QFL} selective_attention=${SELECTIVE_ATTENTION} wbifpn_depth2=${WBIFPN_DEPTH2} p2_lite_inject=${P2_LITE_INJECT} c3tr_p5=${C3TR_P5} repconv_neck=${REPCONV_NECK} attn_high_only=${ATTN_HIGH_ONLY} iou_loss=${IOU_LOSS} repconv=${REPCONV}"

  python tools/build_model_cfg.py \
    --base configs/model/baseline.yaml \
    --hyp-base "$HYP_BASE" \
    --out "$CFG_OUT" \
    --hyp-out "$HYP_OUT" \
    --p2_head "$P2_HEAD" \
    --wbifpn "$WBIFPN" \
    --af_head "$AF_HEAD" \
    --tal_assign "$TAL_ASSIGN" \
    --dfl_qfl "$DFL_QFL" \
    --selective_attention "$SELECTIVE_ATTENTION" \
    --wbifpn_depth2 "$WBIFPN_DEPTH2" \
    --p2_lite_inject "$P2_LITE_INJECT" \
    --c3tr_p5 "$C3TR_P5" \
    --repconv_neck "$REPCONV_NECK" \
    --attn_high_only "$ATTN_HIGH_ONLY" \
    --iou_loss "$IOU_LOSS" \
    --repconv "$REPCONV"

  CMD=(torchrun --nproc_per_node "${NPROC_PER_NODE}" train.py
    --weights "$INIT_WEIGHTS"
    --cfg "$CFG_OUT"
    --data "$DATA"
    --hyp "$HYP_OUT"
    --epochs "$EPOCHS"
    --batch-size "$BATCH_SIZE"
    --imgsz "$IMGSZ"
    --device "$DEVICE"
    --workers "$WORKERS"
    --project "$RUN_PROJECT"
    --name "$RUN_NAME"
    --seed "$SEED"
    --exist-ok)

  if [ "$PLAIN_LOG" = "1" ]; then
    CMD+=(--plain-log)
  fi

  echo "CMD: ${CMD[*]}"
  set +e
  "${CMD[@]}"
  train_status=$?
  set -e

  if [ "$train_status" -eq 0 ]; then
    results_csv="${RUN_DIR}/results.csv"
    metrics_report="${LOG_DIR}/${RUN_NAME}_metrics.txt"
    if [ -f "$results_csv" ]; then
      set +e
      python tools/format_results_table.py --results "$results_csv" --out "$metrics_report"
      report_status=$?
      set -e
      if [ "$report_status" -eq 0 ]; then
        echo "[REPORT] metrics_table=${metrics_report}"
      else
        echo "[WARN] metrics table generation failed for ${EXP_NAME}"
      fi
    else
      echo "[WARN] ${results_csv} not found, skip metrics table generation"
    fi
    echo "[END] $(date '+%F %T') status=success"
  else
    echo "[END] $(date '+%F %T') status=failed code=${train_status}"
  fi

  exit "$train_status"
) 2>&1 | tee "$LOG_FILE"

status=${PIPESTATUS[0]}
exit "$status"
