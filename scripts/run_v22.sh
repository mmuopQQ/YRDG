#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

usage() {
  cat <<'EOF'
Usage:
  bash scripts/run_v22.sh [options]

Options:
  --device <ids>         GPU ids, e.g. 0,1,2,3 (default: auto-detect)
  --nproc <n>            torchrun nproc_per_node (default: number of DEVICE ids)
  --full-seeds <list>    multi-seed list for Stage-0/2/3 (default: 1,2,3)
  --quick-seed <seed>    single seed for Stage-1 quick screen (default: 1)
  --topk <k>             keep top-k after quick screen (default: 8)
  --epochs <n>           training epochs per run (default: 500)
  --batch-size <n>       global batch size passed to train.py (default: 224)
  --imgsz <n>            training image size (default: 640)
  --workers <n>          dataloader workers (default: 8)
  --data <path>          dataset yaml (default: data/MyShip3200.yaml)
  --weights <path>       init checkpoint (default: checkpoints/yolov5-odconvnext.pt)
  --max-comb-size <n>    cap enabled module count, -1 means all (default: -1)
  --dry-run              print commands only (no training)
  --stop-on-fail         stop pipeline on first failed experiment
  --detach               run pipeline in background with nohup
  -h, --help             show help

Examples:
  bash scripts/run_v22.sh
  bash scripts/run_v22.sh --device 0,1,2,3 --nproc 4 --topk 8 --detach
EOF
}

detect_gpu_ids() {
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | tr -d ' ' | paste -sd, -
  else
    echo ""
  fi
}

# Runtime output defaults
RUN_PROJECT="${RUN_PROJECT:-runs/v22}"
LOG_DIR="${LOG_DIR:-logs/v22}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/v22}"

# Pipeline controls
FULL_SEEDS="${FULL_SEEDS:-1,2,3}"
QUICK_SEED="${QUICK_SEED:-1}"
TOPK="${TOPK:-8}"
MIN_SUCCESS_SEEDS="${MIN_SUCCESS_SEEDS:-1}"
MAX_COMB_SIZE="${MAX_COMB_SIZE:--1}"
STOP_ON_FAIL="${STOP_ON_FAIL:-0}"
DRY_RUN="${DRY_RUN:-0}"

# Train defaults consumed by scripts/run_single_exp.sh
DATA="${DATA:-data/MyShip3200.yaml}"
HYP_BASE="${HYP_BASE:-data/hyps/hyp.scratch-low.yaml}"
EPOCHS="${EPOCHS:-500}"
BATCH_SIZE="${BATCH_SIZE:-224}"
IMGSZ="${IMGSZ:-640}"
WORKERS="${WORKERS:-8}"
INIT_WEIGHTS="${INIT_WEIGHTS:-checkpoints/yolov5-odconvnext.pt}"

# Gate defaults
GATE_ENABLE="${GATE_ENABLE:-1}"
QUICK_GATE_STRICT="${QUICK_GATE_STRICT:-1}"
FINAL_GATE_STRICT="${FINAL_GATE_STRICT:-0}"

DETACH="0"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --device)
      DEVICE="$2"
      shift 2
      ;;
    --nproc)
      NPROC_PER_NODE="$2"
      shift 2
      ;;
    --full-seeds)
      FULL_SEEDS="$2"
      shift 2
      ;;
    --quick-seed)
      QUICK_SEED="$2"
      shift 2
      ;;
    --topk)
      TOPK="$2"
      shift 2
      ;;
    --epochs)
      EPOCHS="$2"
      shift 2
      ;;
    --batch-size)
      BATCH_SIZE="$2"
      shift 2
      ;;
    --imgsz)
      IMGSZ="$2"
      shift 2
      ;;
    --workers)
      WORKERS="$2"
      shift 2
      ;;
    --data)
      DATA="$2"
      shift 2
      ;;
    --weights)
      INIT_WEIGHTS="$2"
      shift 2
      ;;
    --max-comb-size)
      MAX_COMB_SIZE="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN="1"
      shift
      ;;
    --stop-on-fail)
      STOP_ON_FAIL="1"
      shift
      ;;
    --detach)
      DETACH="1"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1"
      usage
      exit 2
      ;;
  esac
done

if [[ -z "${DEVICE:-}" ]]; then
  DEVICE="$(detect_gpu_ids)"
  if [[ -z "$DEVICE" ]]; then
    DEVICE="0"
  fi
fi

if [[ -z "${NPROC_PER_NODE:-}" ]]; then
  NPROC_PER_NODE="$(awk -F',' '{print NF}' <<< "$DEVICE")"
fi

mkdir -p "$RUN_PROJECT" "$LOG_DIR" "$OUTPUT_DIR"

export RUN_PROJECT
export LOG_DIR
export OUTPUT_DIR
export FULL_SEEDS
export QUICK_SEED
export TOPK
export MIN_SUCCESS_SEEDS
export MAX_COMB_SIZE
export STOP_ON_FAIL
export DRY_RUN
export DATA
export HYP_BASE
export EPOCHS
export BATCH_SIZE
export IMGSZ
export WORKERS
export INIT_WEIGHTS
export DEVICE
export NPROC_PER_NODE
export GATE_ENABLE
export QUICK_GATE_STRICT
export FINAL_GATE_STRICT

echo "[v22] ROOT_DIR=$ROOT_DIR"
echo "[v22] DEVICE=$DEVICE NPROC_PER_NODE=$NPROC_PER_NODE"
echo "[v22] RUN_PROJECT=$RUN_PROJECT LOG_DIR=$LOG_DIR OUTPUT_DIR=$OUTPUT_DIR"
echo "[v22] FULL_SEEDS=$FULL_SEEDS QUICK_SEED=$QUICK_SEED TOPK=$TOPK"
echo "[v22] EPOCHS=$EPOCHS BATCH_SIZE=$BATCH_SIZE IMGSZ=$IMGSZ WORKERS=$WORKERS"
echo "[v22] INIT_WEIGHTS=$INIT_WEIGHTS"
if [[ "$DRY_RUN" = "1" ]]; then
  echo "[v22] DRY_RUN=1 (no training)"
fi

if [[ "$DETACH" = "1" ]]; then
  ts="$(date +%Y%m%d_%H%M%S)"
  bg_log="${LOG_DIR}/pipeline_${ts}.out"
  nohup bash -lc "cd '$ROOT_DIR'; bash scripts/run_v2_pipeline.sh" > "$bg_log" 2>&1 &
  echo "[v22] started in background, pid=$!"
  echo "[v22] log: $bg_log"
  echo "[v22] tail command: tail -f $bg_log"
else
  bash scripts/run_v2_pipeline.sh
fi
