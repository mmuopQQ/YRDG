# YOLOv5-ODConvNeXt
This repo is the implementation for [Deep learning based efficient ship detection from drone-captured images for maritime surveillance - ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0029801823018243).

YOLOv5-ODConvNeXt is an improved version of YOLOv5s for ship detection on drone-captured images. 

<img src="./figures/structure.png" width = "1200"  align=center />

## Install

```bash
git clone https://github.com/chengshuxiao/YOLOv5-ODConvNeXt.git  # clone
cd YOLOv5-ODConvNeXt
pip install -r requirements.txt  # install
```

## Inference with detect.py

A trained YOLOv5-ODConvNeXt model is provided in `checkpoints/yolov5-odconvnext.pt`，the detection results are saved in `runs/detect`

```bash
python detect.py
    --weights checkpoints/yolov5-odconvnext.pt
    --source data/images
    --line-thickness 2
```

Two demo outputs are shown below.

<img src="./runs/detect/exp/ship1.jpg" width = "800"  align=center />

<img src="./runs/detect/exp/ship2.JPG" width = "800"  align=center />

## Train

The configuration of our model is in `models/yolov5-odconvnext.yaml`

```bash
python train.py
    --data data/MyShip3200.yaml
    --cfg models/yolov5-odconvnext.yaml
    --hyp data/hyps/hyp.scratch-low.yaml
    --epoch 500
    --batch-size 32
    --device 0
    --workers 8
```

## One-Click Ablation (64 combinations)

This project now supports full ablation with module switches:

- `p2_head`
- `wbifpn` (weighted BiFPN-Lite fusion)
- `af_head` (anchor-free detection head)
- `tal_assign` (task-aligned assignment)
- `dfl_qfl` (distribution focal regression + quality focal cls)
- `selective_attention` (head-only ECA)

The pipeline auto-generates all `2^6 = 64` combinations (`baseline` included), runs training, writes per-experiment logs, summarizes metrics, and exports the best combo config.

To keep server logs readable, the launcher enables plain logging mode by default (`--plain-log`), which removes noisy tqdm progress bars.

Run everything in one command on server:

```bash
bash scripts/run_ablation.sh
```

Optional: limit combination size for quick test (example: up to 3 modules enabled):

```bash
MAX_COMB_SIZE=3 bash scripts/run_ablation.sh
```

Main outputs:

- plan: `configs/ablation/ablation_plan.csv`
- per-exp logs: `logs/ablation/*.txt`
- per-exp formatted metric tables: `logs/ablation/*_metrics.txt`
- per-exp runs: `runs/ablation/<exp_name>/`
- summary: `outputs/ablation/summary.csv`
- pretty summary: `outputs/ablation/summary_pretty.txt`
- best combo: `outputs/ablation/best_combo.json`
- final exported config: `configs/model/final_best_combo.yaml`
- final structure note: `outputs/ablation/final_best_structure.txt`

## V2 Staged Ablation Pipeline (Recommended)

For more reliable selection than one-shot full combinations, use the staged pipeline:

1. Stage-0: dual baseline multi-seed run (`baseline`, `exp_p2` by default)
2. Stage-1: full-plan quick screen with a single seed
3. Stage-2: top-k combinations multi-seed rerun
4. Stage-3: mean/std aggregation and best combo export

Run with defaults:

```bash
bash scripts/run_v2_pipeline.sh
```

Common overrides:

```bash
FULL_SEEDS=1,2,3 QUICK_SEED=1 TOPK=12 RUN_PROJECT=runs/v2 LOG_DIR=logs/v2 OUTPUT_DIR=outputs/v2 bash scripts/run_v2_pipeline.sh

# V2.2 defaults (recommended)
FULL_SEEDS=1,2,3 QUICK_SEED=1 TOPK=12 RUN_PROJECT=runs/v22 LOG_DIR=logs/v22 OUTPUT_DIR=outputs/v22 bash scripts/run_v2_pipeline.sh
```

Recommended for 7-GPU server:

```bash
NPROC_PER_NODE=7 DEVICE=0,1,2,3,4,5,6 FULL_SEEDS=1,2,3 QUICK_SEED=1 TOPK=12 bash scripts/run_v2_pipeline.sh
```

Promotion gate (auto stop weak stages to save GPU time):

```bash
GATE_ENABLE=1 QUICK_GATE_MIN_DELTA=0.002 QUICK_GATE_STRICT=1 FINAL_GATE_MIN_DELTA=0.008 FINAL_GATE_STRICT=0 bash scripts/run_v2_pipeline.sh
```

Gate score formula is configurable by weights:

```bash
GATE_SCORE_W_MAP95=1.0 GATE_SCORE_W_MAP50=0.0 GATE_SCORE_W_RECALL=0.0 bash scripts/run_v2_pipeline.sh
```

Dry-run (print commands only):

```bash
DRY_RUN=1 bash scripts/run_v2_pipeline.sh
```

V2 outputs:

- quick seeded summary: `outputs/v22/quick_seeded.csv`
- quick aggregated summary: `outputs/v22/quick_agg.csv`
- selected top-k plan: `outputs/v22/topk_plan.csv`
- final seeded summary: `outputs/v22/final_seeded.csv`
- final aggregated summary: `outputs/v22/final_agg.csv`
- final pretty table: `outputs/v22/final_pretty.txt`
- best combo: `outputs/v22/best_combo.json`
- final exported config: `configs/model/final_best_combo.yaml`

## V23 Structural Upgrade Pipeline

V23 focuses on structure-only improvements around the strongest V2.2 base (`wbifpn + af_head + tal_assign`) and adds these switches:

- `wbifpn_depth2`: second weighted fusion depth in neck
- `p2_lite_inject`: lightweight P2 feature injection (without adding a full P2 detect head)
- `c3tr_p5`: replace top P5 neck block with `C3TR`
- `repconv_neck`: apply `RepConv` to neck 3x3 convs only
- `attn_high_only`: apply `C3ECA` only to high-level neck C3 blocks

Generate V23 fixed plan (17 experiments):

```bash
python tools/gen_v23_plan.py --out configs/v23/v23_plan.csv
```

Run the full V23 staged pipeline:

```bash
bash scripts/run_v23.sh
```

Directly run the pipeline core script:

```bash
bash scripts/run_v23_pipeline.sh
```

Common overrides:

```bash
FULL_SEEDS=1,2,3 QUICK_SEED=1 TOPK=6 RUN_PROJECT=runs/v23 LOG_DIR=logs/v23 OUTPUT_DIR=outputs/v23 bash scripts/run_v23.sh
```

V23 outputs:

- plan: `configs/v23/v23_plan.csv`
- quick seeded summary: `outputs/v23/quick_seeded.csv`
- quick aggregated summary: `outputs/v23/quick_agg.csv`
- selected top-k plan: `outputs/v23/topk_plan.csv`
- final seeded summary: `outputs/v23/final_seeded.csv`
- final aggregated summary: `outputs/v23/final_agg.csv`
- final pretty table: `outputs/v23/final_pretty.txt`
- best combo: `outputs/v23/best_combo.json`
- best structure summary: `outputs/v23/final_best_structure.txt`

## Dataset

Link: https://pan.baidu.com/s/1CeNyZZVp6RLDbIEdBikmGQ 

Access Key: `cuc6`

## References

Thanks to their great works.

- [ultralytics/yolov5](https://github.com/ultralytics/yolov5)
- [facebookresearch/ConvNeXt](https://github.com/facebookresearch/ConvNeXt)
- [OSVAI/ODConv](https://github.com/OSVAI/ODConv)
