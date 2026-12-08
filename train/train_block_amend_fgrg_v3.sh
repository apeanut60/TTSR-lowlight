#!/bin/bash
# Fresh FGRG run. Six Frequency-Guided Residual Groups, v3 gradient loss.
# This is not the v3 loss-only C0/C1 adaptation and does not load a v2 trunk.
#
# Usage:
#   bash train/train_block_amend_fgrg_v3.sh preflight
#   bash train/train_block_amend_fgrg_v3.sh train
#   RESUME_CHECKPOINT=/path/checkpoint_last.pt bash train/train_block_amend_fgrg_v3.sh resume
#   MODEL_PATH=/path/checkpoint_best_val_psnr.pt bash train/train_block_amend_fgrg_v3.sh val
#
# train starts a new run directory. It does not resume, does not run Test,
# and does not queue another experiment.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CMD="${1:-}"
DATA="${DATA:-/root/data/datasets/lol-v2-real}"
SAVE_ROOT="${SAVE_ROOT:-/root/data/experiments/TTSR-lowlight-block-amend}"
RUN_NAME="${RUN_NAME:-csfi_fgrg_mgain_topk_v3_lolv2_$(date +%Y%m%d_%H%M%S)}"
SAVE_DIR="${SAVE_DIR:-$SAVE_ROOT/$RUN_NAME}"
TRAIN_REF="${TRAIN_REF:-nanobanana_ref_v2}"
TEST_REF="${TEST_REF:-nanobanana_ref_v3}"
PYTHON="${PYTHON:-python3}"

COMMON=(
    --model_variant csfi_fgrg_mgain_topk_v3
    --restoration_layout fgrg_interleaved_v1
    --gain_estimator multiscale_spatial_v1
    --gain_grid_policy scaled_budget_v1
    --matching_mode topk_soft
    --match_topk 4
    --match_temperature 0.1
    --match_query_chunk_size 128
    --match_transfer_recompute true
    --num_res_blocks 8+8+4+2
    --n_feats 64
    --res_scale 1.0
    --msgrad_w 0.1
    --loss_recipe l1_msssim_signed_grad2scale_v1
    --experiment_version v3
    --training_recipe fgrg_fresh_v1
    --dataset_dir "$DATA"
    --train_ref_subdir "$TRAIN_REF"
    --test_ref_subdir "$TEST_REF"
    --batch_size 4
    --train_crop_size 160
    --lr_rate 1e-4
    --num_epochs 100
    --decay 50
    --gamma 0.5
    --val_ratio 0.1
    --split_seed 42
    --print_every 10
    --val_every 1
    --num_workers 4
    --seed 42
    --num_gpu 1
)

if [[ -z "$CMD" ]]; then
    cat <<EOF
FGRG commands (not started):

  bash train/train_block_amend_fgrg_v3.sh preflight
  bash train/train_block_amend_fgrg_v3.sh train
  RESUME_CHECKPOINT=<same-arch pack> bash train/train_block_amend_fgrg_v3.sh resume
  MODEL_PATH=<same-arch pack> SPLIT_DIR=<that run>/splits bash train/train_block_amend_fgrg_v3.sh val

train uses a new save_dir and --init_scope fresh. It does not load a v2 or
loss-only v3 trunk, does not run Official Test, and does not chain runs.
EOF
    exit 0
fi

source /root/miniconda3/etc/profile.d/conda.sh 2>/dev/null || true
conda activate ttsr 2>/dev/null || true
cd "$ROOT"
export TORCH_HOME="${TORCH_HOME:-/root/data/cache/torch}"
export PYTHONUNBUFFERED=1

case "$CMD" in
  preflight)
    "$PYTHON" -u block_amend_main.py --mode preflight --save_dir "$SAVE_DIR" \
        --init_scope fresh "${COMMON[@]}"
    ;;
  train)
    "$PYTHON" -u block_amend_main.py --mode train --save_dir "$SAVE_DIR" \
        --init_scope fresh "${COMMON[@]}"
    ;;
  resume)
    if [[ -z "${RESUME_CHECKPOINT:-}" || ! -f "$RESUME_CHECKPOINT" ]]; then
        echo "ERROR: resume requires an existing same-architecture RESUME_CHECKPOINT" >&2
        exit 1
    fi
    "$PYTHON" -u block_amend_main.py --mode resume \
        --resume_checkpoint "$RESUME_CHECKPOINT" \
        --save_dir "$(dirname "$RESUME_CHECKPOINT")" \
        "${COMMON[@]}"
    ;;
  val)
    if [[ -z "${MODEL_PATH:-}" || ! -f "$MODEL_PATH" ]]; then
        echo "ERROR: val requires MODEL_PATH" >&2
        exit 1
    fi
    VAL_DIR="${VAL_DIR:-$(dirname "$MODEL_PATH")/val_$(date +%Y%m%d_%H%M%S)}"
    SPLIT_ARGS=()
    if [[ -n "${SPLIT_DIR:-}" ]]; then
        SPLIT_ARGS=(--split_dir "$SPLIT_DIR")
    fi
    "$PYTHON" -u block_amend_main.py --mode eval --eval_split val \
        --model_path "$MODEL_PATH" --save_dir "$VAL_DIR" \
        "${SPLIT_ARGS[@]}" "${COMMON[@]}"
    ;;
  *)
    echo "ERROR: unknown command '$CMD' (preflight|train|resume|val)" >&2
    exit 1
    ;;
esac
