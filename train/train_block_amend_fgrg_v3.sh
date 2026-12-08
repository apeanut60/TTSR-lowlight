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
# preflight and train use different output directories. train refuses a
# non-empty directory. Resume and val keep the checkpoint's own config.
# DATA, TRAIN_REF, TEST_REF, SPLIT_DIR and NUM_WORKERS override resume/val
# only when the caller actually set them.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CMD="${1:-}"

user_set() {
    # $1 is a variable name. True only when the caller exported or assigned it.
    [[ -n "${!1+x}" ]]
}

if [[ -z "$CMD" ]]; then
    cat <<EOF
FGRG commands (not started):

  SPLIT_DIR=<fixed split> bash train/train_block_amend_fgrg_v3.sh preflight
  SPLIT_DIR=<fixed split> bash train/train_block_amend_fgrg_v3.sh train
  RESUME_CHECKPOINT=<same-arch pack> bash train/train_block_amend_fgrg_v3.sh resume
  MODEL_PATH=<same-arch pack> bash train/train_block_amend_fgrg_v3.sh val

ALLOW_PARTIAL_COVERAGE is 0 or 1. It applies to preflight and train only
when SPLIT_DIR is unset. An explicit split decides membership.
preflight writes to PREFLIGHT_DIR, not the training directory.
EOF
    exit 0
fi

if [[ -z "${PYTHON:-}" ]]; then
    if [[ -x /root/miniconda3/envs/ttsr/bin/python ]]; then
        PYTHON=/root/miniconda3/envs/ttsr/bin/python
    else
        echo "ERROR: PYTHON is unset and /root/miniconda3/envs/ttsr/bin/python is missing" >&2
        exit 1
    fi
fi
if [[ "$PYTHON" == */* ]]; then
    if [[ ! -x "$PYTHON" ]]; then
        echo "ERROR: Python interpreter not executable: $PYTHON" >&2
        exit 1
    fi
elif ! command -v "$PYTHON" >/dev/null; then
    echo "ERROR: Python interpreter not found: $PYTHON" >&2
    exit 1
fi

cd "$ROOT"
export TORCH_HOME="${TORCH_HOME:-/root/data/cache/torch}"
export PYTHONUNBUFFERED=1

SAVE_ROOT="${SAVE_ROOT:-/root/data/experiments/TTSR-lowlight-block-amend}"
RUN_NAME="${RUN_NAME:-csfi_fgrg_mgain_topk_v3_lolv2_$(date +%Y%m%d_%H%M%S)}"
# Fresh defaults. They are not applied to resume or val unless the caller set
# the same variable before this script started.
FRESH_DATA="${DATA:-/root/data/datasets/lol-v2-real}"
FRESH_TRAIN_REF="${TRAIN_REF:-nanobanana_ref_v2}"
FRESH_TEST_REF="${TEST_REF:-nanobanana_ref_v3}"
TRAIN_DIR="${SAVE_DIR:-$SAVE_ROOT/$RUN_NAME}"
PREFLIGHT_DIR="${PREFLIGHT_DIR:-$SAVE_ROOT/${RUN_NAME}_preflight}"

if [[ "$PREFLIGHT_DIR" == "$TRAIN_DIR" ]]; then
    echo "ERROR: preflight directory and training directory are the same ($TRAIN_DIR)" >&2
    exit 1
fi

FRESH=(
    --model_variant csfi_fgrg_mgain_topk_v3
    --require_model_variant csfi_fgrg_mgain_topk_v3
    --restoration_layout fgrg_interleaved_v1
    --gain_estimator multiscale_spatial_v1
    --gain_grid_policy scaled_budget_v1
    --matching_mode topk_soft
    --match_topk 4
    --match_temperature 0.1
    --match_query_chunk_size 128
    --match_transfer_recompute true
    --msgrad_w 0.1
    --loss_recipe l1_msssim_signed_grad2scale_v1
    --experiment_version v3
    --training_recipe fgrg_fresh_v1
    --dataset_dir "$FRESH_DATA"
    --train_ref_subdir "$FRESH_TRAIN_REF"
    --test_ref_subdir "$FRESH_TEST_REF"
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
    --init_scope fresh
)

SPLIT_ARGS=()
if user_set SPLIT_DIR; then
    if [[ -z "$SPLIT_DIR" || ! -d "$SPLIT_DIR" ]]; then
        echo "ERROR: SPLIT_DIR is set but is not an existing directory: ${SPLIT_DIR:-}" >&2
        exit 1
    fi
    SPLIT_ARGS=(--split_dir "$SPLIT_DIR")
fi

PARTIAL_ARGS=()
if user_set ALLOW_PARTIAL_COVERAGE; then
    case "$ALLOW_PARTIAL_COVERAGE" in
        0) ;;
        1) PARTIAL_ARGS=(--allow_partial_coverage) ;;
        *)
            echo "ERROR: ALLOW_PARTIAL_COVERAGE must be 0 or 1, got '${ALLOW_PARTIAL_COVERAGE}'" >&2
            exit 1
            ;;
    esac
fi

# Overrides that resume and val may forward. Unset variables stay out of argv
# so a fresh default cannot retarget another run.
RESUME_EXTRA=()
if user_set DATA; then
    RESUME_EXTRA+=(--dataset_dir "$DATA")
fi
if user_set TRAIN_REF; then
    RESUME_EXTRA+=(--train_ref_subdir "$TRAIN_REF")
fi
if user_set TEST_REF; then
    RESUME_EXTRA+=(--test_ref_subdir "$TEST_REF")
fi
if user_set NUM_WORKERS; then
    RESUME_EXTRA+=(--num_workers "$NUM_WORKERS")
fi
if user_set SPLIT_DIR; then
    RESUME_EXTRA+=(--split_dir "$SPLIT_DIR")
fi

# Historical Adam order is never the default. Both strings are required
# together, and only resume forwards them.
PROFILE_ARGS=()
if user_set OPTIMIZER_ORDER_PROFILE || user_set OPTIMIZER_ORDER_EVIDENCE; then
    if ! user_set OPTIMIZER_ORDER_PROFILE || ! user_set OPTIMIZER_ORDER_EVIDENCE; then
        echo "ERROR: OPTIMIZER_ORDER_PROFILE and OPTIMIZER_ORDER_EVIDENCE must be set together" >&2
        exit 1
    fi
    PROFILE_ARGS=(
        --optimizer_order_profile "$OPTIMIZER_ORDER_PROFILE"
        --optimizer_order_evidence "$OPTIMIZER_ORDER_EVIDENCE"
    )
fi

case "$CMD" in
  preflight)
    "$PYTHON" -u block_amend_main.py --mode preflight \
        --save_dir "$PREFLIGHT_DIR" \
        "${FRESH[@]}" "${SPLIT_ARGS[@]}" "${PARTIAL_ARGS[@]}"
    ;;
  train)
    "$PYTHON" -u block_amend_main.py --mode train \
        --save_dir "$TRAIN_DIR" \
        "${FRESH[@]}" "${SPLIT_ARGS[@]}" "${PARTIAL_ARGS[@]}"
    ;;
  resume)
    if [[ -z "${RESUME_CHECKPOINT:-}" || ! -f "$RESUME_CHECKPOINT" ]]; then
        echo "ERROR: resume requires an existing same-architecture RESUME_CHECKPOINT" >&2
        exit 1
    fi
    RESUME_DIR="${SAVE_DIR:-$(dirname "$RESUME_CHECKPOINT")}"
    "$PYTHON" -u block_amend_main.py --mode resume \
        --resume_checkpoint "$RESUME_CHECKPOINT" \
        --save_dir "$RESUME_DIR" \
        --require_model_variant csfi_fgrg_mgain_topk_v3 \
        "${RESUME_EXTRA[@]}" "${PROFILE_ARGS[@]}"
    ;;
  val)
    if [[ -z "${MODEL_PATH:-}" || ! -f "$MODEL_PATH" ]]; then
        echo "ERROR: val requires an existing MODEL_PATH" >&2
        exit 1
    fi
    VAL_DIR="${VAL_DIR:-$(dirname "$MODEL_PATH")/val_$(date +%Y%m%d_%H%M%S)}"
    "$PYTHON" -u block_amend_main.py --mode eval --eval_split val \
        --model_path "$MODEL_PATH" \
        --save_dir "$VAL_DIR" \
        --require_model_variant csfi_fgrg_mgain_topk_v3 \
        "${RESUME_EXTRA[@]}"
    ;;
  *)
    echo "ERROR: unknown command '$CMD' (preflight|train|resume|val)" >&2
    exit 1
    ;;
esac
