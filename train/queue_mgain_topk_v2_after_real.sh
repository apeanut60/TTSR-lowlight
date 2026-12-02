#!/bin/bash
# After the v2 LOLv2-Real run finishes epoch 100, train data1 Huawei, then
# data1 Nikon, with the same csfi_lfca_mgain_topk_v2 recipe. Fresh init each
# time. Reuses the existing view symlinks and does not write into data1 or
# into the csfi_lfca_v1 run directories. Does not run Official Test.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
EXP="${SAVE_ROOT:-/root/data/experiments/TTSR-lowlight-block-amend}"
REAL_DIR="$EXP/csfi_lfca_mgain_topk_v2_lolv2_partial_20261127"
REAL_SESSION="${REAL_SESSION:-mgain_v2_real}"
QUEUE_LOG="$EXP/mgain_topk_v2_queue.log"
HUAWEI_VIEW="$EXP/views/data1_huawei"
NIKON_VIEW="$EXP/views/data1_nikon"

mkdir -p "$EXP"

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$QUEUE_LOG"
}

run_finished() {
  local save_dir="$1"
  local log_file="$save_dir/block_amend.log"
  [[ -f "$log_file" ]] && grep -q "val epoch 100" "$log_file" \
    && [[ -f "$save_dir/checkpoint_last.pt" ]]
}

run_camera() {
  local tag="$1"
  local view="$2"
  local preflight_dir="$EXP/preflight_mgain_topk_v2_data1_${tag}"
  local run_name="csfi_lfca_mgain_topk_v2_data1_${tag}_partial_20261127"
  local save_dir="$EXP/$run_name"

  if [[ ! -d "$view/Train/Low" || ! -d "$view/Train/nanobanana_ref" ]]; then
    log "ERROR: existing view is incomplete: $view"
    exit 1
  fi
  if [[ -e "$preflight_dir" ]]; then
    log "ERROR: preflight dir already exists: $preflight_dir"
    exit 1
  fi
  if [[ -e "$save_dir" ]]; then
    log "ERROR: train dir already exists: $save_dir"
    exit 1
  fi

  log "preflight $tag  data=$view"
  DATA="$view" \
  TRAIN_REF=nanobanana_ref \
  TEST_REF=nanobanana_ref \
  SAVE_DIR="$preflight_dir" \
  ALLOW_PARTIAL_COVERAGE=1 \
  INIT_SCOPE=fresh \
  bash -c '
    set -euo pipefail
    source /root/miniconda3/etc/profile.d/conda.sh
    conda activate ttsr
    cd "'"$ROOT"'"
    export TORCH_HOME="${TORCH_HOME:-/root/data/cache/torch}"
    export PYTHONUNBUFFERED=1
    python block_amend_main.py --mode preflight \
      --model_variant csfi_lfca_mgain_topk_v2 \
      --gain_estimator multiscale_spatial_v1 \
      --gain_channels 32,64 \
      --gain_res_blocks 2,2,1 \
      --gain_attn_heads 4 \
      --gain_attn_depth 1 \
      --gain_attn_ffn_expansion 2 \
      --gain_max_tokens 400 \
      --gain_downsample binomial5_stride2 \
      --gain_readout_scale 4 \
      --gain_grid_policy scaled_budget_v1 \
      --matching_mode topk_soft \
      --match_topk 4 \
      --match_temperature 0.1 \
      --match_query_chunk_size 128 \
      --match_transfer_recompute true \
      --dataset_dir "$DATA" \
      --train_ref_subdir "$TRAIN_REF" \
      --test_ref_subdir "$TEST_REF" \
      --save_dir "$SAVE_DIR" \
      --init_scope fresh \
      --allow_partial_coverage \
      --seed 42 \
      --num_gpu 1
  '
  if ! grep -q "Preflight OK" "$preflight_dir/block_amend.log"; then
    log "ERROR: $tag preflight did not finish cleanly"
    exit 1
  fi
  if ! grep -q "model_variant=csfi_lfca_mgain_topk_v2" "$preflight_dir/block_amend.log"; then
    log "ERROR: $tag preflight is not v2"
    exit 1
  fi

  log "train $tag -> $save_dir"
  DATA="$view" \
  TRAIN_REF=nanobanana_ref \
  TEST_REF=nanobanana_ref \
  RUN_NAME="$run_name" \
  SAVE_DIR="$save_dir" \
  ALLOW_PARTIAL_COVERAGE=1 \
  INIT_SCOPE=fresh \
  INIT_CHECKPOINT= \
  bash "$ROOT/train/train_block_amend_mgain_topk_v2.sh"

  if ! run_finished "$save_dir"; then
    log "ERROR: $tag training did not reach epoch 100"
    exit 1
  fi
  log "$tag training finished: $save_dir"
}

log "queue started; waiting for $REAL_SESSION and $REAL_DIR"
log "huawei view=$HUAWEI_VIEW"
log "nikon view=$NIKON_VIEW"

while tmux has-session -t "$REAL_SESSION" 2>/dev/null; do
  sleep 30
done
log "$REAL_SESSION is gone"

if ! run_finished "$REAL_DIR"; then
  log "ERROR: real run is not a finished epoch-100 checkpoint at $REAL_DIR"
  log "data1 training will not start"
  exit 1
fi
log "real finished; starting Huawei then Nikon"

run_camera huawei "$HUAWEI_VIEW"
run_camera nikon "$NIKON_VIEW"
log "queue finished: Huawei then Nikon"
