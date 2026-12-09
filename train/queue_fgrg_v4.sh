#!/bin/bash
# Fresh FGRG queue: LOLv2-Real, then data1 Huawei, then data1 Nikon.
# The run names say v4. The model and recipe stay csfi_fgrg_mgain_topk_v3.
# Each dataset uses its existing v2 split. This script does not resample,
# does not write the source manifests, and does not run Official Test.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
EXP="${SAVE_ROOT:-/root/data/experiments/TTSR-lowlight-block-amend}"
QUEUE_LOG="$EXP/fgrg_v4_queue.log"
LAUNCH="$ROOT/train/train_block_amend_fgrg_v3.sh"
PYTHON="${PYTHON:-/root/miniconda3/envs/ttsr/bin/python}"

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

require_split() {
  local split="$1"
  if [[ ! -f "$split/split_train.json" || ! -f "$split/split_val.json" ]]; then
    log "ERROR: locked split is missing: $split"
    exit 1
  fi
}

require_absent() {
  local path="$1"
  if [[ -e "$path" ]]; then
    log "ERROR: refusing to overwrite existing path: $path"
    exit 1
  fi
}

run_one() {
  local name="$1"
  local data="$2"
  local train_ref="$3"
  local test_ref="$4"
  local split="$5"
  local save="$EXP/$name"
  local pre="$EXP/${name}_preflight"

  if [[ ! -d "$data" ]]; then
    log "ERROR: dataset directory is missing: $data"
    exit 1
  fi
  require_split "$split"
  require_absent "$pre"
  require_absent "$save"
  if [[ "$pre" == "$save" ]]; then
    log "ERROR: preflight and train directories are the same ($save)"
    exit 1
  fi

  log "preflight $name data=$data split=$split"
  env -u OPTIMIZER_ORDER_PROFILE -u OPTIMIZER_ORDER_EVIDENCE -u ALLOW_PARTIAL_COVERAGE \
    -u NUM_WORKERS \
    DATA="$data" TRAIN_REF="$train_ref" TEST_REF="$test_ref" \
    SPLIT_DIR="$split" PREFLIGHT_DIR="$pre" SAVE_DIR="$save" \
    PYTHON="$PYTHON" TORCH_HOME="${TORCH_HOME:-/root/data/cache/torch}" \
    bash "$LAUNCH" preflight 2>&1 | tee -a "$QUEUE_LOG"
  local pre_log="$pre/block_amend.log"
  if ! grep -q "Preflight OK" "$pre_log"; then
    log "ERROR: $name preflight did not finish cleanly"
    exit 1
  fi
  if ! grep -q "Preflight skips Official Test" "$pre_log"; then
    log "ERROR: $name preflight did not skip Official Test"
    exit 1
  fi
  if ! grep -q "MainNet_from_ckpt=False" "$pre_log"; then
    log "ERROR: $name preflight did not stay on a fresh init"
    exit 1
  fi
  if ! grep -q "model_variant=csfi_fgrg_mgain_topk_v3" "$pre_log"; then
    log "ERROR: $name preflight is not the FGRG recipe"
    exit 1
  fi
  log "preflight ok $name"

  log "train $name -> $save"
  env -u OPTIMIZER_ORDER_PROFILE -u OPTIMIZER_ORDER_EVIDENCE -u ALLOW_PARTIAL_COVERAGE \
    -u NUM_WORKERS \
    DATA="$data" TRAIN_REF="$train_ref" TEST_REF="$test_ref" \
    SPLIT_DIR="$split" PREFLIGHT_DIR="$pre" SAVE_DIR="$save" \
    PYTHON="$PYTHON" TORCH_HOME="${TORCH_HOME:-/root/data/cache/torch}" \
    bash "$LAUNCH" train 2>&1 | tee -a "$QUEUE_LOG"
  if ! run_finished "$save"; then
    log "ERROR: $name did not reach a committed epoch 100"
    exit 1
  fi
  log "$name finished: $save"
}

REAL_SPLIT="$EXP/csfi_lfca_mgain_topk_v2_lolv2_partial_20261127/splits"
HUAWEI_SPLIT="$EXP/csfi_lfca_mgain_topk_v2_data1_huawei_partial_20261127/splits"
NIKON_SPLIT="$EXP/csfi_lfca_mgain_topk_v2_data1_nikon_partial_20261127/splits"
HUAWEI_VIEW="$EXP/views/data1_huawei"
NIKON_VIEW="$EXP/views/data1_nikon"

log "queue start order=LOLv2-Real then Huawei then Nikon recipe=fgrg_fresh_v1 model=csfi_fgrg_mgain_topk_v3"
log "no Official Test; source splits stay read-only"

run_one csfi_fgrg_mgain_topk_v4_lolv2_real_20261208 \
  /root/data/datasets/lol-v2-real nanobanana_ref_v2 nanobanana_ref_v3 \
  "$REAL_SPLIT"
run_one csfi_fgrg_mgain_topk_v4_data1_huawei_20261208 \
  "$HUAWEI_VIEW" nanobanana_ref nanobanana_ref \
  "$HUAWEI_SPLIT"
run_one csfi_fgrg_mgain_topk_v4_data1_nikon_20261208 \
  "$NIKON_VIEW" nanobanana_ref nanobanana_ref \
  "$NIKON_SPLIT"

log "queue finished: LOLv2-Real, Huawei, Nikon"
