#!/bin/bash
# Fresh late-level FGRG queue named v4.2.
# Model stays csfi_fgrg_mgain_topk_v3_latecond. top-k is fixed at 2.
# Order: LOLv2-Real, data1 Huawei, data1 Nikon.
# Each dataset uses its existing v2 split. This script does not resample,
# does not write the source manifests, does not load an old checkpoint,
# and does not run Official Test.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
EXP="${SAVE_ROOT:-/root/data/experiments/TTSR-lowlight-block-amend}"
QUEUE_LOG="$EXP/fgrg_v4.2_queue.log"
LAUNCH="$ROOT/train/train_block_amend_fgrg_latecond.sh"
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

check_preflight() {
  local name="$1"
  local pre="$2"
  local pre_log="$pre/block_amend.log"
  local report="$pre/preflight_split.json"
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
  if ! grep -q "model_variant=csfi_fgrg_mgain_topk_v3_latecond" "$pre_log"; then
    log "ERROR: $name preflight is not the late-level model"
    exit 1
  fi
  if ! grep -q "gain_conditioning=last_level_affine_v1" "$pre_log"; then
    log "ERROR: $name preflight is missing last-level conditioning"
    exit 1
  fi
  "$PYTHON" - "$report" <<'PY'
import json, sys
cfg = json.load(open(sys.argv[1]))["config"]
expected = {
    "model_variant": "csfi_fgrg_mgain_topk_v3_latecond",
    "gain_conditioning": "last_level_affine_v1",
    "match_topk": 2,
    "match_temperature": 0.1,
    "experiment_version": "v4.2",
    "training_recipe": "fgrg_latecond_k2_fresh_v1",
    "init_scope": "fresh",
    "msgrad_w": 0.1,
    "loss_recipe": "l1_msssim_signed_grad2scale_v1",
}

def mismatch(key, value):
    got = cfg.get(key)
    if isinstance(value, float):
        try:
            return abs(float(got) - value) > 1e-12
        except (TypeError, ValueError):
            return True
    return got != value

bad = {k: cfg.get(k) for k, v in expected.items() if mismatch(k, v)}
if bad:
    raise SystemExit("preflight config mismatch: %s" % bad)
if cfg.get("init_checkpoint") not in (None, ""):
    raise SystemExit("preflight has an init checkpoint")
PY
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
    -u NUM_WORKERS -u INIT_CHECKPOINT -u RESUME_CHECKPOINT \
    MATCH_TOPK=2 EXPERIMENT_VERSION=v4.2 \
    TRAINING_RECIPE=fgrg_latecond_k2_fresh_v1 \
    DATA="$data" TRAIN_REF="$train_ref" TEST_REF="$test_ref" \
    SPLIT_DIR="$split" PREFLIGHT_DIR="$pre" SAVE_DIR="$save" \
    PYTHON="$PYTHON" TORCH_HOME="${TORCH_HOME:-/root/data/cache/torch}" \
    bash "$LAUNCH" preflight 2>&1 | tee -a "$QUEUE_LOG"
  check_preflight "$name" "$pre"
  log "preflight ok $name"

  log "train $name -> $save"
  env -u OPTIMIZER_ORDER_PROFILE -u OPTIMIZER_ORDER_EVIDENCE -u ALLOW_PARTIAL_COVERAGE \
    -u NUM_WORKERS -u INIT_CHECKPOINT -u RESUME_CHECKPOINT \
    MATCH_TOPK=2 EXPERIMENT_VERSION=v4.2 \
    TRAINING_RECIPE=fgrg_latecond_k2_fresh_v1 \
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

log "queue start order=LOLv2-Real then Huawei then Nikon recipe=fgrg_latecond_k2_fresh_v1 model=csfi_fgrg_mgain_topk_v3_latecond match_topk=2 experiment_version=v4.2"
log "fresh init; no Official Test; source splits stay read-only"

run_one csfi_fgrg_latecond_v4.2_lolv2_real_20261210 \
  /root/data/datasets/lol-v2-real nanobanana_ref_v2 nanobanana_ref_v3 \
  "$REAL_SPLIT"
run_one csfi_fgrg_latecond_v4.2_data1_huawei_20261210 \
  "$HUAWEI_VIEW" nanobanana_ref nanobanana_ref \
  "$HUAWEI_SPLIT"
run_one csfi_fgrg_latecond_v4.2_data1_nikon_20261210 \
  "$NIKON_VIEW" nanobanana_ref nanobanana_ref \
  "$NIKON_SPLIT"

log "queue finished: LOLv2-Real, Huawei, Nikon"
