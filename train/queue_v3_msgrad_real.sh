#!/bin/bash
# v3 Real pair, fixed order: C0 (msgrad_w=0) then C1 (msgrad_w=0.1).
# 20 adapt epochs each, constant lr 1e-5, derived from the Real
# internal-val best (epoch 95). Does not run Official Test, short_ft,
# Huawei, Nikon, or any other dataset.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
EXP="${SAVE_ROOT:-/root/data/experiments/TTSR-lowlight-block-amend}"
RUN_DIR="${RUN_DIR:-$EXP/v3_msgrad_real_20261202}"
QUEUE_LOG="${QUEUE_LOG:-$EXP/v3_msgrad_real_queue.log}"

mkdir -p "$EXP"
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$QUEUE_LOG"; }

C0_START="$RUN_DIR/C0_control/checkpoint_start.pt"
C1_START="$RUN_DIR/C1_msgrad/checkpoint_start.pt"
C0_DONE="$RUN_DIR/C0_control/val_metrics_adapt_00020.json"
C1_DONE="$RUN_DIR/C1_msgrad/val_metrics_adapt_00020.json"

source /root/miniconda3/etc/profile.d/conda.sh
conda activate ttsr
cd "$ROOT"
export TORCH_HOME="${TORCH_HOME:-/root/data/cache/torch}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export PYTHONUNBUFFERED=1

run_py() {
  log "python $*"
  python3 -u "$@" 2>&1 | tee -a "$QUEUE_LOG"
}

log "queue start recipe=v3_msgrad_adapt20_v1 order=C0_control then C1_msgrad epochs=20 lr=1e-5"
log "run_dir=$RUN_DIR"
log "python=$(command -v python3)"

if [[ -f "$C0_DONE" && -f "$C1_DONE" ]]; then
  log "both arms already have adapt epoch 20; summarizing only"
  run_py train/run_v3_msgrad_pair.py summarize --run-dir "$RUN_DIR"
  log "queue finished"
  exit 0
fi

if [[ -f "$C0_START" && -f "$C1_START" ]]; then
  log "continue from existing start checkpoints; C0 then C1"
  run_py train/run_v3_msgrad_pair.py continue --run-dir "$RUN_DIR"
  log "queue finished"
  exit 0
fi

if [[ -e "$RUN_DIR/C0_control" || -e "$RUN_DIR/C1_msgrad" ]]; then
  log "ERROR: arm dirs exist without both start checkpoints"
  exit 1
fi

log "preflight"
run_py train/run_v3_msgrad_pair.py preflight --run-dir "$RUN_DIR"

log "execute C0 then C1"
run_py train/run_v3_msgrad_pair.py execute --run-dir "$RUN_DIR"

log "queue finished"
