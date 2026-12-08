#!/usr/bin/env bash
# v3 C0/C1 launcher. The default path is a command name, not a training run.
# `preflight` does not train. Only `execute` trains, and only for the fixed
# 20-epoch Real pair.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export TORCH_HOME="${TORCH_HOME:-/root/data/cache/torch}"
export PYTHONUNBUFFERED=1

CMD="${1:-}"
RUN_DIR="${2:-}"

usage() {
  cat <<'EOF'
Usage:
  bash train/train_block_amend_v3_msgrad_pair.sh test
  bash train/train_block_amend_v3_msgrad_pair.sh preflight  <run_dir>
  bash train/train_block_amend_v3_msgrad_pair.sh execute    <run_dir>
  bash train/train_block_amend_v3_msgrad_pair.sh resume-c0  <run_dir>
  bash train/train_block_amend_v3_msgrad_pair.sh resume-c1  <run_dir>
  bash train/train_block_amend_v3_msgrad_pair.sh summarize  <run_dir>

`test` and `preflight` do not start the 20-epoch run.
`execute` trains C0, then C1, from the same Real internal-val best.
Add --smoke to preflight by editing the python line only when a GPU is free.
EOF
}

if [[ -z "$CMD" ]]; then
  usage
  exit 2
fi

if [[ "$CMD" == "test" ]]; then
  python3 tests/test_multiscale_gradient_loss.py
  python3 tests/test_v3_msgrad_pair.py
  exit 0
fi

if [[ -z "$RUN_DIR" ]]; then
  usage
  exit 2
fi

PY=(python3 -u train/run_v3_msgrad_pair.py "$CMD" --run-dir "$RUN_DIR")
if [[ "${V3_SMOKE:-0}" == "1" && "$CMD" == "preflight" ]]; then
  PY+=(--smoke)
fi
if [[ "${V3_CPU:-0}" == "1" ]]; then
  PY+=(--cpu)
fi
"${PY[@]}"
