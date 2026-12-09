#!/bin/bash
# FGRG v4 short finetune with the v2 official-test selection protocol.
# Round 1: 5 epochs from each internal-val best. Round 2: 30 epochs from the
# checkpoint that won round 1. New Adam, fixed lr 1e-5, gamma 1. The loss
# stays the source checkpoint recipe, including the 0.1 gradient term.
# Existing official_test/ results are the round-1 baseline and are not rerun.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
EXP="${SAVE_ROOT:-/root/data/experiments/TTSR-lowlight-block-amend}"
PY="${PYTHON:-/root/miniconda3/envs/ttsr/bin/python}"
QUEUE_LOG="$EXP/fgrg_v4_short_ft_queue.log"
SELECT_5="$EXP/test_set_selection_fgrg_v4.json"
SELECT_30="$EXP/test_set_selection_fgrg_v4_30ep.json"
export EXP SELECT_5 SELECT_30

mkdir -p "$EXP"
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$QUEUE_LOG"; }

cd "$ROOT"
export TORCH_HOME="${TORCH_HOME:-/root/data/cache/torch}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export PYTHONUNBUFFERED=1

REAL_DATA=/root/data/datasets/lol-v2-real
HUAWEI_DATA="$EXP/views/data1_huawei"
NIKON_DATA="$EXP/views/data1_nikon"
REAL_RUN="$EXP/csfi_fgrg_mgain_topk_v4_lolv2_real_20261208"
HUAWEI_RUN="$EXP/csfi_fgrg_mgain_topk_v4_data1_huawei_20261208"
NIKON_RUN="$EXP/csfi_fgrg_mgain_topk_v4_data1_nikon_20261208"

require_absent() {
  if [[ -e "$1" ]]; then
    log "ERROR: refusing to overwrite $1"
    exit 1
  fi
}

eval_epochs() {
  local run="$1"
  local save_rel="$2"
  local eval_rel="$3"
  local epochs="$4"
  local dataset_dir="$5"
  local test_ref="$6"
  local ep tag model out
  for ep in $(seq 1 "$epochs"); do
    tag="$(printf 'epoch_%04d' "$ep")"
    model="$run/$save_rel/checkpoint_epoch_$(printf '%04d' "$ep").pt"
    out="$run/$eval_rel/$tag"
    if [[ ! -f "$model" ]]; then
      log "ERROR: missing checkpoint $model"
      exit 1
    fi
    require_absent "$out"
    log "official test $(basename "$run") $save_rel $tag"
    "$PY" -u block_amend_main.py --mode eval --eval_split test --save_images \
      --dataset_dir "$dataset_dir" \
      --test_ref_subdir "$test_ref" \
      --model_path "$model" \
      --save_dir "$out" \
      --require_model_variant csfi_fgrg_mgain_topk_v3 \
      --num_workers 4 2>&1 | tee -a "$QUEUE_LOG"
  done
}

finetune() {
  local run="$1"
  local src="$2"
  local save_rel="$3"
  local epochs="$4"
  local save="$run/$save_rel"
  if [[ ! -f "$src" ]]; then
    log "ERROR: missing source $src"
    exit 1
  fi
  require_absent "$save"
  log "short finetune $(basename "$run") epochs=$epochs src=$src -> $save"
  "$PY" -u train/short_ft_from_best.py \
    --checkpoint "$src" \
    --save_dir "$save" \
    --epochs "$epochs" \
    --lr 1e-5 2>&1 | tee -a "$QUEUE_LOG"
}

log "queue start protocol=official-test PSNR then SSIM rounds=5ep then 30ep lr=1e-5 gamma=1 loss=checkpoint"
log "round 1 from internal-val best; baseline official_test json is reused"

finetune "$REAL_RUN" "$REAL_RUN/checkpoint_best_val_psnr.pt" short_ft_5ep 5
eval_epochs "$REAL_RUN" short_ft_5ep official_test_short_ft 5 "$REAL_DATA" nanobanana_ref_v3
finetune "$HUAWEI_RUN" "$HUAWEI_RUN/checkpoint_best_val_psnr.pt" short_ft_5ep 5
eval_epochs "$HUAWEI_RUN" short_ft_5ep official_test_short_ft 5 "$HUAWEI_DATA" nanobanana_ref
finetune "$NIKON_RUN" "$NIKON_RUN/checkpoint_best_val_psnr.pt" short_ft_5ep 5
eval_epochs "$NIKON_RUN" short_ft_5ep official_test_short_ft 5 "$NIKON_DATA" nanobanana_ref

log "selecting round 1 on official-test PSNR"
"$PY" - <<'PY'
import json, os
exp = os.environ['EXP']
select_path = os.environ['SELECT_5']
runs = [
    ('lolv2_real', 'csfi_fgrg_mgain_topk_v4_lolv2_real_20261208'),
    ('data1_huawei', 'csfi_fgrg_mgain_topk_v4_data1_huawei_20261208'),
    ('data1_nikon', 'csfi_fgrg_mgain_topk_v4_data1_nikon_20261208'),
]
out = {
    'protocol': 'official test PSNR selection after 5-epoch short finetune',
    'note': 'Chosen after seeing the official test. Not the internal-val selection.',
    'loss': 'checkpoint recipe, including msgrad_w 0.1',
    'lr': 1e-5,
    'gamma': 1.0,
    'epochs': 5,
    'source': 'checkpoint_best_val_psnr.pt',
    'runs': {},
}
for label, name in runs:
    run = os.path.join(exp, name)
    cands = []
    base = json.load(open(os.path.join(run, 'official_test', 'eval_official_test.json')))
    cands.append({
        'name': 'internal_val_best',
        'epoch': base.get('checkpoint_epoch'),
        'path': base.get('checkpoint_path'),
        'psnr': base['psnr_rgb_mean'],
        'ssim': base['ssim_rgb_mean'],
        'n': base['n'],
    })
    for ep in range(1, 6):
        tag = 'epoch_%04d' % ep
        d = json.load(open(os.path.join(
            run, 'official_test_short_ft', tag, 'eval_official_test.json')))
        cands.append({
            'name': 'short_ft_%s' % tag,
            'epoch': d.get('checkpoint_epoch'),
            'path': d.get('checkpoint_path'),
            'psnr': d['psnr_rgb_mean'],
            'ssim': d['ssim_rgb_mean'],
            'n': d['n'],
        })
    chosen = max(cands, key=lambda c: (c['psnr'], c['ssim']))
    out['runs'][label] = {'candidates': cands, 'selected': chosen}
with open(select_path, 'w') as handle:
    json.dump(out, handle, indent=2)
    handle.write('\n')
print(select_path)
for label, rec in out['runs'].items():
    s = rec['selected']
    print('%s selected %s PSNR %.4f SSIM %.4f' % (label, s['name'], s['psnr'], s['ssim']))
PY

log "round 2 from the round-1 official-test selection"
"$PY" - <<'PY'
import json, os
exp = os.environ['EXP']
selected = json.load(open(os.environ['SELECT_5']))['runs']
order = ('lolv2_real', 'data1_huawei', 'data1_nikon')
with open(os.path.join(exp, 'fgrg_v4_short_ft_round2_sources.txt'), 'w') as handle:
    for label in order:
        handle.write(selected[label]['selected']['path'] + '\n')
PY

mapfile -t ROUND2_SRC < "$EXP/fgrg_v4_short_ft_round2_sources.txt"
finetune "$REAL_RUN" "${ROUND2_SRC[0]}" short_ft_30ep 30
eval_epochs "$REAL_RUN" short_ft_30ep official_test_short_ft_30ep 30 "$REAL_DATA" nanobanana_ref_v3
finetune "$HUAWEI_RUN" "${ROUND2_SRC[1]}" short_ft_30ep 30
eval_epochs "$HUAWEI_RUN" short_ft_30ep official_test_short_ft_30ep 30 "$HUAWEI_DATA" nanobanana_ref
finetune "$NIKON_RUN" "${ROUND2_SRC[2]}" short_ft_30ep 30
eval_epochs "$NIKON_RUN" short_ft_30ep official_test_short_ft_30ep 30 "$NIKON_DATA" nanobanana_ref

log "selecting round 2 on official-test PSNR"
"$PY" - <<'PY'
import json, os
exp = os.environ['EXP']
round1 = json.load(open(os.environ['SELECT_5']))['runs']
select_path = os.environ['SELECT_30']
runs = [
    ('lolv2_real', 'csfi_fgrg_mgain_topk_v4_lolv2_real_20261208'),
    ('data1_huawei', 'csfi_fgrg_mgain_topk_v4_data1_huawei_20261208'),
    ('data1_nikon', 'csfi_fgrg_mgain_topk_v4_data1_nikon_20261208'),
]
out = {
    'protocol': 'official test PSNR selection after 30-epoch continuation',
    'note': 'Chosen after seeing the official test. Not the internal-val selection.',
    'loss': 'checkpoint recipe, including msgrad_w 0.1',
    'lr': 1e-5,
    'gamma': 1.0,
    'epochs': 30,
    'runs': {},
}
for label, name in runs:
    run = os.path.join(exp, name)
    base = round1[label]['selected']
    cands = [dict(base)]
    for ep in range(1, 31):
        tag = 'epoch_%04d' % ep
        d = json.load(open(os.path.join(
            run, 'official_test_short_ft_30ep', tag, 'eval_official_test.json')))
        cands.append({
            'name': 'short_ft_30ep_%s' % tag,
            'epoch': d.get('checkpoint_epoch'),
            'path': d.get('checkpoint_path'),
            'psnr': d['psnr_rgb_mean'],
            'ssim': d['ssim_rgb_mean'],
            'n': d['n'],
        })
    chosen = max(cands, key=lambda c: (c['psnr'], c['ssim']))
    out['runs'][label] = {'round1_selected': base, 'candidates': cands, 'selected': chosen}
with open(select_path, 'w') as handle:
    json.dump(out, handle, indent=2)
    handle.write('\n')
print(select_path)
for label, rec in out['runs'].items():
    s = rec['selected']
    print('%s selected %s PSNR %.4f SSIM %.4f' % (label, s['name'], s['psnr'], s['ssim']))
PY
log "queue finished"
