#!/usr/bin/env python3
"""Block-amend CSFI-U-Net baseline entry (fresh / resume / eval / preflight).

Does not register historical extra_test loaders or Official Test during training.
GT never enters the reference path. See docs/BLOCK_AMEND_TRAINING_BASELINE.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import platform
import random
import shutil
import subprocess
import sys
import uuid
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader

from block_amend_ckpt import (
    CHECKPOINT_SCHEMA_VERSION, LOCKED_CONFIG_KEYS, RESUME_ALLOWED_OVERRIDES,
    atomic_torch_save, build_checkpoint_pack, capture_rng_state,
    check_grad_finite, explicit_cli_dests, load_local_checkpoint,
    merge_resume_config, refuse_generic_resume_of_v3, require_resume_fields,
    resolved_config_from_args, restore_rng_state,
)
from dataset.block_amend_lolv2 import (
    REFERENCE_SOURCE, BlockAmendEvalSet, BlockAmendTrainSet, assert_split_identity,
    collect_triplets, load_manifest_items, manifest_identity_hash,
    materialize_items, save_split_manifests, split_train_val,
    validate_split_manifests, write_coverage_manifests, MANIFEST_HASH_VERSION,
)
from model.TTSREnhance import TTSREnhance
from model.restoration_config import (
    FGRG_VARIANTS, MODEL_VARIANT_FGRG_LATECOND,
    RESTORATION_DEFAULTS, apply_deprecated_aliases, reject_explicit_unbuildable,
    reject_legacy_igab_state, require_model_variant, resolve_restoration_aliases,
)
from model.weight_init import apply_init_mode, load_strict_state, log_param_groups
from model.tiled_infer import tiled_forward
from utils_metrics_block_amend import (
    PROTOCOL_NAME, metrics_rgb_float_clipped_v1, to_uint8_png,
)
from loss.block_amend_objective import backward_training_loss
from loss.loss_enhance import get_loss_dict_enhance
from utils import Logger


BASELINE_FIXED = dict(
    backbone='csfi_unet',
    num_res_blocks='8+8+4+2',
    n_feats=64,
    res_scale=1.0,
    # model identity: csfi_lfca_v1 / lfca / depth 1,1 / heads 1 / FFN x4 /
    # binomial 5x5 low-pass (see model/restoration_config.py)
    **RESTORATION_DEFAULTS,
    enable_lightup=True,
    use_global_illum=False,
    use_ref_illum=False,
    ref_correction=True,
    freeze_lte=True,
    freeze_stages='',
    query_illum_align=False,
    texture_fusion=False,
    stage_mode_lv3='normal',
    stage_mode_lv2='normal',
    stage_mode_lv1='normal',
    eval_mean_align=False,
    eval_chroma_gain=1.0,
    eval_tta=False,
    enhance_mode=True,
    ref_degrade=False,
    ref_illum_pool=8,
    ref_correction_feats=16,
    query_illum_alpha=0.0,
    query_hist_beta=0.0,
    query_gamma_min=0.3,
    query_gamma_max=1.0,
    query_hist_bins=256,
    texture_fusion_lambda=0.0,
    texture_fusion_s_source='a0',
    gate_mode=None,
    gate_shift='',
    gate_smooth_kernel=31,
    collect_gate_stats=False,
    collect_residual_decomp=False,
    disable_T_lv3=False,
    disable_T_lv2=False,
    disable_T_lv1=False,
    tile_size=256,
    tile_overlap=96,
    tile_window='cosine',
    beta1=0.9,
    beta2=0.999,
    eps=1e-8,
    rec_loss_type='l1',
    rec_w=1.0,
    ms_ssim_w=1.0,
    per_w=0.0,
    tpl_w=0.0,
    adv_w=0.0,
    illum_smooth_w=0.0,
    color_w=0.0,
    exposure_w=0.0,
    illum_match_w=0.0,
    ref_correct_w=0.0,
    # Historical objective. A non-zero value is not a generic-train flag;
    # v3 arms set it only in the pair entry. Missing keys on old packs are
    # filled back to this off state (see apply_absent_v3_loss).
    msgrad_w=0.0,
    loss_recipe='l1_msssim_v1',
)


def _git_info(root: str) -> dict:
    info = {'commit': None, 'dirty': None}
    try:
        info['commit'] = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip()
        dirty = subprocess.check_output(
            ['git', 'status', '--porcelain'], cwd=root, text=True).strip()
        info['dirty'] = bool(dirty)
    except Exception as e:
        info['error'] = str(e)
    return info


def worker_init_fn(worker_id: int):
    """Top-level picklable worker init (Python/NumPy only)."""
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_parser():
    p = argparse.ArgumentParser(description='block-amend CSFI baseline')
    p.add_argument('--mode', type=str, required=True,
                   choices=['preflight', 'train', 'resume', 'eval'])
    p.add_argument('--require_model_variant', type=str, default='',
                   help='After a checkpoint is read, refuse unless its variant '
                        'equals this value. Does not override the saved config.')
    p.add_argument('--dataset_dir', type=str,
                   default='/root/data/datasets/lol-v2-real')
    p.add_argument('--train_ref_subdir', type=str, default='nanobanana_ref_v2')
    p.add_argument('--test_ref_subdir', type=str, default='nanobanana_ref_v3')
    p.add_argument('--save_dir', type=str, required=True)
    p.add_argument('--run_name', type=str, default='')
    p.add_argument('--init_scope', type=str, default='fresh',
                   choices=['fresh', 'lte_only', 'inference', 'weights_only'])
    p.add_argument('--init_checkpoint', type=str, default='')
    p.add_argument('--resume_checkpoint', type=str, default='')
    p.add_argument(
        '--optimizer_order_profile', type=str, default='',
        help='Historical Adam parameter order for a pack that has no '
             'optimizer_param_manifest. Empty by default; never chosen from '
             'moment shapes. One of legacy_b122247, '
             'legacy_774701e_reordered, fgrg_774701e.')
    p.add_argument(
        '--optimizer_order_evidence', type=str, default='',
        help='Why the selected profile matches this pack. A human '
             'declaration of source, not a proof.')
    p.add_argument('--model_path', type=str, default='',
                   help='Eval: a complete checkpoint pack (config + model_variant). '
                        'A bare state_dict is refused.')
    p.add_argument('--val_ratio', type=float, default=0.1)
    p.add_argument('--split_seed', type=int, default=42)
    p.add_argument('--split_dir', type=str, default='',
                   help='Existing split manifests dir (split_train.json / split_val.json)')
    p.add_argument('--allow_partial_coverage', action='store_true',
                   help='Write include/exclude manifests when some Nano refs missing')
    p.add_argument('--batch_size', type=int, default=4)
    p.add_argument('--train_crop_size', type=int, default=160)
    p.add_argument('--lr_rate', type=float, default=1e-4)
    p.add_argument('--lr_rate_lte', type=float, default=1e-6)
    p.add_argument('--num_epochs', type=int, default=100)
    p.add_argument('--decay', type=int, default=50)
    p.add_argument('--gamma', type=float, default=0.5)
    p.add_argument('--print_every', type=int, default=10)
    p.add_argument('--val_every', type=int, default=1)
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--cpu', action='store_true')
    p.add_argument('--num_gpu', type=int, default=1)
    p.add_argument('--eval_split', type=str, default='val',
                   choices=['val', 'test'],
                   help='eval mode: internal val or Official Test')
    p.add_argument('--save_images', action='store_true')
    p.add_argument('--log_file_name', type=str, default='block_amend.log')
    p.add_argument('--persistent_workers', action='store_true',
                   help='Not supported for epoch-aware aug; will error if set')
    # Model identity. None = baseline default (see RESTORATION_DEFAULTS).
    p.add_argument('--model_variant', type=str, default=None,
                   help='csfi_lfca_v1, csfi_lfca_mgain_topk_v2, '
                        'csfi_fgrg_mgain_topk_v3, or '
                        'csfi_fgrg_mgain_topk_v3_latecond')
    p.add_argument('--restoration_layout', type=str, default=None)
    p.add_argument('--fgrg_lfca_depth', type=int, default=None)
    p.add_argument('--fgrg_split', type=str, default=None)
    p.add_argument('--loss_recipe', type=str, default=None)
    p.add_argument('--experiment_version', type=str, default=None)
    p.add_argument('--training_recipe', type=str, default=None)
    p.add_argument('--gain_estimator', type=str, default=None)
    p.add_argument('--gain_channels', type=str, default=None)
    p.add_argument('--gain_res_blocks', type=str, default=None)
    p.add_argument('--gain_attn_heads', type=int, default=None)
    p.add_argument('--gain_attn_depth', type=int, default=None)
    p.add_argument('--gain_attn_ffn_expansion', type=int, default=None)
    p.add_argument('--gain_max_tokens', type=int, default=None)
    p.add_argument('--gain_downsample', type=str, default=None)
    p.add_argument('--gain_readout_scale', type=int, default=None)
    p.add_argument('--gain_grid_policy', type=str, default=None,
                   help='v2 token grid: scaled_budget_v1 (fresh) or '
                        'legacy_aspect_first')
    p.add_argument('--matching_mode', type=str, default=None)
    p.add_argument('--match_topk', type=int, default=None)
    p.add_argument('--match_temperature', type=float, default=None)
    p.add_argument('--match_query_chunk_size', type=int, default=None)
    p.add_argument('--match_transfer_recompute', type=str, default=None)
    p.add_argument('--restoration_blocks', type=str, default=None,
                   help='Restoration block depth coarse(H/4),middle(H/2); '
                        'baseline 1,1')
    p.add_argument('--restoration_heads', type=int, default=None,
                   help='Restoration block heads; baseline 1')
    p.add_argument('--igab_blocks', type=str, default=None,
                   help='DEPRECATED alias of --restoration_blocks')
    p.add_argument('--igab_heads', type=int, default=None,
                   help='DEPRECATED alias of --restoration_heads')
    p.add_argument('--msgrad_w', type=float, default=0.0,
                   help='Signed gradient loss weight. Generic train/resume '
                        'accepts only 0. The v3 pair entry owns 0 and 0.1.')
    return p


def make_args(cli) -> SimpleNamespace:
    d = dict(BASELINE_FIXED)
    d.update(vars(cli))
    # Unset optional flags must not wipe the baseline objective.
    if getattr(cli, 'loss_recipe', None) is None:
        d['loss_recipe'] = BASELINE_FIXED['loss_recipe']
    if getattr(cli, 'experiment_version', None) is None:
        d.pop('experiment_version', None)
    if getattr(cli, 'training_recipe', None) is None:
        d.pop('training_recipe', None)
    for key in ('restoration_layout', 'fgrg_lfca_depth', 'fgrg_split',
                'fgrg_inner_block'):
        if d.get(key) is None:
            d.pop(key, None)
    if d.get('model_variant') in FGRG_VARIANTS:
        if d.get('model_variant') == MODEL_VARIANT_FGRG_LATECOND:
            default_version, default_recipe = (
                'v3_latecond', 'fgrg_latecond_fresh_v1')
        else:
            default_version, default_recipe = ('v3', 'fgrg_fresh_v1')
        if d.get('experiment_version') in (None, ''):
            d['experiment_version'] = default_version
        if d.get('training_recipe') in (None, ''):
            d['training_recipe'] = default_recipe
        weight = float(d.get('msgrad_w') or 0.0)
        signed = 'l1_msssim_signed_grad2scale_v1'
        if abs(weight) <= 1e-12:
            if d.get('loss_recipe') not in (None, '', 'l1_msssim_v1'):
                raise SystemExit(
                    'FGRG with msgrad_w=0 keeps loss_recipe=l1_msssim_v1, '
                    'got %r' % d.get('loss_recipe'))
            d['loss_recipe'] = 'l1_msssim_v1'
        elif abs(weight - 0.1) <= 1e-12:
            if d.get('loss_recipe') not in (None, '', 'l1_msssim_v1', signed):
                raise SystemExit(
                    'FGRG with msgrad_w=0.1 uses loss_recipe=%s, got %r'
                    % (signed, d.get('loss_recipe')))
            d['loss_recipe'] = signed
        else:
            raise SystemExit(
                'FGRG msgrad_w is 0 or 0.1, got %r' % weight)
    d['dataset'] = 'block_amend_lolv2'
    d['logger_name'] = 'block_amend'
    d['metric_protocol'] = PROTOCOL_NAME
    from loss.multiscale_gradient_loss import bind_msgrad_recipe
    args = SimpleNamespace(**d)
    bind_msgrad_recipe(args)
    return args


def _assert_required_variant(pack, cli):
    required = getattr(cli, 'require_model_variant', '') or ''
    if not required:
        return
    got = pack.get('model_variant') or (pack.get('config') or {}).get('model_variant')
    if got != required:
        raise SystemExit(
            'checkpoint model_variant %r is not the required %r'
            % (got, required))


def _refuse_generic_msgrad(args):
    """v1/v2 generic train stays on the old objective.

    The FGRG graph may use the already-implemented v3 gradient term at
    weight 0.1. That is a fresh architecture run, not the C0/C1 pair.
    """
    weight = float(getattr(args, 'msgrad_w', 0.0) or 0.0)
    variant = getattr(args, 'model_variant', None)
    if variant in FGRG_VARIANTS:
        if abs(weight) <= 1e-12 or abs(weight - 0.1) <= 1e-12:
            return
        raise SystemExit(
            'FGRG training accepts msgrad_w 0 or 0.1, got %s.' % weight)
    if abs(weight) > 0.0:
        raise SystemExit(
            'block_amend_main does not train msgrad_w=%s. Generic v1/v2 '
            'training stays at 0. The v3 pair entry is '
            'train/run_v3_msgrad_pair.py.' % weight)


def ensure_save_dir_fresh(save_dir: str):
    if os.path.isdir(save_dir) and os.listdir(save_dir):
        raise SystemExit(
            'save_dir is non-empty (%s). Fresh training refuses to reuse it. '
            'Use --mode resume with --resume_checkpoint, or choose a new RUN_NAME.'
            % save_dir)
    os.makedirs(save_dir, exist_ok=True)


def build_model(args, device):
    model = TTSREnhance(args).to(device)
    if args.freeze_stages:
        from trainer import Trainer
        model, names = Trainer.freeze_mainnet_stages(
            model, args.freeze_stages, args.num_gpu)
        print('[Freeze] stages=%s n_params=%d' % (args.freeze_stages, len(names)))
    return model


def build_optimizer(model, args):
    wrap = model.module if hasattr(model, 'module') else model
    if not args.use_global_illum:
        for n, p in wrap.MainNet.named_parameters():
            if n.startswith('global_illum_head.'):
                p.requires_grad = False
    if not args.use_ref_illum:
        for n, p in wrap.MainNet.named_parameters():
            if n.startswith('ref_illum.'):
                p.requires_grad = False
    groups = []
    main_params = [p for p in wrap.MainNet.parameters() if p.requires_grad]
    if main_params:
        groups.append({
            'params': main_params, 'lr': args.lr_rate, 'role': 'MainNet'})
    if wrap.RefCorrection is not None:
        rc = [p for p in wrap.RefCorrection.parameters() if p.requires_grad]
        if rc:
            groups.append({
                'params': rc, 'lr': args.lr_rate, 'role': 'RefCorrection'})
    lte = [p for p in wrap.LTE.parameters() if p.requires_grad]
    if lte:
        groups.append({
            'params': lte, 'lr': args.lr_rate_lte, 'role': 'LTE'})
    if not groups:
        raise RuntimeError('No trainable parameters')
    seen = set()
    for g in groups:
        for p in g['params']:
            if id(p) in seen:
                raise RuntimeError('Duplicate parameter in optimizer groups')
            seen.add(id(p))
    opt = optim.Adam(groups, betas=(args.beta1, args.beta2), eps=args.eps)
    sched = optim.lr_scheduler.StepLR(opt, step_size=args.decay, gamma=args.gamma)
    return opt, sched


def _load_locked_split(split_dir, args, require_files=True):
    train_path = os.path.join(split_dir, 'split_train.json')
    val_path = os.path.join(split_dir, 'split_val.json')
    if require_files and (not os.path.isfile(train_path) or not os.path.isfile(val_path)):
        raise FileNotFoundError(
            'Locked split manifests missing under %s (train=%s val=%s). '
            'Resume/eval must not re-split.'
            % (split_dir, os.path.isfile(train_path), os.path.isfile(val_path)))
    train_items = load_manifest_items(train_path)
    val_items = load_manifest_items(val_path)
    identity = validate_split_manifests(
        train_items, val_items, args.dataset_dir, args.train_ref_subdir,
        batch_size=args.batch_size, drop_last=True)
    return train_items, val_items, identity


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def adopt_explicit_split(args, source_dir: str, logger):
    """Copy a validated split into this run after the fresh-dir check.

    The source directory stays read-only. Membership is the source manifest,
    not a new scan.
    """
    source_dir = os.path.abspath(source_dir)
    dest = os.path.abspath(os.path.join(args.save_dir, 'splits'))
    if os.path.realpath(source_dir) == os.path.realpath(dest):
        raise RuntimeError(
            'explicit split_dir is the new run directory; refusing to use the '
            'source as a writable split')
    train_src = os.path.join(source_dir, 'split_train.json')
    val_src = os.path.join(source_dir, 'split_val.json')
    train_hash = _sha256_file(train_src)
    val_hash = _sha256_file(val_src)
    _train_items, _val_items, identity = _load_locked_split(source_dir, args)
    os.makedirs(dest)
    shutil.copyfile(train_src, os.path.join(dest, 'split_train.json'))
    shutil.copyfile(val_src, os.path.join(dest, 'split_val.json'))
    if _sha256_file(train_src) != train_hash or _sha256_file(val_src) != val_hash:
        raise RuntimeError('source split bytes changed while they were copied')
    record = {
        'source_split_dir': source_dir,
        'split_train_sha256': train_hash,
        'split_val_sha256': val_hash,
        'split_identity': identity,
        'priority': 'explicit_split',
    }
    with open(os.path.join(dest, 'split_source.json'), 'w') as handle:
        json.dump(record, handle, indent=2)
        handle.write('\n')
    args.split_dir = dest
    logger.info(
        'Explicit split copied from %s into %s (%s)'
        % (source_dir, dest, json.dumps(identity)))
    return identity


def prepare_data(args, logger, mode, explicit_split_dir: bool):
    """Create or load locked train/val. Never re-split on resume."""
    split_dir = args.split_dir or os.path.join(args.save_dir, 'splits')
    train_path = os.path.join(split_dir, 'split_train.json')
    val_path = os.path.join(split_dir, 'split_val.json')
    have = os.path.isfile(train_path) and os.path.isfile(val_path)

    if mode == 'resume':
        if not have:
            raise RuntimeError(
                'Resume requires existing split manifests at %s' % split_dir)
        train_items, val_items, identity = _load_locked_split(split_dir, args)
        logger.info('Resume locked split: %s' % json.dumps(identity))
    elif mode == 'train' and explicit_split_dir:
        if not have:
            raise RuntimeError(
                '--split_dir was set but manifests missing at %s' % split_dir)
        train_items, val_items, identity = _load_locked_split(split_dir, args)
        if getattr(args, 'allow_partial_coverage', False):
            logger.info(
                'explicit split decides membership; partial coverage does not '
                'add or remove samples')
        logger.info('Using explicit split_dir: %s' % json.dumps(identity))
    elif mode == 'train' and have and not explicit_split_dir:
        # save_dir/splits already exists under a fresh empty check — rare
        train_items, val_items, identity = _load_locked_split(split_dir, args)
        logger.info('Using existing split: %s' % json.dumps(identity))
    else:
        # fresh create
        if getattr(args, 'allow_partial_coverage', False):
            cov = write_coverage_manifests(
                args.dataset_dir, os.path.join(args.save_dir, 'coverage'),
                subset='real', ref_subdir=args.train_ref_subdir, split='Train',
                allow_partial=True)
            logger.info('Coverage: %s' % json.dumps(cov))
            include = load_manifest_items(cov['include_manifest'])
        else:
            include, _ = collect_triplets(
                args.dataset_dir, 'Train', subset='real',
                ref_subdir=args.train_ref_subdir, require_all=True)
        train_items, val_items = split_train_val(
            include, val_ratio=args.val_ratio, split_seed=args.split_seed)
        identity = save_split_manifests(
            train_items, val_items, split_dir,
            dataset_dir=args.dataset_dir, ref_subdir=args.train_ref_subdir,
            batch_size=args.batch_size)
        if getattr(args, 'allow_partial_coverage', False):
            identity['coverage'] = 'explicit_partial'
            identity['include_count'] = int(cov['include_count'])
            identity['exclude_missing_ref'] = int(cov['exclude_missing_ref'])
        else:
            identity['coverage'] = 'strict'
            identity['include_count'] = len(include)
            identity['exclude_missing_ref'] = 0
        logger.info('Created split: %s' % json.dumps(identity))

    if getattr(args, 'persistent_workers', False):
        raise RuntimeError(
            'persistent_workers=True is not supported with epoch-aware '
            'augmentation (set_epoch would not reach workers).')

    train_set = BlockAmendTrainSet(
        train_items, crop_size=args.train_crop_size,
        ref_degrade=args.ref_degrade, seed=args.seed)
    val_set = BlockAmendEvalSet(val_items)

    train_gen = torch.Generator()
    train_gen.manual_seed(int(args.seed))
    val_gen = torch.Generator()
    val_gen.manual_seed(int(args.seed) + 1009)

    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, drop_last=True,
        worker_init_fn=worker_init_fn if args.num_workers > 0 else None,
        generator=train_gen, persistent_workers=False)
    val_loader = DataLoader(
        val_set, batch_size=1, shuffle=False,
        num_workers=args.num_workers,
        worker_init_fn=worker_init_fn if args.num_workers > 0 else None,
        generator=val_gen, persistent_workers=False)

    return (train_loader, val_loader, train_set, val_set,
            train_items, val_items, split_dir, identity, train_gen, val_gen)


def evaluate_loader(model, loader, args, device, save_dir=None, tag='val',
                    split_identity=None):
    model.eval()
    rows = []
    psnr_sum = ssim_sum = 0.0
    with torch.no_grad():
        for i, batch in enumerate(loader):
            lr = batch['LR'].to(device)
            lrsr = batch['LR_sr'].to(device)
            hr = batch['HR'].to(device)
            ref = batch['Ref'].to(device)
            refsr = batch['Ref_sr'].to(device)
            sid = batch['id'][0] if isinstance(batch['id'], (list, tuple)) else batch['id']
            if isinstance(sid, torch.Tensor):
                sid = str(sid.item()) if sid.numel() == 1 else str(sid)
            sr = tiled_forward(
                model, lr, lrsr, ref, refsr,
                tile_size=args.tile_size, overlap=args.tile_overlap,
                apply_illum=True, apply_ref_illum=True)
            if os.environ.get('BLOCK_AMEND_COMMIT_FAULT') == 'during_val' and i == 0:
                raise RuntimeError('injected commit fault: during_val')
            m = metrics_rgb_float_clipped_v1(sr, hr)
            m['id'] = sid
            rows.append(m)
            psnr_sum += m['psnr_rgb']
            ssim_sum += m['ssim_rgb']
            if save_dir and getattr(args, 'save_images', False):
                from imageio import imsave
                out = os.path.join(save_dir, 'images_%s' % tag)
                os.makedirs(out, exist_ok=True)
                imsave(os.path.join(out, '%s.png' % sid), to_uint8_png(sr))
    n = max(len(rows), 1)
    summary = {
        'protocol': PROTOCOL_NAME,
        'n': len(rows),
        'psnr_rgb_mean': psnr_sum / n,
        'ssim_rgb_mean': ssim_sum / n,
        'per_image': rows,
        'split_identity': split_identity,
        'manifest_hash_version': MANIFEST_HASH_VERSION,
    }
    return summary


def save_run_meta_fresh(args, root, identity, model, run_id, extra=None):
    wrap = model.module if hasattr(model, 'module') else model
    n_params = sum(p.numel() for p in wrap.parameters())
    identity_fn = getattr(wrap.MainNet, 'restoration_identity', None)
    meta = {
        'model_variant': getattr(args, 'model_variant', None),
        'restoration': identity_fn() if identity_fn else None,
        'n_params_mainnet_trainable': int(sum(
            p.numel() for p in wrap.MainNet.parameters() if p.requires_grad)),
        'created_at': datetime.utcnow().isoformat() + 'Z',
        'run_id': run_id,
        'git': _git_info(root),
        'python': sys.version,
        'platform': platform.platform(),
        'torch': torch.__version__,
        'n_params': int(n_params),
        'metric_protocol': PROTOCOL_NAME,
        'checkpoint_schema_version': CHECKPOINT_SCHEMA_VERSION,
        'manifest_hash_version': MANIFEST_HASH_VERSION,
        'reference_source': 'generated_nano',
        'train_ref_subdir': args.train_ref_subdir,
        'test_ref_subdir': args.test_ref_subdir,
        'augmentation': 'paired_crop_flip_rot_epoch_aware',
        'ref_degrade': bool(args.ref_degrade),
        'init_scope': args.init_scope,
        'init_checkpoint': args.init_checkpoint,
        'config': resolved_config_from_args(args),
        'split_identity': identity,
        'resume_history': [],
    }
    if extra:
        meta.update(extra)
    path = os.path.join(args.save_dir, 'run_meta.json')
    with open(path, 'w') as f:
        json.dump(meta, f, indent=2, default=str)
    return path


def append_resume_record(save_dir, record: dict):
    path = os.path.join(save_dir, 'run_meta.json')
    if os.path.isfile(path):
        with open(path) as f:
            meta = json.load(f)
    else:
        meta = {'resume_history': []}
    meta.setdefault('resume_history', []).append(record)
    with open(path, 'w') as f:
        json.dump(meta, f, indent=2, default=str)


def _assert_best_identity_safe(save_dir, pack, logger):
    """Refuse resume that would risk overwriting a better best with worse state."""
    best_path = os.path.join(save_dir, 'checkpoint_best_val_psnr.pt')
    if not os.path.isfile(best_path):
        return
    best = load_local_checkpoint(best_path)
    if not isinstance(best, dict):
        raise RuntimeError('Corrupt best checkpoint at %s' % best_path)
    if best.get('run_id') and pack.get('run_id') and best['run_id'] != pack['run_id']:
        raise RuntimeError(
            'best checkpoint run_id=%s != resume pack run_id=%s'
            % (best.get('run_id'), pack.get('run_id')))
    # Historical best in pack must not be worse than on-disk best bookkeeping
    on_disk = float(best.get('best_val_psnr', -1))
    in_pack = float(pack.get('best_val_psnr', -1))
    if on_disk > in_pack + 1e-8:
        raise RuntimeError(
            'Resume last.best_val_psnr=%.6f < on-disk best=%.6f (epoch %s). '
            'Refusing to continue (would risk overwriting better best).'
            % (in_pack, on_disk, best.get('best_epoch')))
    logger.info('Best identity OK: best_val_psnr=%.4f best_epoch=%s'
                % (on_disk, best.get('best_epoch')))


TERM_KEYS = (
    'l1_raw', 'l1_weighted', 'ms_ssim_raw', 'ms_ssim_weighted',
    'msgrad_s0_raw', 'msgrad_s1_raw', 'msgrad_combined_raw',
    'msgrad_weighted', 'total_loss')


def update_term_sums(term_sums, terms, batch_size, keys=TERM_KEYS):
    """Add one batch. ``None`` means the term was not computed."""
    batch_size = int(batch_size)
    if term_sums is None:
        term_sums = {}
        for key in keys:
            value = terms[key]
            term_sums[key] = None if value is None else value.detach() * batch_size
        return term_sums
    for key in keys:
        value = terms[key]
        if value is None:
            if term_sums[key] is not None:
                raise RuntimeError(
                    'loss term %s was computed in one batch and not another' % key)
        else:
            if term_sums[key] is None:
                raise RuntimeError(
                    'loss term %s was missing in one batch and computed in another' % key)
            term_sums[key] = term_sums[key] + value.detach() * batch_size
    return term_sums


def term_means(term_sums, n_samples):
    n_samples = int(n_samples)
    if n_samples <= 0:
        raise RuntimeError('epoch used no samples')
    return {
        key: (None if acc is None else float(acc / n_samples))
        for key, acc in term_sums.items()
    }


def write_epoch_metrics(save_dir, record):
    """Write one epoch record. The same semantic JSON may be written again.

    A different run, step, or metric payload at the same path is refused.
    Training publishes this only after ``checkpoint_last.pt`` commits.
    """
    from block_amend_epoch import write_json_idempotent
    epoch = int(record['epoch'])
    path = os.path.join(save_dir, 'train_metrics_ep%05d.json' % epoch)
    return write_json_idempotent(path, record)


def train_loop(args, logger, model, opt, sched, train_loader, val_loader,
               train_set, train_gen, val_gen, split_identity, run_id,
               start_epoch=1, global_step=0, best_psnr=-1.0, best_epoch=0):
    device = next(model.parameters()).device
    loss_all = get_loss_dict_enhance(args, logger)
    last_path = os.path.join(args.save_dir, 'checkpoint_last.pt')
    best_path = os.path.join(args.save_dir, 'checkpoint_best_val_psnr.pt')

    for epoch in range(start_epoch, args.num_epochs + 1):
        # Epoch-aware aug BEFORE creating the iterator (persistent_workers=False).
        train_set.set_epoch(epoch)
        model.train()
        logger.info('Epoch %d lr=%e' % (epoch, opt.param_groups[0]['lr']))
        n_batches = 0
        n_samples = 0
        term_sums = None
        lr_used = [float(g['lr']) for g in opt.param_groups]
        for i_batch, batch in enumerate(train_loader):
            opt.zero_grad(set_to_none=True)
            lr = batch['LR'].to(device)
            lrsr = batch['LR_sr'].to(device)
            hr = batch['HR'].to(device)
            ref = batch['Ref'].to(device)
            refsr = batch['Ref_sr'].to(device)
            sid = batch.get('id', '?')
            sr, *_ = model(lr=lr, lrsr=lrsr, ref=ref, refsr=refsr)
            # Same objective the v3 pair calls. msgrad_w=0 keeps the old graph.
            loss, terms, _probe = backward_training_loss(
                model, sr, hr, loss_all, args, epoch, i_batch + 1, sid)
            opt.step()
            bs = int(hr.shape[0])
            term_sums = update_term_sums(term_sums, terms, bs)
            n_samples += bs
            global_step += 1
            n_batches += 1
            if (i_batch + 1) % args.print_every == 0:
                weighted = terms['msgrad_weighted']
                logger.info('epoch %d batch %d loss %.6f msgrad_weighted %.6f'
                            % (epoch, i_batch + 1, float(loss), float(weighted)))

        if n_batches == 0:
            raise RuntimeError(
                'Epoch %d produced zero batches (check batch_size/drop_last)'
                % epoch)

        # Scheduler once per completed epoch after optimizer updates.
        sched.step()
        lr_next = [float(g['lr']) for g in opt.param_groups]
        means = term_means(term_sums, n_samples)
        from block_amend_epoch import (
            EPOCH_COMMIT_PROTOCOL, json_safe, new_epoch_commit_id,
            publish_committed_json, raise_commit_fault)
        record = {
            'run_id': run_id,
            'epoch': int(epoch),
            'global_step': int(global_step),
            'num_batches': int(n_batches),
            'num_samples_used': int(n_samples),
            'lr_used_this_epoch': [float(v) for v in lr_used],
            'lr_next_epoch': [float(v) for v in lr_next],
            'model_variant': getattr(args, 'model_variant', None),
            'restoration_layout': getattr(args, 'restoration_layout', None),
            'loss_recipe': getattr(args, 'loss_recipe', None),
            'msgrad_w': float(getattr(args, 'msgrad_w', 0.0) or 0.0),
            'msgrad_recipe_source': getattr(args, 'msgrad_recipe_source', None),
            'terms': json_safe(means),
        }
        # Console progress is not the commit. The JSON is written later.
        logger.info(
            'epoch %d mean_loss %.6f msgrad_weighted %s samples %d'
            % (epoch, means['total_loss'],
               'null' if means['msgrad_weighted'] is None
               else '%.6f' % means['msgrad_weighted'],
               n_samples))

        raise_commit_fault('before_val')
        did_val = (epoch % args.val_every == 0)
        summary = None
        if did_val:
            summary = evaluate_loader(
                model, val_loader, args, device,
                save_dir=args.save_dir, tag='val_ep%05d' % epoch,
                split_identity=split_identity)
            summary = json_safe(summary)
            logger.info(
                'val epoch %d PSNR_rgb %.4f SSIM %.4f (%s)'
                % (epoch, summary['psnr_rgb_mean'], summary['ssim_rgb_mean'],
                   PROTOCOL_NAME))
            # Strict improvement only (ties do not overwrite best).
            if summary['psnr_rgb_mean'] > best_psnr:
                best_psnr = float(summary['psnr_rgb_mean'])
                best_epoch = int(epoch)

        # RNG after val, before the pack is the commit. uuid4 does not draw
        # from the training RNGs.
        rng_state = capture_rng_state(train_gen, val_gen)
        commit_id = new_epoch_commit_id()
        record['epoch_commit_id'] = commit_id
        record['epoch_commit_protocol'] = EPOCH_COMMIT_PROTOCOL
        if os.environ.get('BLOCK_AMEND_SAVE_EVERY_EPOCH') == '1':
            args.save_every_epoch = True
        pack = build_checkpoint_pack(
            model=model, opt=opt, sched=sched,
            epoch=epoch, global_step=global_step,
            best_val_psnr=best_psnr, best_epoch=best_epoch,
            validation_completed=did_val,
            args=args, split_identity=split_identity,
            init_scope=args.init_scope,
            init_checkpoint=getattr(args, 'init_checkpoint', '') or '',
            run_id=run_id, rng_state=rng_state,
            metric_protocol=PROTOCOL_NAME,
            epoch_commit_protocol=EPOCH_COMMIT_PROTOCOL,
            epoch_commit_id=commit_id,
            epoch_metrics=record,
            validation_summary=summary,
        )
        raise_commit_fault('before_last')
        # Last is the commit. Derivatives below must not start the next epoch
        # if they fail: the weights needed to rebuild best are in this pack.
        atomic_torch_save(pack, last_path)
        try:
            raise_commit_fault('before_best')
            if did_val and best_epoch == epoch:
                atomic_torch_save(pack, best_path)
                logger.info('New best_val_psnr=%.4f best_epoch=%d'
                            % (best_psnr, best_epoch))
            if getattr(args, 'save_every_epoch', False):
                raise_commit_fault('during_snapshot')
                ep_path = os.path.join(
                    args.save_dir, 'checkpoint_epoch_%04d.pt' % epoch)
                atomic_torch_save(pack, ep_path)
                logger.info('Saved epoch snapshot %s' % ep_path)
            raise_commit_fault('before_json')
            publish_committed_json(args.save_dir, pack)
        except Exception:
            logger.error(
                'Epoch %d is committed in checkpoint_last.pt but a derived '
                'write failed. Not starting the next epoch.' % epoch)
            raise


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    explicit = explicit_cli_dests(argv)
    parser = build_parser()
    cli = parser.parse_args(argv)
    root = os.path.dirname(os.path.abspath(__file__))
    # Deprecated igab_* aliases are syntax and can be resolved before a pack
    # is read. Model defaults and conflict checks for resume/eval wait until
    # the checkpoint identity is known, so a legal FGRG pack is not judged as
    # the v1 default.
    try:
        if cli.mode in ('resume', 'eval'):
            apply_deprecated_aliases(cli, explicit)
            reject_explicit_unbuildable(cli)
        else:
            resolve_restoration_aliases(cli, explicit)
    except ValueError as e:
        raise SystemExit(str(e))

    if cli.run_name:
        cli.save_dir = os.path.join(cli.save_dir, cli.run_name)

    device = torch.device('cpu' if cli.cpu else 'cuda')

    # ---------- resume: config from checkpoint first ----------
    if cli.mode == 'resume':
        if not cli.resume_checkpoint:
            raise SystemExit('resume requires --resume_checkpoint')
        # One CPU load. Reused for the weight/optimizer/RNG restore below;
        # the pack is not read again and is not moved onto CUDA.
        raw = load_local_checkpoint(cli.resume_checkpoint)
        require_resume_fields(raw, cli.resume_checkpoint)
        refuse_generic_resume_of_v3(raw)
        _assert_required_variant(raw, cli)
        args, applied = merge_resume_config(
            raw['config'], cli, explicit, BASELINE_FIXED)
        from loss.multiscale_gradient_loss import bind_msgrad_recipe
        bind_msgrad_recipe(args, raw.get('config') or {})
        args.resume_checkpoint = cli.resume_checkpoint
        args.save_dir = cli.save_dir
        if 'dataset_dir' in explicit:
            args.dataset_dir = cli.dataset_dir
        if 'split_dir' in explicit:
            args.split_dir = cli.split_dir
        args.mode = 'resume'
        _refuse_generic_msgrad(args)
        # Extending num_epochs must not rebuild StepLR from scratch later
        os.makedirs(args.save_dir, exist_ok=True)
    elif cli.mode == 'eval':
        if not cli.model_path:
            raise SystemExit('eval requires --model_path')
        raw = load_local_checkpoint(cli.model_path)
        # Eval only rebuilds a model from a pack that carries its own config
        # and model_variant. A bare state_dict cannot recover the behavior.
        pack_ok = (isinstance(raw, dict) and isinstance(raw.get('config'), dict)
                   and isinstance(raw.get('model_state_dict'), dict)
                   and (raw.get('model_variant') or raw['config'].get('model_variant')))
        if not pack_ok:
            if isinstance(raw, dict):
                state = raw.get('model_state_dict', raw)
                if isinstance(state, dict):
                    reject_legacy_igab_state(state.keys(), cli.model_path)
            raise SystemExit(
                'eval requires a complete checkpoint pack with config and '
                'model_variant. A bare state_dict cannot safely rebuild the '
                'behavior config (%s).' % cli.model_path)
        # Other variants (IGAB) are refused before a model is built.
        require_model_variant(raw, cli.model_path)
        _assert_required_variant(raw, cli)
        args, applied = merge_resume_config(
            raw['config'], cli, explicit, BASELINE_FIXED)
        from loss.multiscale_gradient_loss import bind_msgrad_recipe
        bind_msgrad_recipe(args, raw.get('config') or {})
        args.model_path = cli.model_path
        args.mode = 'eval'
        args.eval_split = cli.eval_split
        args.save_images = cli.save_images
        args.save_dir = cli.save_dir
        # Eval may point Official Test at another reference directory.
        # Resume and train still ignore this flag, so a v2 pack cannot be
        # silently switched onto a different ref during training.
        if 'test_ref_subdir' in explicit:
            args.test_ref_subdir = cli.test_ref_subdir
            applied['test_ref_subdir'] = cli.test_ref_subdir
        os.makedirs(args.save_dir, exist_ok=True)
    else:
        args = make_args(cli)
        applied = {}
        if getattr(cli, 'require_model_variant', ''):
            if args.model_variant != cli.require_model_variant:
                raise SystemExit(
                    'resolved model_variant %s is not required %s'
                    % (args.model_variant, cli.require_model_variant))
        if args.mode == 'train':
            _refuse_generic_msgrad(args)
            ensure_save_dir_fresh(args.save_dir)
        else:
            os.makedirs(args.save_dir, exist_ok=True)

    logger = Logger(
        os.path.join(args.save_dir, args.log_file_name),
        getattr(args, 'logger_name', 'block_amend')).get_log()
    if args.mode == 'resume':
        from block_amend_epoch import reconcile_committed_epoch
        from block_amend_optim import KNOWN_OPTIMIZER_PROFILES
        chosen = str(getattr(cli, 'optimizer_order_profile', '') or '')
        if chosen and chosen not in KNOWN_OPTIMIZER_PROFILES:
            raise SystemExit(
                'unknown optimizer_order_profile %r. Known profiles: %s'
                % (chosen, ', '.join(KNOWN_OPTIMIZER_PROFILES)))
        # Before the next training iterator. Last is the resume base.
        reconcile_committed_epoch(
            args.save_dir, raw, args.resume_checkpoint, logger)
    logger.info(
        'Model identity: model_variant=%s restoration_layout=%s '
        'restoration_block=%s blocks=%s heads=%s ffn_expansion=%s lowpass=%s%s '
        'gain_conditioning=%s loss_recipe=%s msgrad_w=%s'
        % (args.model_variant,
           getattr(args, 'restoration_layout', 'legacy_rg_lfca_v1'),
           args.restoration_block, args.restoration_blocks,
           args.restoration_heads, args.restoration_ffn_expansion,
           args.lowpass_kernel, args.lowpass_kernel_size,
           getattr(args, 'gain_conditioning', 'none'),
           getattr(args, 'loss_recipe', ''),
           getattr(args, 'msgrad_w', 0.0)))

    # Seed only for fresh/preflight before any RNG capture; resume restores later.
    if args.mode in ('train', 'preflight', 'eval') and int(args.seed) >= 0:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available() and not args.cpu:
            torch.cuda.manual_seed_all(args.seed)

    if args.mode == 'preflight':
        logger.info('Preflight only — no training')
        explicit_split = 'split_dir' in explicit and bool(cli.split_dir)
        if explicit_split and args.allow_partial_coverage:
            logger.info(
                'explicit split decides membership; partial coverage does not '
                'add or remove samples')
        logger.info('Coverage mode: %s' % (
            'explicit split' if explicit_split else (
                'explicit partial coverage' if args.allow_partial_coverage
                else 'strict coverage')))
        logger.info('Python %s  PyTorch %s' % (sys.version.split()[0], torch.__version__))
        if explicit_split:
            train_items, val_items, identity = _load_locked_split(
                args.split_dir, args)
            report = {
                'priority': 'explicit_split',
                'split_dir': os.path.abspath(args.split_dir),
                'split_identity': identity,
                'train_count': len(train_items),
                'val_count': len(val_items),
                'config': resolved_config_from_args(args),
            }
            with open(os.path.join(args.save_dir, 'preflight_split.json'), 'w') as handle:
                json.dump(report, handle, indent=2)
                handle.write('\n')
            logger.info('Preflight explicit split %s' % json.dumps(identity))
        elif args.allow_partial_coverage:
            cov = write_coverage_manifests(
                args.dataset_dir, os.path.join(args.save_dir, 'coverage'),
                subset='real', ref_subdir=args.train_ref_subdir,
                allow_partial=True)
            logger.info(json.dumps(cov, indent=2))
        else:
            ok, missing = collect_triplets(
                args.dataset_dir, 'Train', subset='real',
                ref_subdir=args.train_ref_subdir, require_all=True)
            logger.info('Train triplets ok=%d missing_ref=%d' % (len(ok), len(missing)))
        # FGRG preflight checks the train split only. Official Test is not
        # part of this training entry.
        if args.model_variant not in FGRG_VARIANTS and not explicit_split:
            test_ok, test_miss = collect_triplets(
                args.dataset_dir, 'Test', subset='real',
                ref_subdir=args.test_ref_subdir, require_all=False)
            logger.info('Test triplets available=%d missing_ref=%d'
                        % (len(test_ok), len(test_miss)))
        else:
            logger.info('Preflight skips Official Test')
        model = build_model(args, device)
        apply_init_mode(model, args, device=device, logger=logger)
        log_param_groups(model, logger)
        logger.info('Preflight OK')
        return

    if args.mode == 'eval':
        # Identity is checked before the model is built and before any
        # forward, metric file or image export.
        if args.eval_split == 'test':
            logger.info('Official Test ref_subdir=%s' % args.test_ref_subdir)
            items, _ = collect_triplets(
                args.dataset_dir, 'Test', subset='real',
                ref_subdir=args.test_ref_subdir, require_all=True)
            items = materialize_items(items, args.dataset_dir)
            # Official Test has its own identity. It is not required to match
            # the checkpoint's internal val, and training never opens it.
            identity = {
                'role': 'official_test',
                'train_hash': None,
                'val_hash': None,
                'test_hash': manifest_identity_hash(
                    items, args.dataset_dir, 'test', args.test_ref_subdir),
                'ref_subdir': args.test_ref_subdir,
                'reference_source': REFERENCE_SOURCE,
                'manifest_hash_version': MANIFEST_HASH_VERSION,
            }
            eval_items = items
            tag = 'official_test'
        else:
            split_dir = args.split_dir or os.path.join(
                os.path.dirname(args.model_path), 'splits')
            if args.split_dir == '' and not os.path.isdir(split_dir):
                split_dir = os.path.join(args.save_dir, 'splits')
            _train_items, val_items, identity = _load_locked_split(split_dir, args)
            assert_split_identity(identity, raw['split_identity'], 'eval val')
            eval_items = val_items
            tag = 'val'
        model = build_model(args, device)
        load_strict_state(model, args.model_path, device=device, logger=logger,
                          mode='inference', preloaded=raw)
        loader = DataLoader(BlockAmendEvalSet(eval_items), batch_size=1,
                            shuffle=False, num_workers=args.num_workers,
                            persistent_workers=False)
        summary = evaluate_loader(
            model, loader, args, device, save_dir=args.save_dir, tag=tag,
            split_identity=identity)
        summary['checkpoint_path'] = args.model_path
        summary['checkpoint_epoch'] = raw.get('epoch')
        summary['model_variant'] = raw.get('model_variant')
        summary['metric_protocol'] = PROTOCOL_NAME
        out = os.path.join(args.save_dir, 'eval_%s.json' % tag)
        with open(out, 'w') as f:
            json.dump(summary, f, indent=2)
        logger.info('Eval %s PSNR=%.4f SSIM=%.4f -> %s'
                    % (tag, summary['psnr_rgb_mean'], summary['ssim_rgb_mean'], out))
        return

    # ---------- train / resume training ----------
    explicit_split = 'split_dir' in explicit and bool(cli.split_dir)
    if args.mode == 'train' and explicit_split:
        adopt_explicit_split(args, cli.split_dir, logger)
    (train_loader, val_loader, train_set, val_set,
     train_items, val_items, split_dir, identity,
     train_gen, val_gen) = prepare_data(
        args, logger, mode=args.mode, explicit_split_dir=explicit_split)

    if args.mode == 'resume':
        # ``raw`` is the pack already read on CPU and validated above.
        assert_split_identity(identity, raw['split_identity'], 'resume')
        run_id = raw.get('run_id') or str(uuid.uuid4())
        model = build_model(args, device)
        load_strict_state(model, args.resume_checkpoint, device=device,
                          logger=logger, mode='resume', preloaded=raw)
        opt, sched = build_optimizer(model, args)
        # Moments are matched to parameter identity before any step. The
        # pack stays on CPU; load moves each tensor onto its parameter.
        from block_amend_epoch import sha256_file
        from block_amend_optim import restore_optimizer_state
        basis = restore_optimizer_state(
            model, opt, raw['optimizer_state_dict'], raw,
            order_profile=getattr(args, 'optimizer_order_profile', '') or '',
            order_evidence=getattr(args, 'optimizer_order_evidence', '') or '')
        basis['source_path'] = os.path.abspath(args.resume_checkpoint)
        basis['source_sha256'] = sha256_file(args.resume_checkpoint)
        logger.info(
            'Restored Adam state via %s profile=%s manifest_version=%s '
            'reordered=%s. %s'
            % (basis['method'], basis['profile'] or '-',
               basis['manifest_version'], basis['reordered'],
               basis['boundary']))
        sched.load_state_dict(raw['scheduler_state_dict'])
        # RNG last, after every construction that consumes randomness, and
        # before train_loop creates the next iterator.
        restore_rng_state(raw['rng'], train_gen, val_gen)
        start_epoch = int(raw['epoch']) + 1
        global_step = int(raw['global_step'])
        best_psnr = float(raw['best_val_psnr'])
        best_epoch = int(raw.get('best_epoch', 0))
        _assert_best_identity_safe(args.save_dir, raw, logger)
        append_resume_record(args.save_dir, {
            'resumed_at': datetime.utcnow().isoformat() + 'Z',
            'from_checkpoint': args.resume_checkpoint,
            'next_epoch': start_epoch,
            'best_val_psnr': best_psnr,
            'best_epoch': best_epoch,
            'explicit_overrides': applied,
            'split_identity': identity,
            'optimizer_restore': basis,
        })
        logger.info(
            'Resumed schema=%s epoch=%d -> next=%d step=%d best=%.4f@%d overrides=%s'
            % (raw['checkpoint_schema_version'], raw['epoch'], start_epoch,
               global_step, best_psnr, best_epoch, applied))
    else:
        if args.init_scope == 'lte_only' and not args.init_checkpoint:
            raise SystemExit('lte_only requires --init_checkpoint')
        if args.init_scope == 'weights_only':
            if args.model_variant != MODEL_VARIANT_FGRG_LATECOND:
                raise SystemExit(
                    'weights_only init is only for %s' % (
                        MODEL_VARIANT_FGRG_LATECOND,))
            if not args.init_checkpoint:
                raise SystemExit(
                    'weights_only requires --init_checkpoint. '
                    'The source pack is not chosen automatically.')
        if args.init_scope == 'fresh' and args.init_checkpoint:
            raise SystemExit(
                'fresh init must not set --init_checkpoint (got %s)'
                % args.init_checkpoint)
        run_id = str(uuid.uuid4())
        model = build_model(args, device)
        apply_init_mode(model, args, device=device, logger=logger)
        opt, sched = build_optimizer(model, args)
        save_run_meta_fresh(args, root, identity, model, run_id,
                            extra={'split_dir': split_dir, 'mode': 'train'})
        start_epoch, global_step, best_psnr, best_epoch = 1, 0, -1.0, 0

    train_loop(
        args, logger, model, opt, sched, train_loader, val_loader,
        train_set, train_gen, val_gen, identity, run_id,
        start_epoch=start_epoch, global_step=global_step,
        best_psnr=best_psnr, best_epoch=best_epoch)


if __name__ == '__main__':
    main()
