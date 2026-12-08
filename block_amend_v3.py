"""v3 training recipe: the v2 network plus a signed multi-scale gradient loss.

The architecture and the forward pass are the v2 model. C0 and C1 share one
derived state. The only experiment variable is ``msgrad_w`` (0 or 0.1).

This module does not start training on import. ``execute_pair`` is the only
function that runs the 20-epoch pair, and only when the CLI command is
``execute``.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import subprocess
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader

from block_amend_ckpt import (
    atomic_torch_save, build_checkpoint_pack, capture_rng_state,
    load_local_checkpoint, restore_rng_state,
)
from block_amend_main import (
    BASELINE_FIXED, _load_locked_split, build_model, build_optimizer,
    worker_init_fn,
)
from dataset.block_amend_lolv2 import (
    BlockAmendEvalSet, BlockAmendTrainSet, assert_split_identity,
    stable_aug_seed,
)
from loss.block_amend_objective import backward_training_loss, term_floats
from loss.loss_enhance import get_loss_dict_enhance
from loss.multiscale_gradient_loss import MSGRAD_RECIPE, MultiScaleSignedGradientLoss
from model.tiled_infer import tiled_forward
from model.weight_init import load_strict_state
from utils_metrics_block_amend import (
    PROTOCOL_NAME, metrics_rgb_float_clipped_v1, overrun_stats, sr_to_01_raw,
    to_uint8_png,
)

EXPERIMENT_VERSION = 'v3'
TRAINING_RECIPE = 'v3_msgrad_adapt20_v1'
MODEL_VARIANT = 'csfi_lfca_mgain_topk_v2'
ADAPT_EPOCHS = 20
ADAPT_LR = 1e-5
HISTORICAL_SOURCE_EPOCH = 95

ARM_C0 = 'C0_control'
ARM_C1 = 'C1_msgrad'
ARM_WEIGHT = {ARM_C0: 0.0, ARM_C1: 0.1}
ARM_LOSS_RECIPE = {
    ARM_C0: 'l1_msssim_v1',
    ARM_C1: 'l1_msssim_signed_grad2scale_v1',
}
ARM_DIRNAME = {ARM_C0: 'C0_control', ARM_C1: 'C1_msgrad'}
MONITOR_EPOCHS = (0, 5, 10, 15, 20)
PROBE_N = 16
PROBE_CROP = 160

REAL_RUN = (
    '/root/data/experiments/TTSR-lowlight-block-amend/'
    'csfi_lfca_mgain_topk_v2_lolv2_partial_20261127')
REAL_SOURCE = os.path.join(REAL_RUN, 'checkpoint_best_val_psnr.pt')
REAL_SPLIT = os.path.join(REAL_RUN, 'splits')
AUDIT_ROI = (
    '/root/projects/TTSR-lowlight-v1-data1SOTA/diagnostics/'
    'oversmoothing_audit_20261202/sample_roi_manifest.json')

_LOSS_LOCK_KEYS = (
    'msgrad_version', 'msgrad_eps', 'msgrad_scale_normalize', 'msgrad_border',
    'msgrad_domain', 'msgrad_channels', 'msgrad_downsample',
)


class ConstantLRSchedule(object):
    """Keep every param-group lr fixed. This is not StepLR and not a decay."""

    kind = 'constant_lr_v1'

    def __init__(self, optimizer, lr: float):
        self.optimizer = optimizer
        self.lr = float(lr)
        if self.lr <= 0.0:
            raise ValueError('constant lr must be positive, got %r' % lr)
        self.last_epoch = 0
        self._apply()

    def _apply(self):
        for group in self.optimizer.param_groups:
            group['lr'] = self.lr
            group['initial_lr'] = self.lr

    def step(self):
        self.last_epoch += 1
        self._apply()

    def state_dict(self):
        return {
            'kind': self.kind,
            'lr': self.lr,
            'last_epoch': int(self.last_epoch),
        }

    def load_state_dict(self, state):
        if not isinstance(state, dict) or state.get('kind') != self.kind:
            raise RuntimeError(
                'Refusing to load %r into the v3 constant-lr schedule'
                % (None if not isinstance(state, dict) else state.get('kind')))
        if abs(float(state['lr']) - self.lr) > 0.0:
            raise RuntimeError(
                'constant lr state is %s, this schedule is %s'
                % (state['lr'], self.lr))
        self.last_epoch = int(state['last_epoch'])
        self._apply()


def prefer_local_torch_home():
    """Point torchvision at the existing cache. Never download."""
    if os.environ.get('TORCH_HOME'):
        return os.environ['TORCH_HOME']
    cand = '/root/data/cache/torch'
    if os.path.isdir(cand):
        os.environ['TORCH_HOME'] = cand
        return cand
    return ''


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def training_epoch_index(source_epoch: int, adapt_epoch: int) -> int:
    """Global augmentation epoch. Adapt 1 after source 95 is 96, not 1."""
    if int(adapt_epoch) < 0:
        raise ValueError('adapt_epoch must be >= 0')
    return int(source_epoch) + int(adapt_epoch)


def probe_sort_key(sample_id: str) -> str:
    payload = ('v3_msgrad_probe_v1|%s' % sample_id).encode('utf-8')
    return hashlib.sha256(payload).hexdigest()


def select_probe_ids(sample_ids, n: int = PROBE_N):
    ordered = sorted((str(s) for s in sample_ids), key=probe_sort_key)
    if len(ordered) < n:
        raise RuntimeError(
            'probe wants %d train ids, the manifest has %d' % (n, len(ordered)))
    return ordered[:n]


def probe_origin(sample_id: str, height: int, width: int, crop: int = PROBE_CROP):
    if height < crop or width < crop:
        return None
    payload = ('v3_msgrad_probe_crop_v1|%s|%d|%d|%d'
               % (sample_id, int(height), int(width), int(crop))).encode('utf-8')
    digest = hashlib.sha256(payload).digest()
    y0 = int.from_bytes(digest[:4], 'little') % (height - crop + 1)
    x0 = int.from_bytes(digest[4:8], 'little') % (width - crop + 1)
    return int(y0), int(x0), int(y0 + crop), int(x0 + crop)


def read_hw(path: str):
    with open(path, 'rb') as handle:
        head = handle.read(64)
    if head.startswith(b'\x89PNG\r\n\x1a\n') and len(head) >= 24:
        width, height = struct.unpack('>II', head[16:24])
        return int(height), int(width)
    if head[:2] == b'\xff\xd8':
        # Scan JPEG SOF markers. Enough for the Real/Huawei/Nikon files.
        data = head
        with open(path, 'rb') as handle:
            data = handle.read()
        i = 2
        while i + 9 < len(data):
            if data[i] != 0xFF:
                i += 1
                continue
            marker = data[i + 1]
            if marker in (0xC0, 0xC1, 0xC2):
                height, width = struct.unpack('>HH', data[i + 5:i + 9])
                return int(height), int(width)
            if marker == 0xD8 or marker == 0xD9:
                i += 2
                continue
            if i + 4 > len(data):
                break
            seg = struct.unpack('>H', data[i + 2:i + 4])[0]
            i += 2 + seg
    raise RuntimeError('cannot read image size: %s' % path)


def dataloader_indices(generator_state: torch.Tensor, n_items: int, batch_size: int):
    """Replay one shuffled epoch the way RandomSampler + drop_last does."""
    generator = torch.Generator()
    generator.set_state(generator_state.detach().cpu().clone())
    order = torch.randperm(int(n_items), generator=generator).tolist()
    usable = (int(n_items) // int(batch_size)) * int(batch_size)
    return order[:usable]


def aug_fingerprint(seed: int, global_epoch: int, ordered_ids):
    """Epoch-aware augmentation identity, without reading pixels."""
    rows = []
    for sample_id in ordered_ids:
        rows.append({
            'id': str(sample_id),
            'aug_seed': stable_aug_seed(int(seed), int(global_epoch), str(sample_id)),
        })
    blob = json.dumps(rows, sort_keys=True).encode('utf-8')
    return hashlib.sha256(blob).hexdigest(), rows


def _moment_list(opt_state):
    state = opt_state['state']
    rows = []
    for key in state:
        bucket = state[key]
        step = bucket.get('step', 0)
        if torch.is_tensor(step):
            step = int(step.item())
        else:
            step = int(step)
        exp_avg = bucket['exp_avg'].detach().cpu()
        exp_avg_sq = bucket['exp_avg_sq'].detach().cpu()
        rows.append((step, exp_avg, exp_avg_sq))
    return rows


def moments_equal(opt_a, opt_b, tol: float = 0.0) -> bool:
    rows_a = _moment_list(opt_a)
    rows_b = _moment_list(opt_b)
    if len(rows_a) != len(rows_b):
        return False
    for (sa, aa, qa), (sb, ab, qb) in zip(rows_a, rows_b):
        if sa != sb:
            return False
        if not torch.allclose(aa, ab, atol=tol, rtol=0.0):
            return False
        if not torch.allclose(qa, qb, atol=tol, rtol=0.0):
            return False
    return True


def isolated_call(fn, train_generator, val_generator):
    """Run ``fn`` and put every restored RNG back, including the generators."""
    snapshot = capture_rng_state(train_generator, val_generator)
    try:
        return fn()
    finally:
        restore_rng_state(snapshot, train_generator, val_generator)


def gpu_memory_used_mib():
    try:
        text = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=memory.used',
             '--format=csv,noheader,nounits'],
            text=True).strip().splitlines()
        return int(text[0])
    except Exception:
        return None


def verify_source(path: str, split_dir: str, *, expect_epoch: int = HISTORICAL_SOURCE_EPOCH):
    """Check the Real internal-val best. Do not substitute another file."""
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    lowered = path.replace('\\', '/').lower()
    for banned in ('short_ft', 'test_select', 'official_test', 'visual_test'):
        if banned in lowered:
            raise RuntimeError(
                'source path looks like a short-ft or test export: %s' % path)
    pack = load_local_checkpoint(path)
    problems = []
    epoch = int(pack.get('epoch', -1))
    best_epoch = int(pack.get('best_epoch', -2))
    if epoch != best_epoch:
        problems.append('epoch %s != best_epoch %s' % (epoch, best_epoch))
    if not pack.get('validation_completed', False):
        problems.append('validation_completed is not true')
    if epoch != int(expect_epoch):
        problems.append(
            'pack epoch is %s; the recorded internal best for this file is %s. '
            'Not switching to another checkpoint.' % (epoch, expect_epoch))
    if pack.get('model_variant') != MODEL_VARIANT:
        problems.append('model_variant=%r' % pack.get('model_variant'))
    cfg = pack.get('config') if isinstance(pack.get('config'), dict) else {}
    expected_cfg = {
        'model_variant': MODEL_VARIANT,
        'enable_lightup': True,
        'gain_estimator': 'multiscale_spatial_v1',
        'gain_grid_policy': 'scaled_budget_v1',
        'matching_mode': 'topk_soft',
        'match_topk': 4,
        'match_temperature': 0.1,
        'use_global_illum': False,
        'use_ref_illum': False,
        'tile_size': 256,
        'tile_overlap': 96,
        'rec_w': 1.0,
        'ms_ssim_w': 1.0,
        'rec_loss_type': 'l1',
    }
    for key, value in expected_cfg.items():
        if cfg.get(key) != value:
            problems.append('config %s=%r expected %r' % (key, cfg.get(key), value))
    if 'optimizer_state_dict' not in pack or 'rng' not in pack:
        problems.append('optimizer or RNG is missing')
    if pack.get('scheduler_state_dict') is None:
        problems.append('scheduler state is missing')
    opt = pack.get('optimizer_state_dict') or {}
    groups = opt.get('param_groups') or []
    if len(groups) < 1:
        problems.append('optimizer has no param groups')
    identity = None
    if not problems:
        ns = SimpleNamespace(**dict(BASELINE_FIXED))
        for key, value in cfg.items():
            setattr(ns, key, value)
        ns.dataset_dir = cfg.get('dataset_dir')
        ns.train_ref_subdir = cfg.get('train_ref_subdir', ns.train_ref_subdir)
        ns.batch_size = int(cfg.get('batch_size', 4))
        _train, _val, identity = _load_locked_split(split_dir, ns)
        try:
            assert_split_identity(identity, pack['split_identity'], 'v3 source')
        except RuntimeError as exc:
            problems.append(str(exc))
    if problems:
        raise RuntimeError(
            'source checkpoint failed v3 checks:\n- ' + '\n- '.join(problems))
    steps = set()
    for bucket in (opt.get('state') or {}).values():
        step = bucket.get('step', None)
        if step is None:
            continue
        steps.add(int(step.item()) if torch.is_tensor(step) else int(step))
    return {
        'path': path,
        'sha256': sha256_file(path),
        'epoch': epoch,
        'best_epoch': best_epoch,
        'best_val_psnr': float(pack['best_val_psnr']),
        'global_step': int(pack['global_step']),
        'model_variant': pack['model_variant'],
        'run_id': pack.get('run_id'),
        'adam_steps': sorted(steps),
        'optimizer_lrs': [float(g.get('lr', 0.0)) for g in groups],
        'n_optimizer_groups': len(groups),
        'split_identity': identity,
        'config': cfg,
        'pack': pack,
    }


def make_arm_args(source_cfg: dict, arm: str, save_dir: str, split_dir: str,
                  *, num_workers: int = 4, cpu: bool = False):
    if arm not in ARM_WEIGHT:
        raise KeyError(arm)
    merged = dict(BASELINE_FIXED)
    merged.update(source_cfg)
    merged.update(MSGRAD_RECIPE)
    merged['msgrad_w'] = float(ARM_WEIGHT[arm])
    merged['loss_recipe'] = ARM_LOSS_RECIPE[arm]
    merged['experiment_version'] = EXPERIMENT_VERSION
    merged['training_recipe'] = TRAINING_RECIPE
    merged['experiment_arm'] = arm
    merged['scheduler_kind'] = ConstantLRSchedule.kind
    merged['adapt_epochs'] = ADAPT_EPOCHS
    merged['adapt_lr'] = ADAPT_LR
    merged['source_lr_rate'] = float(source_cfg.get('lr_rate'))
    merged['source_num_epochs'] = int(source_cfg.get('num_epochs', 0))
    # Effective lr of this stage. The source StepLR is not continued.
    merged['lr_rate'] = ADAPT_LR
    merged['val_every'] = 1
    merged['num_workers'] = int(num_workers)
    merged['persistent_workers'] = False
    merged['save_dir'] = save_dir
    merged['split_dir'] = split_dir
    merged['mode'] = 'train'
    merged['save_images'] = False
    merged['cpu'] = bool(cpu)
    merged['num_epochs'] = ADAPT_EPOCHS
    return SimpleNamespace(**merged)


def _arm_from_dir(arm_dir: str) -> str:
    name = os.path.basename(os.path.abspath(arm_dir))
    for arm, dirname in ARM_DIRNAME.items():
        if name == dirname:
            return arm
    raise RuntimeError('not a v3 arm directory: %s' % arm_dir)


def _check_pack_arm(pack, arm: str, arm_dir: str):
    cfg = pack.get('config') or {}
    if cfg.get('experiment_version') != EXPERIMENT_VERSION:
        raise RuntimeError(
            'pack is not v3 (experiment_version=%r)' % cfg.get('experiment_version'))
    if cfg.get('experiment_arm') != arm:
        raise RuntimeError(
            'refusing to load arm %r into %s' % (cfg.get('experiment_arm'), arm))
    if os.path.basename(os.path.abspath(arm_dir)) != ARM_DIRNAME[arm]:
        raise RuntimeError('arm directory does not match %s' % arm)
    saved = cfg.get('save_dir')
    if saved and os.path.abspath(saved) != os.path.abspath(arm_dir):
        raise RuntimeError(
            'checkpoint save_dir %s does not match %s; refusing to borrow the other arm'
            % (saved, arm_dir))
    if abs(float(cfg.get('msgrad_w', -1)) - float(ARM_WEIGHT[arm])) > 0.0:
        raise RuntimeError(
            'refusing to change msgrad_w from %s to %s'
            % (cfg.get('msgrad_w'), ARM_WEIGHT[arm]))
    if cfg.get('loss_recipe') != ARM_LOSS_RECIPE[arm]:
        raise RuntimeError('loss_recipe changed: %r' % cfg.get('loss_recipe'))
    if cfg.get('scheduler_kind') != ConstantLRSchedule.kind:
        raise RuntimeError('scheduler_kind changed: %r' % cfg.get('scheduler_kind'))
    if int(cfg.get('adapt_epochs', -1)) != ADAPT_EPOCHS:
        raise RuntimeError('adapt budget changed: %r' % cfg.get('adapt_epochs'))
    if abs(float(cfg.get('adapt_lr', -1)) - ADAPT_LR) > 0.0:
        raise RuntimeError('adapt lr changed: %r' % cfg.get('adapt_lr'))
    for key in _LOSS_LOCK_KEYS:
        if cfg.get(key) != MSGRAD_RECIPE[key]:
            raise RuntimeError(
                'refusing to change %s from %r to %r'
                % (key, cfg.get(key), MSGRAD_RECIPE[key]))
    got_w = [float(v) for v in cfg.get('msgrad_scale_weights', [])]
    if got_w != [float(v) for v in MSGRAD_RECIPE['msgrad_scale_weights']]:
        raise RuntimeError('refusing to change msgrad scale weights: %r' % got_w)


def _build_loaders(args, train_items, val_items):
    if getattr(args, 'persistent_workers', False):
        raise RuntimeError('persistent_workers is not allowed')
    train_set = BlockAmendTrainSet(
        train_items, crop_size=args.train_crop_size,
        ref_degrade=False, seed=args.seed)
    val_set = BlockAmendEvalSet(val_items)
    train_gen = torch.Generator()
    train_gen.manual_seed(int(args.seed))
    val_gen = torch.Generator()
    val_gen.manual_seed(int(args.seed) + 1009)
    workers = int(args.num_workers)
    train_loader = DataLoader(
        train_set, batch_size=int(args.batch_size), shuffle=True,
        num_workers=workers, drop_last=True,
        worker_init_fn=worker_init_fn if workers > 0 else None,
        generator=train_gen, persistent_workers=False)
    val_loader = DataLoader(
        val_set, batch_size=1, shuffle=False, num_workers=workers,
        worker_init_fn=worker_init_fn if workers > 0 else None,
        generator=val_gen, persistent_workers=False)
    return train_loader, val_loader, train_set, train_gen, val_gen


def _save_pack(path, *, model, opt, sched, epoch, adapt_epoch, global_step,
               best_val_psnr, best_epoch, best_adapt_epoch, validation_completed,
               args, split_identity, run_id, train_gen, val_gen,
               source_meta):
    rng_state = capture_rng_state(train_gen, val_gen)
    pack = build_checkpoint_pack(
        model=model, opt=opt, sched=sched,
        epoch=int(epoch), global_step=int(global_step),
        best_val_psnr=float(best_val_psnr), best_epoch=int(best_epoch),
        validation_completed=bool(validation_completed),
        args=args, split_identity=split_identity,
        init_scope='v3_derive',
        init_checkpoint=source_meta['source_checkpoint'],
        run_id=run_id, rng_state=rng_state,
        metric_protocol=PROTOCOL_NAME,
    )
    pack['experiment_version'] = EXPERIMENT_VERSION
    pack['experiment_arm'] = args.experiment_arm
    pack['adapt_epoch'] = int(adapt_epoch)
    pack['source_epoch'] = int(source_meta['source_epoch'])
    pack['global_epoch'] = int(epoch)
    pack['best_adapt_epoch'] = int(best_adapt_epoch)
    pack['scheduler_kind'] = ConstantLRSchedule.kind
    pack['source_scheduler_state_dict'] = source_meta['source_scheduler_state_dict']
    pack['source_checkpoint'] = source_meta['source_checkpoint']
    pack['source_sha256'] = source_meta['source_sha256']
    pack['source_run_id'] = source_meta['source_run_id']
    atomic_torch_save(pack, path)
    return pack


def _with_split_ids(identity, train_items, val_items, source_identity):
    """Keep the manifest order on the new pack and refuse a different source order."""
    train_ids = [str(item['id']) for item in train_items]
    val_ids = [str(item['id']) for item in val_items]
    saved = source_identity if isinstance(source_identity, dict) else {}
    if 'train_ids' in saved and [str(x) for x in saved['train_ids']] != train_ids:
        raise RuntimeError(
            'train id order does not match the source checkpoint; not swapping the split')
    if 'val_ids' in saved and [str(x) for x in saved['val_ids']] != val_ids:
        raise RuntimeError(
            'val id order does not match the source checkpoint; not swapping the split')
    out = dict(identity)
    out['train_ids'] = train_ids
    out['val_ids'] = val_ids
    return out


def derive_arm(source, arm: str, arm_dir: str, device, *, num_workers: int = 4,
               order_profile: str = '', order_evidence: str = ''):
    """Build one arm from the source pack. Does not train."""
    if os.path.isdir(arm_dir) and os.listdir(arm_dir):
        raise FileExistsError(
            'refusing to overwrite non-empty arm dir %s' % arm_dir)
    print('derive %s -> %s' % (arm, arm_dir), flush=True)
    os.makedirs(arm_dir, exist_ok=True)
    cfg = source['config']
    split_dir = source['split_dir']
    args = make_arm_args(
        cfg, arm, arm_dir, split_dir,
        num_workers=num_workers, cpu=device.type == 'cpu')
    args.dataset_dir = cfg['dataset_dir']
    train_items, val_items, identity = _load_locked_split(split_dir, args)
    assert_split_identity(identity, source['pack']['split_identity'], 'v3 derive')
    identity = _with_split_ids(
        identity, train_items, val_items, source['pack'].get('split_identity'))
    model = build_model(args, device)
    load_strict_state(
        model, source['path'], device=device, mode='resume',
        preloaded=source['pack'])
    # Moments before the lr edit, so the test can see they survive.
    opt, _unused_step = build_optimizer(model, args)
    from block_amend_optim import restore_optimizer_state
    basis = restore_optimizer_state(
        model, opt, source['pack']['optimizer_state_dict'], source['pack'],
        order_profile=order_profile, order_evidence=order_evidence)
    print('derive Adam restore method=%s profile=%s reordered=%s' % (
        basis['method'], basis['profile'] or '-', basis['reordered']), flush=True)
    moments_before = _moment_list(opt.state_dict())
    sched = ConstantLRSchedule(opt, ADAPT_LR)
    moments_after = _moment_list(opt.state_dict())
    if not moments_equal(
            {'state': {i: {'step': a[0], 'exp_avg': a[1], 'exp_avg_sq': a[2]}
                       for i, a in enumerate(moments_before)}},
            {'state': {i: {'step': a[0], 'exp_avg': a[1], 'exp_avg_sq': a[2]}
                       for i, a in enumerate(moments_after)}}):
        raise RuntimeError('setting lr to 1e-5 cleared or changed Adam moments')
    for group in opt.param_groups:
        if abs(float(group['lr']) - ADAPT_LR) > 1e-12:
            raise RuntimeError('derived lr is %s' % group['lr'])
    loaders = _build_loaders(args, train_items, val_items)
    _train_loader, _val_loader, _train_set, train_gen, val_gen = loaders
    # Loaders are built. Restore the source RNG last.
    restore_rng_state(source['pack']['rng'], train_gen, val_gen)
    run_id = 'v3-%s-%s' % (arm, source['sha256'][:8])
    source_meta = {
        'source_checkpoint': source['path'],
        'source_sha256': source['sha256'],
        'source_epoch': int(source['epoch']),
        'source_run_id': source['run_id'],
        'source_scheduler_state_dict': source['pack']['scheduler_state_dict'],
    }
    args.source_checkpoint = source['path']
    args.source_epoch = int(source['epoch'])
    args.source_run_id = source['run_id']
    args.source_global_step = int(source['global_step'])
    start_path = os.path.join(arm_dir, 'checkpoint_start.pt')
    _save_pack(
        start_path, model=model, opt=opt, sched=sched,
        epoch=int(source['epoch']), adapt_epoch=0,
        global_step=int(source['global_step']),
        best_val_psnr=-1.0, best_epoch=int(source['epoch']),
        best_adapt_epoch=-1, validation_completed=False,
        args=args, split_identity=identity, run_id=run_id,
        train_gen=train_gen, val_gen=val_gen, source_meta=source_meta)
    # Drop the live module. Training reloads this start so C1 cannot see C0.
    del model, opt
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return start_path


def _stamp_start_score(arm_dir: str, psnr: float, ssim: float):
    """Record the shared adapt-0 score without touching weights or RNG."""
    path = os.path.join(arm_dir, 'checkpoint_start.pt')
    pack = load_local_checkpoint(path)
    pack['best_val_psnr'] = float(psnr)
    pack['best_adapt_epoch'] = 0
    pack['best_epoch'] = int(pack['source_epoch'])
    pack['validation_completed'] = True
    pack['adapt0_psnr'] = float(psnr)
    pack['adapt0_ssim'] = float(ssim)
    atomic_torch_save(pack, path)
    best = os.path.join(arm_dir, 'checkpoint_best_val_psnr.pt')
    atomic_torch_save(pack, best)


def fairness_report(c0_start: str, c1_start: str) -> dict:
    a = load_local_checkpoint(c0_start)
    b = load_local_checkpoint(c1_start)
    problems = []
    if a.get('source_sha256') != b.get('source_sha256'):
        problems.append('source sha256 differs')
    sa, sb = a['model_state_dict'], b['model_state_dict']
    if set(sa) != set(sb):
        problems.append('model key set differs')
    else:
        for key in sa:
            if not torch.equal(sa[key], sb[key]):
                problems.append('weight mismatch %s' % key)
                break
    if not moments_equal(a['optimizer_state_dict'], b['optimizer_state_dict']):
        problems.append('Adam moments or steps differ')
    la = [float(g['lr']) for g in a['optimizer_state_dict']['param_groups']]
    lb = [float(g['lr']) for g in b['optimizer_state_dict']['param_groups']]
    if la != lb or any(abs(v - ADAPT_LR) > 1e-12 for v in la):
        problems.append('lrs %s vs %s' % (la, lb))
    if a['global_step'] != b['global_step'] or a['source_epoch'] != b['source_epoch']:
        problems.append('step or source epoch differs')
    ra, rb = a['rng'], b['rng']
    for key in ('python_random', 'numpy', 'torch_cpu', 'train_generator', 'val_generator'):
        if torch.is_tensor(ra[key]) or torch.is_tensor(rb[key]):
            if not torch.equal(ra[key].cpu(), rb[key].cpu()):
                problems.append('rng mismatch %s' % key)
        elif ra[key] != rb[key]:
            problems.append('rng mismatch %s' % key)
    cuda_a, cuda_b = ra.get('torch_cuda'), rb.get('torch_cuda')
    if (cuda_a is None) != (cuda_b is None) or (
            cuda_a is not None and len(cuda_a) != len(cuda_b)):
        problems.append('rng mismatch torch_cuda')
    elif cuda_a is not None:
        for index, (left, right) in enumerate(zip(cuda_a, cuda_b)):
            if not torch.equal(left.cpu(), right.cpu()):
                problems.append('rng mismatch torch_cuda[%d]' % index)
                break
    ignore = {
        'experiment_arm', 'loss_recipe', 'msgrad_w', 'save_dir',
    }
    ca, cb = a['config'], b['config']
    keys = set(ca) | set(cb)
    for key in sorted(keys):
        if key in ignore:
            continue
        if ca.get(key) != cb.get(key):
            problems.append('config mismatch %s' % key)
    if problems:
        raise RuntimeError('C0/C1 start states are not the same:\n- ' + '\n- '.join(problems))
    n_items = int(a['split_identity']['train_count'])
    order = dataloader_indices(
        a['rng']['train_generator'], n_items, int(a['config']['batch_size']))
    ids = a['split_identity']['train_ids']
    ordered_ids = [ids[i] for i in order[:int(a['config']['batch_size'])]]
    fp, _rows = aug_fingerprint(
        int(a['config']['seed']),
        training_epoch_index(int(a['source_epoch']), 1),
        ordered_ids)
    return {
        'ok': True,
        'source_sha256': a['source_sha256'],
        'global_step': int(a['global_step']),
        'source_epoch': int(a['source_epoch']),
        'lr': la,
        'first_batch_ids': ordered_ids,
        'first_epoch_aug_fingerprint': fp,
        'first_global_epoch': training_epoch_index(int(a['source_epoch']), 1),
    }


def build_probe_manifest(train_items):
    chosen = select_probe_ids([rec['id'] for rec in train_items], PROBE_N)
    by_id = {rec['id']: rec for rec in train_items}
    rows = []
    for sample_id in chosen:
        rec = by_id[sample_id]
        height, width = read_hw(rec['low'])
        box = probe_origin(sample_id, height, width, PROBE_CROP)
        if box is None:
            raise RuntimeError(
                'probe image %s is %dx%d, smaller than %d' % (
                    sample_id, height, width, PROBE_CROP))
        rows.append({
            'id': sample_id,
            'y0': box[0], 'x0': box[1], 'y1': box[2], 'x1': box[3],
            'crop': PROBE_CROP,
            'hw': [height, width],
            'low': rec['low'], 'normal': rec['normal'], 'ref': rec['ref'],
            'augment': 'none',
        })
    return {
        'protocol': 'v3_msgrad_probe_v1',
        'n': len(rows),
        'shared': True,
        'samples': rows,
    }


def build_roi_plan(val_ids, audit_path: str = AUDIT_ROI):
    with open(audit_path) as handle:
        rows = json.load(handle)
    val_set = set(str(x) for x in val_ids)
    kept, missing = [], []
    for row in rows:
        if row.get('dataset') != 'lolv2_real':
            continue
        if str(row['id']) not in val_set:
            missing.append(str(row['id']))
            continue
        kept.append(row)
    plan = {
        'source': audit_path,
        'selection': 'reused_oversmooth_audit_v1',
        'missing_from_val': missing,
        'n': len(kept),
        'samples': kept,
    }
    if not kept:
        plan['selection'] = 'needs_gt_fallback'
        plan['fallback_reason'] = 'no oversmoothing-audit Real id is in this val split'
    return plan


def _load_rgb_tensor(path: str, y0, x0, y1, x1, device):
    from imageio.v2 import imread
    arr = imread(path)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    arr = arr[..., :3]
    crop = arr[y0:y1, x0:x1]
    if crop.shape[0] != (y1 - y0) or crop.shape[1] != (x1 - x0):
        raise RuntimeError('crop out of bounds for %s' % path)
    tensor = torch.from_numpy(np.ascontiguousarray(crop).transpose(2, 0, 1)).float()
    tensor = tensor / 127.5 - 1.0
    return tensor.unsqueeze(0).to(device)


def _write_png(path, chw_neg11):
    from imageio.v2 import imwrite
    os.makedirs(os.path.dirname(path), exist_ok=True)
    imwrite(path, to_uint8_png(chw_neg11))


def _write_zoom(path, chw_neg11):
    from diagnostics.oversmooth_audit_lib import nearest_zoom
    from imageio.v2 import imwrite
    os.makedirs(os.path.dirname(path), exist_ok=True)
    imwrite(path, nearest_zoom(to_uint8_png(chw_neg11), 4))


def _roi_metrics(pred_chw, gt_chw):
    from diagnostics.oversmooth_audit_lib import (
        edge_mask_from_gt, edge_profile, gradient_bundle, sobel, y_prime,
    )
    pred = ((pred_chw.detach().float().cpu() + 1.0) * 0.5).permute(1, 2, 0).numpy()
    gt = ((gt_chw.detach().float().cpu() + 1.0) * 0.5).permute(1, 2, 0).numpy()
    bundle = gradient_bundle(pred, gt)
    py, gy = y_prime(pred), y_prime(gt)
    gx, gy_s, _mag = sobel(gy)
    profile = edge_profile(py, gy, gx, gy_s, edge_mask_from_gt(gt))
    # JSON-safe copy. Metrics come from the float crop, not the PNG.
    out = {}
    for key, value in bundle.items():
        if isinstance(value, (float, int)) or value is None:
            out[key] = value
        elif isinstance(value, (np.floating, np.integer)):
            out[key] = value.item()
    out['profile_status'] = profile.get('status')
    out['profile_width_10_90'] = profile.get('width_10_90')
    out['profile_reason'] = profile.get('reason')
    out['metric_domain'] = 'raw_float_01_unclipped'
    return out


def evaluate_arm(model, val_loader, args, device, msgrad, *, adapt_epoch: int,
                 source_epoch: int, roi_plan=None, out_dirs=None):
    """One tiled pass: official PSNR/SSIM, raw msgrad, and optional ROI crops."""
    model.eval()
    msgrad_mod = msgrad or MultiScaleSignedGradientLoss()
    rows = []
    psnr_sum = ssim_sum = 0.0
    s0 = s1 = combined = 0.0
    frac_lt0 = frac_gt1 = 0.0
    raw_min = 1e9
    raw_max = -1e9
    roi_by_id = {}
    if roi_plan:
        for sample in roi_plan.get('samples') or []:
            roi_by_id[str(sample['id'])] = sample
    roi_rows = []
    with torch.no_grad():
        for batch in val_loader:
            lr = batch['LR'].to(device)
            lrsr = batch['LR_sr'].to(device)
            hr = batch['HR'].to(device)
            ref = batch['Ref'].to(device)
            refsr = batch['Ref_sr'].to(device)
            sid = batch['id'][0] if isinstance(batch['id'], (list, tuple)) else batch['id']
            sr = tiled_forward(
                model, lr, lrsr, ref, refsr,
                tile_size=args.tile_size, overlap=args.tile_overlap,
                apply_illum=True, apply_ref_illum=True)
            metrics = metrics_rgb_float_clipped_v1(sr, hr)
            parts = msgrad_mod.forward_parts(sr, hr)
            metrics['id'] = str(sid)
            metrics['msgrad_s0_raw'] = float(parts['s0'])
            metrics['msgrad_s1_raw'] = float(parts['s1'])
            metrics['msgrad_combined_raw'] = float(parts['combined'])
            rows.append(metrics)
            psnr_sum += metrics['psnr_rgb']
            ssim_sum += metrics['ssim_rgb']
            s0 += metrics['msgrad_s0_raw']
            s1 += metrics['msgrad_s1_raw']
            combined += metrics['msgrad_combined_raw']
            frac_lt0 += metrics['frac_lt0']
            frac_gt1 += metrics['frac_gt1']
            raw_min = min(raw_min, metrics['raw_min'])
            raw_max = max(raw_max, metrics['raw_max'])
            sample = roi_by_id.get(str(sid))
            if sample and out_dirs and int(adapt_epoch) in MONITOR_EPOCHS:
                roi_rows.extend(_save_rois(
                    sr, hr, sample, out_dirs, int(adapt_epoch)))
            del sr, lr, lrsr, hr, ref, refsr
    n = max(len(rows), 1)
    summary = {
        'protocol': PROTOCOL_NAME,
        'experiment_version': EXPERIMENT_VERSION,
        'adapt_epoch': int(adapt_epoch),
        'global_epoch': training_epoch_index(source_epoch, adapt_epoch),
        'n': len(rows),
        'psnr_rgb_mean': psnr_sum / n,
        'ssim_rgb_mean': ssim_sum / n,
        'msgrad_s0_mean': s0 / n,
        'msgrad_s1_mean': s1 / n,
        'msgrad_combined_mean': combined / n,
        'frac_lt0_mean': frac_lt0 / n,
        'frac_gt1_mean': frac_gt1 / n,
        'raw01_min': raw_min,
        'raw01_max': raw_max,
        'per_image': rows,
        'note': 'C0 and C1 total_loss values are different objectives and are not compared.',
    }
    if out_dirs:
        name = 'val_metrics_adapt_%05d.json' % int(adapt_epoch)
        for directory in out_dirs:
            with open(os.path.join(directory, name), 'w') as handle:
                json.dump(summary, handle)
            if roi_rows:
                mon = os.path.join(
                    directory, 'monitor', 'adapt_%05d' % int(adapt_epoch))
                os.makedirs(mon, exist_ok=True)
                with open(os.path.join(mon, 'roi_metrics.json'), 'w') as handle:
                    json.dump(roi_rows, handle, indent=2)
    return summary


def _save_rois(sr, hr, sample, out_dirs, adapt_epoch):
    rows = []
    sid = str(sample['id'])
    windows = (sample.get('rois') or {}).get('rois') or []
    for window in windows:
        if 'y0' not in window:
            continue
        y0, x0, y1, x1 = (int(window['y0']), int(window['x0']),
                          int(window['y1']), int(window['x1']))
        if y1 > sr.shape[-2] or x1 > sr.shape[-1]:
            rows.append({
                'id': sid, 'kind': window.get('kind'), 'status': 'out_of_bounds',
                'y0': y0, 'x0': x0, 'y1': y1, 'x1': x1,
            })
            continue
        pred = sr[0, :, y0:y1, x0:x1]
        gt = hr[0, :, y0:y1, x0:x1]
        metrics = _roi_metrics(pred, gt)
        metrics.update({
            'id': sid,
            'kind': window.get('kind'),
            'roi_status': window.get('status'),
            'y0': y0, 'x0': x0, 'y1': y1, 'x1': x1,
            'adapt_epoch': int(adapt_epoch),
        })
        rows.append(metrics)
        kind = window.get('kind') or 'roi'
        for directory in out_dirs:
            folder = os.path.join(
                directory, 'monitor', 'adapt_%05d' % int(adapt_epoch),
                'roi', sid)
            _write_png(os.path.join(folder, '%s_x1.png' % kind), pred)
            _write_zoom(os.path.join(folder, '%s_x4.png' % kind), pred)
            _write_png(os.path.join(folder, '%s_gt_x1.png' % kind), gt)
            _write_zoom(os.path.join(folder, '%s_gt_x4.png' % kind), gt)
    return rows



def run_probe_isolated(model, probe, device, msgrad, train_gen, val_gen, out_dirs, adapt_epoch):
    holder = {}

    def _call():
        rows = []
        was_training = model.training
        model.eval()
        try:
            module = msgrad or MultiScaleSignedGradientLoss()
            with torch.no_grad():
                for sample in probe['samples']:
                    lr = _load_rgb_tensor(
                        sample['low'], sample['y0'], sample['x0'],
                        sample['y1'], sample['x1'], device)
                    hr = _load_rgb_tensor(
                        sample['normal'], sample['y0'], sample['x0'],
                        sample['y1'], sample['x1'], device)
                    ref = _load_rgb_tensor(
                        sample['ref'], sample['y0'], sample['x0'],
                        sample['y1'], sample['x1'], device)
                    sr = model(lr=lr, lrsr=lr, ref=ref, refsr=ref)[0]
                    metrics = metrics_rgb_float_clipped_v1(sr, hr)
                    parts = module.forward_parts(sr, hr)
                    row = {
                        'id': sample['id'],
                        'l1_raw': float(torch.nn.functional.l1_loss(sr, hr)),
                        'psnr_rgb': metrics['psnr_rgb'],
                        'ssim_rgb': metrics['ssim_rgb'],
                        'msgrad_combined_raw': float(parts['combined']),
                        'msgrad_s0_raw': float(parts['s0']),
                        'msgrad_s1_raw': float(parts['s1']),
                        'frac_lt0': metrics['frac_lt0'],
                        'frac_gt1': metrics['frac_gt1'],
                    }
                    rows.append(row)
                    png = to_uint8_png(sr[0])
                    for directory in out_dirs:
                        folder = os.path.join(
                            directory, 'monitor', 'adapt_%05d' % int(adapt_epoch),
                            'probe')
                        os.makedirs(folder, exist_ok=True)
                        from imageio.v2 import imwrite
                        imwrite(os.path.join(folder, '%s.png' % sample['id']), png)
                    del sr, lr, hr, ref
        finally:
            model.train(was_training)
        holder['rows'] = rows

    isolated_call(_call, train_gen, val_gen)
    rows = holder['rows']
    for directory in out_dirs:
        folder = os.path.join(
            directory, 'monitor', 'adapt_%05d' % int(adapt_epoch))
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, 'probe_metrics.json'), 'w') as handle:
            json.dump({
                'adapt_epoch': int(adapt_epoch),
                'kind': 'train_probe',
                'n': len(rows),
                'psnr_mean': float(np.mean([r['psnr_rgb'] for r in rows])),
                'l1_mean': float(np.mean([r['l1_raw'] for r in rows])),
                'msgrad_mean': float(np.mean([r['msgrad_combined_raw'] for r in rows])),
                'samples': rows,
                'note': 'Train probe. Not mixed into the internal-val mean.',
            }, handle, indent=2)
    return rows


def _append_jsonl(path, row):
    with open(path, 'a') as handle:
        handle.write(json.dumps(row) + '\n')


def _open_for_train(arm_dir, arm, device, which: str, *,
                    order_profile: str = '', order_evidence: str = ''):
    path = os.path.join(arm_dir, which)
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    pack = load_local_checkpoint(path)
    _check_pack_arm(pack, arm, arm_dir)
    cfg = dict(pack['config'])
    args = SimpleNamespace(**cfg)
    args.cpu = device.type == 'cpu'
    args.persistent_workers = False
    if not getattr(args, 'split_dir', None):
        src = pack.get('source_checkpoint') or cfg.get('source_checkpoint')
        inferred = os.path.join(os.path.dirname(os.path.abspath(src or '')), 'splits')
        if not src or not os.path.isdir(inferred):
            raise RuntimeError(
                'v3 checkpoint has no split_dir and %s is not a split directory'
                % inferred)
        args.split_dir = inferred
        print('split_dir recovered from source pack: %s' % inferred, flush=True)
    model = build_model(args, device)
    load_strict_state(model, path, device=device, mode='resume', preloaded=pack)
    opt, _unused = build_optimizer(model, args)
    from block_amend_optim import restore_optimizer_state
    basis = restore_optimizer_state(
        model, opt, pack['optimizer_state_dict'], pack,
        order_profile=order_profile, order_evidence=order_evidence)
    print('resume Adam restore method=%s profile=%s reordered=%s. %s' % (
        basis['method'], basis['profile'] or '-', basis['reordered'],
        basis['boundary']), flush=True)
    sched = ConstantLRSchedule(opt, float(cfg['adapt_lr']))
    sched.load_state_dict(pack['scheduler_state_dict'])
    train_items, val_items, identity = _load_locked_split(args.split_dir, args)
    assert_split_identity(identity, pack['split_identity'], 'v3 %s' % which)
    loaders = _build_loaders(args, train_items, val_items)
    restore_rng_state(pack['rng'], loaders[3], loaders[4])
    modules = get_loss_dict_enhance(args, None)
    metric = modules.get('msgrad_loss') or MultiScaleSignedGradientLoss().to(device)
    return {
        'pack': pack, 'args': args, 'model': model, 'opt': opt, 'sched': sched,
        'loaders': loaders, 'identity': identity, 'modules': modules,
        'metric': metric, 'train_items': train_items, 'val_items': val_items,
    }


def train_arm(arm_dir: str, device, *, monitor_dirs=None,
              order_profile: str = '', order_evidence: str = ''):
    """Continue one arm from its own last, or from its start if no last exists.

    Does not read the other arm. A failed arm raises instead of borrowing weights.
    """
    arm = _arm_from_dir(arm_dir)
    last = os.path.join(arm_dir, 'checkpoint_last.pt')
    which = 'checkpoint_last.pt' if os.path.isfile(last) else 'checkpoint_start.pt'
    state = _open_for_train(
        arm_dir, arm, device, which,
        order_profile=order_profile, order_evidence=order_evidence)
    pack = state['pack']
    args = state['args']
    model = state['model']
    opt = state['opt']
    sched = state['sched']
    train_loader, val_loader, train_set, train_gen, val_gen = state['loaders']
    source_epoch = int(pack['source_epoch'])
    done = int(pack['adapt_epoch'])
    budget = int(args.adapt_epochs)
    if budget != ADAPT_EPOCHS:
        raise RuntimeError('adapt budget is locked at %d' % ADAPT_EPOCHS)
    global_step = int(pack['global_step'])
    best_psnr = float(pack.get('best_val_psnr', -1.0))
    best_adapt = int(pack.get('best_adapt_epoch', -1))
    best_global = int(pack.get('best_epoch', source_epoch))
    probe = json.load(open(os.path.join(
        os.path.dirname(arm_dir), 'protocol', 'probe_manifest.json')))
    roi_plan = json.load(open(os.path.join(
        os.path.dirname(arm_dir), 'protocol', 'roi_manifest.json')))
    out_dirs = monitor_dirs or [arm_dir]
    log_path = os.path.join(arm_dir, 'epoch_log.jsonl')
    if done >= budget:
        return {'status': 'already_complete', 'adapt_epoch': done}
    first_train_batch = done == 0 and not os.path.isfile(
        os.path.join(arm_dir, 'grad_probe.json'))
    run_id = pack['run_id']
    source_meta = {
        'source_checkpoint': pack['source_checkpoint'],
        'source_sha256': pack['source_sha256'],
        'source_epoch': source_epoch,
        'source_run_id': pack.get('source_run_id'),
        'source_scheduler_state_dict': pack['source_scheduler_state_dict'],
    }
    for adapt in range(done + 1, budget + 1):
        global_epoch = training_epoch_index(source_epoch, adapt)
        print('train %s adapt %d/%d global_epoch %d' % (
            arm, adapt, budget, global_epoch), flush=True)
        train_set.set_epoch(global_epoch)
        model.train()
        for group in opt.param_groups:
            if abs(float(group['lr']) - ADAPT_LR) > 1e-12:
                raise RuntimeError(
                    'lr left the constant schedule: %s' % group['lr'])
        sums = {}
        n_seen = 0
        n_batches = 0
        for i_batch, batch in enumerate(train_loader):
            opt.zero_grad(set_to_none=True)
            lr = batch['LR'].to(device)
            hr = batch['HR'].to(device)
            ref = batch['Ref'].to(device)
            sid = batch.get('id', '?')
            sr = model(lr=lr, lrsr=lr, ref=ref, refsr=ref)[0]
            probe_this = first_train_batch and i_batch == 0
            if probe_this:
                # The diagnostic grad must not already be sitting in parameter.grad.
                for _name, param in model.named_parameters():
                    if param.grad is not None:
                        raise RuntimeError('parameter.grad was set before the probe')
            _loss, terms, grad_probe = backward_training_loss(
                model, sr, hr, state['modules'], args, global_epoch,
                i_batch + 1, sid, metric_msgrad=state['metric'],
                probe_sr_grads=probe_this)
            if probe_this:
                with open(os.path.join(arm_dir, 'grad_probe.json'), 'w') as handle:
                    json.dump({
                        'adapt_epoch': 1,
                        'global_epoch': global_epoch,
                        'arm': arm,
                        **grad_probe,
                        'note': (
                            'autograd.grad on sr only. parameter.grad was empty '
                            'before the real backward. 0.1 is the diagnostic '
                            'scale, applied by the objective only when msgrad_w is 0.1.'
                        ),
                    }, handle, indent=2)
                first_train_batch = False
            opt.step()
            global_step += 1
            n_batches += 1
            batch_n = int(sr.shape[0])
            n_seen += batch_n
            floats = term_floats(terms)
            stats = overrun_stats(sr_to_01_raw(sr))
            for key, value in floats.items():
                sums[key] = sums.get(key, 0.0) + float(value) * batch_n
            sums['frac_lt0'] = sums.get('frac_lt0', 0.0) + stats['frac_lt0'] * batch_n
            sums['frac_gt1'] = sums.get('frac_gt1', 0.0) + stats['frac_gt1'] * batch_n
            del sr, lr, hr, ref
        if n_batches == 0 or n_seen == 0:
            raise RuntimeError('adapt epoch %d had no samples' % adapt)
        sched.step()
        for group in opt.param_groups:
            if abs(float(group['lr']) - ADAPT_LR) > 1e-12:
                raise RuntimeError('lr changed after the constant step')
        summary = evaluate_arm(
            model, val_loader, args, device, state['metric'],
            adapt_epoch=adapt, source_epoch=source_epoch,
            roi_plan=roi_plan, out_dirs=out_dirs)
        if int(adapt) in MONITOR_EPOCHS:
            run_probe_isolated(
                model, probe, device, state['metric'], train_gen, val_gen,
                out_dirs, adapt)
        improved = summary['psnr_rgb_mean'] > best_psnr
        if improved:
            best_psnr = float(summary['psnr_rgb_mean'])
            best_adapt = int(adapt)
            best_global = global_epoch
        means = {key: sums[key] / n_seen for key in sums}
        row = {
            'arm': arm,
            'adapt_epoch': adapt,
            'global_epoch': global_epoch,
            'global_step': global_step,
            'lr': float(opt.param_groups[0]['lr']),
            'n_samples': n_seen,
            'val_psnr': summary['psnr_rgb_mean'],
            'val_ssim': summary['ssim_rgb_mean'],
            'val_msgrad': summary['msgrad_combined_mean'],
            'best_adapt_epoch': best_adapt,
            'best_val_psnr': best_psnr,
            **means,
        }
        _append_jsonl(log_path, row)
        print(
            'done %s adapt %d global_epoch %d step %d lr %.8g '
            'l1 %.6f msssim %.6f msgrad %.6f weighted %.6f total %.6f '
            'val_psnr %.4f val_ssim %.4f val_msgrad %.6f '
            'best_adapt %d best_psnr %.4f' % (
                arm, adapt, global_epoch, global_step, row['lr'],
                means.get('l1_raw', 0.0), means.get('ms_ssim_raw', 0.0),
                means.get('msgrad_combined_raw', 0.0),
                means.get('msgrad_weighted', 0.0), means.get('total_loss', 0.0),
                row['val_psnr'], row['val_ssim'], row['val_msgrad'],
                best_adapt, best_psnr),
            flush=True)
        saved = _save_pack(
            os.path.join(arm_dir, 'checkpoint_last.pt'),
            model=model, opt=opt, sched=sched,
            epoch=global_epoch, adapt_epoch=adapt, global_step=global_step,
            best_val_psnr=best_psnr, best_epoch=best_global,
            best_adapt_epoch=best_adapt, validation_completed=True,
            args=args, split_identity=state['identity'], run_id=run_id,
            train_gen=train_gen, val_gen=val_gen, source_meta=source_meta)
        atomic_torch_save(
            saved, os.path.join(arm_dir, 'checkpoint_adapt_%04d.pt' % adapt))
        if improved:
            atomic_torch_save(
                saved, os.path.join(arm_dir, 'checkpoint_best_val_psnr.pt'))
    del model
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return {
        'status': 'complete',
        'best_adapt_epoch': best_adapt,
        'best_val_psnr': best_psnr,
        'best_is_start': best_adapt == 0,
    }


def ensure_protocol(run_dir: str, source, train_items, val_items):
    protocol = os.path.join(run_dir, 'protocol')
    os.makedirs(protocol, exist_ok=True)
    probe_path = os.path.join(protocol, 'probe_manifest.json')
    roi_path = os.path.join(protocol, 'roi_manifest.json')
    if not os.path.isfile(probe_path):
        with open(probe_path, 'w') as handle:
            json.dump(build_probe_manifest(train_items), handle, indent=2)
    if not os.path.isfile(roi_path):
        plan = build_roi_plan([rec['id'] for rec in val_items])
        if not plan['samples']:
            plan = _fallback_rois(val_items)
        with open(roi_path, 'w') as handle:
            json.dump(plan, handle, indent=2)
    spec = {
        'experiment_version': EXPERIMENT_VERSION,
        'model_variant': MODEL_VARIANT,
        'training_recipe': TRAINING_RECIPE,
        'arms': {
            ARM_C0: {'msgrad_w': 0.0, 'loss_recipe': ARM_LOSS_RECIPE[ARM_C0]},
            ARM_C1: {'msgrad_w': 0.1, 'loss_recipe': ARM_LOSS_RECIPE[ARM_C1]},
        },
        'order': [ARM_C0, ARM_C1],
        'adapt_epochs': ADAPT_EPOCHS,
        'adapt_lr': ADAPT_LR,
        'source_checkpoint': source['path'],
        'source_sha256': source['sha256'],
        'source_epoch': source['epoch'],
        'source_global_step': source['global_step'],
        'msgrad_recipe': MSGRAD_RECIPE,
        'monitor_epochs': list(MONITOR_EPOCHS),
        'selection_metric': 'internal val mean PSNR (rgb_float_clipped_v1)',
        'notes': [
            'v3 changes the training objective only.',
            'lambda 0.1 is a fixed candidate, not a searched optimum.',
            '20 adapt epochs from a shared start, not a fresh 100-epoch run.',
            'A sharper edge that moves away from GT is not an improvement.',
            'The diagnostic did not prove that L1/MS-SSIM caused the soft look.',
        ],
    }
    with open(os.path.join(protocol, 'protocol.json'), 'w') as handle:
        json.dump(spec, handle, indent=2)
    return probe_path, roi_path


def _fallback_rois(val_items):
    """Used only when the audit ROI list is not in this val split."""
    from diagnostics.oversmooth_audit_lib import choose_rois
    from imageio.v2 import imread
    ids = sorted(
        (str(rec['id']) for rec in val_items),
        key=lambda s: hashlib.sha256(
            ('v3_msgrad_roi_fallback_v1|%s' % s).encode()).hexdigest())[:12]
    by_id = {rec['id']: rec for rec in val_items}
    samples = []
    for sample_id in ids:
        gt = imread(by_id[sample_id]['normal'])
        if gt.dtype != np.uint8:
            raise RuntimeError('fallback GT is not uint8: %s' % sample_id)
        samples.append({
            'dataset': 'lolv2_real',
            'id': sample_id,
            'rois': choose_rois(gt),
        })
    return {
        'source': 'gt_rule_fallback',
        'selection': 'gt_only_choose_rois',
        'n': len(samples),
        'samples': samples,
    }


def preflight(run_dir: str, source_path: str = REAL_SOURCE, split_dir: str = REAL_SPLIT,
              *, smoke: bool = False, cpu: bool = False):
    prefer_local_torch_home()
    os.makedirs(os.path.join(run_dir, 'preflight'), exist_ok=True)
    os.makedirs(os.path.join(run_dir, 'protocol'), exist_ok=True)
    for arm in (ARM_C0, ARM_C1):
        arm_dir = os.path.join(run_dir, ARM_DIRNAME[arm])
        if os.path.isdir(arm_dir) and os.listdir(arm_dir):
            raise FileExistsError(
                'preflight refuses to touch a non-empty arm dir %s' % arm_dir)
    before = sha256_file(source_path)
    source = verify_source(source_path, split_dir)
    source['split_dir'] = split_dir
    train_items, val_items, identity = _load_locked_split(
        split_dir, SimpleNamespace(
            dataset_dir=source['config']['dataset_dir'],
            train_ref_subdir=source['config'].get('train_ref_subdir', 'nanobanana_ref_v2'),
            batch_size=int(source['config'].get('batch_size', 4)),
        ))
    assert_split_identity(identity, source['pack']['split_identity'], 'preflight')
    ensure_protocol(run_dir, source, train_items, val_items)
    vgg = os.path.join(
        os.environ.get('TORCH_HOME', ''), 'hub', 'checkpoints', 'vgg19-dcbb9e9d.pth')
    report = {
        'ok': True,
        'training_started': False,
        'source': {k: source[k] for k in source if k not in ('pack', 'config', 'split_identity')},
        'split_train': identity.get('train_count'),
        'split_val': identity.get('val_count'),
        'vgg19_cache': vgg if os.path.isfile(vgg) else '',
        'gpu_memory_used_mib': gpu_memory_used_mib(),
        'smoke': {'ran': False, 'reason': 'not requested'},
    }
    if smoke:
        used = gpu_memory_used_mib()
        if used is not None and used > 500 and not cpu:
            report['smoke'] = {
                'ran': False,
                'reason': 'GPU memory in use (%d MiB); smoke was not started' % used,
            }
        else:
            report['smoke'] = smoke_real(source, cpu=cpu)
    after = sha256_file(source_path)
    report['source_sha256_unchanged'] = before == after
    if before != after:
        raise RuntimeError('source checkpoint bytes changed during preflight')
    # Drop the live pack before writing the report.
    source.pop('pack', None)
    with open(os.path.join(run_dir, 'preflight', 'report.json'), 'w') as handle:
        json.dump(report, handle, indent=2)
    return report


def smoke_real(source, *, cpu: bool = False):
    """One real forward/backward. Does not save a checkpoint or step into the source."""
    prefer_local_torch_home()
    vgg = os.path.join(
        os.environ.get('TORCH_HOME', ''), 'hub', 'checkpoints', 'vgg19-dcbb9e9d.pth')
    if not os.path.isfile(vgg):
        return {'ran': False, 'reason': 'VGG cache missing at %s' % vgg}
    if cpu or not torch.cuda.is_available():
        device = torch.device('cpu')
    else:
        device = torch.device('cuda')
    before = sha256_file(source['path'])
    args = make_arm_args(
        source['config'], ARM_C1, save_dir='', split_dir=source['split_dir'],
        num_workers=0, cpu=device.type == 'cpu')
    model = build_model(args, device)
    keys_before = tuple(model.state_dict().keys())
    load_strict_state(
        model, source['path'], device=device, mode='resume', preloaded=source['pack'])
    model.train()
    torch.manual_seed(0)
    lr = torch.rand(1, 3, 64, 64, device=device) * 0.4 - 1.0
    hr = torch.rand(1, 3, 64, 64, device=device) * 2.0 - 1.0
    ref = torch.rand(1, 3, 64, 64, device=device) * 2.0 - 1.0
    ref.requires_grad_(True)
    modules = get_loss_dict_enhance(args, None)
    sr = model(lr=lr, lrsr=lr, ref=ref, refsr=ref)[0]
    # Old objective and the added term, weight applied once.
    old_args = SimpleNamespace(rec_w=1.0, ms_ssim_w=1.0, msgrad_w=0.0)
    old_modules = {
        'rec_loss': modules['rec_loss'],
        'ms_ssim_loss': modules['ms_ssim_loss'],
    }
    from loss.block_amend_objective import compute_training_loss
    total, _terms, _probe = compute_training_loss(sr, hr, modules, args)
    old, _o, _p = compute_training_loss(sr, hr, old_modules, old_args)
    raw = modules['msgrad_loss'].forward_parts(sr, hr)['combined']
    if not torch.allclose(total, old + 0.1 * raw, atol=1e-6, rtol=1e-5):
        raise RuntimeError('smoke total is not old + 0.1 * msgrad')
    model.zero_grad(set_to_none=True)
    raw.backward(retain_graph=True)
    named = dict(model.named_parameters())
    def _any(prefix):
        grads = [p.grad for n, p in named.items()
                 if prefix in n and p.grad is not None]
        return len(grads) > 0 and any(torch.isfinite(g).all() and float(g.abs().sum()) > 0 for g in grads)
    gain_ok = _any('spatial_gain')
    trunk_ok = _any('coarse_freq_block') or _any('SFE') or _any('conv_tail')
    ref_ok = _any('RefCorrection')
    lte_frozen = all(
        (not p.requires_grad) and p.grad is None
        for n, p in named.items() if n.startswith('LTE.'))
    ref_flows = ref.grad is not None and torch.isfinite(ref.grad).all() and float(ref.grad.abs().sum()) > 0
    keys_after = tuple(model.state_dict().keys())
    if not (gain_ok and trunk_ok and ref_ok and lte_frozen and ref_flows):
        raise RuntimeError(
            'smoke gradient path failed gain=%s trunk=%s ref=%s lte_frozen=%s ref_input=%s'
            % (gain_ok, trunk_ok, ref_ok, lte_frozen, ref_flows))
    if keys_before != keys_after:
        raise RuntimeError('model state_dict keys changed during the smoke')
    # One optimizer step in memory only. The source file is not written.
    model.zero_grad(set_to_none=True)
    sr2 = model(lr=lr.detach(), lrsr=lr.detach(), ref=ref.detach(), refsr=ref.detach())[0]
    loss2, _t, _p = compute_training_loss(sr2, hr, modules, args)
    loss2.backward()
    opt, _s = build_optimizer(model, args)
    before_w = next(model.MainNet.parameters()).detach().clone()
    opt.step()
    after_w = next(model.MainNet.parameters()).detach()
    stepped = not torch.equal(before_w, after_w)
    after = sha256_file(source['path'])
    del model
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    if before != after:
        raise RuntimeError('smoke changed the source checkpoint bytes')
    return {
        'ran': True,
        'device': str(device),
        'gain_grad': gain_ok,
        'trunk_grad': trunk_ok,
        'refcorrection_grad': ref_ok,
        'lte_frozen': lte_frozen,
        'ref_input_grad': ref_flows,
        'state_dict_unchanged': True,
        'in_memory_step_changed_weight': stepped,
        'source_sha256_unchanged': True,
        'total_is_old_plus_0p1': True,
    }


def execute_pair(run_dir: str, source_path: str = REAL_SOURCE, split_dir: str = REAL_SPLIT,
                 *, num_workers: int = 4, cpu: bool = False,
                 order_profile: str = '', order_evidence: str = ''):
    """Derive both arms from the source, then train C0 and then C1.

    C1 is loaded from its own start after C0 finishes. There is no fallback
    onto the other arm if one of them fails.
    """
    prefer_local_torch_home()
    if gpu_memory_used_mib() not in (None, 0) and not cpu:
        used = gpu_memory_used_mib()
        if used is not None and used > 500:
            raise RuntimeError(
                'GPU is in use (%d MiB). Refusing to start the v3 pair.' % used)
    source = verify_source(source_path, split_dir)
    source['split_dir'] = split_dir
    os.makedirs(run_dir, exist_ok=True)
    train_items, val_items, identity = _load_locked_split(
        split_dir, SimpleNamespace(
            dataset_dir=source['config']['dataset_dir'],
            train_ref_subdir=source['config'].get('train_ref_subdir', 'nanobanana_ref_v2'),
            batch_size=int(source['config'].get('batch_size', 4)),
        ))
    assert_split_identity(identity, source['pack']['split_identity'], 'execute')
    ensure_protocol(run_dir, source, train_items, val_items)
    device = torch.device('cpu' if cpu or not torch.cuda.is_available() else 'cuda')
    starts = {}
    for arm in (ARM_C0, ARM_C1):
        arm_dir = os.path.join(run_dir, ARM_DIRNAME[arm])
        starts[arm] = derive_arm(
            source, arm, arm_dir, device, num_workers=num_workers,
            order_profile=order_profile, order_evidence=order_evidence)
    report = fairness_report(starts[ARM_C0], starts[ARM_C1])
    os.makedirs(os.path.join(run_dir, 'preflight'), exist_ok=True)
    with open(os.path.join(run_dir, 'preflight', 'fairness.json'), 'w') as handle:
        json.dump(report, handle, indent=2)
    print('fairness ok first_global_epoch=%s first_batch=%s' % (
        report['first_global_epoch'], report['first_batch_ids']), flush=True)
    # Shared adapt-0 reference, then each arm trains from its own start.
    source.pop('pack', None)
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    _shared_adapt0(
        run_dir, device, order_profile=order_profile, order_evidence=order_evidence)
    # Fixed order. An exception from C0 does not start C1 from C0's weights.
    train_pair_in_order(
        run_dir, device, order_profile=order_profile, order_evidence=order_evidence)
    return summarize(run_dir)


def train_pair_in_order(run_dir: str, device, *,
                        order_profile: str = '', order_evidence: str = ''):
    """C0 then C1. No score check and no cross-arm weight fallback."""
    print('order C0_control then C1_msgrad', flush=True)
    train_arm(os.path.join(run_dir, ARM_DIRNAME[ARM_C0]), device,
              order_profile=order_profile, order_evidence=order_evidence)
    train_arm(os.path.join(run_dir, ARM_DIRNAME[ARM_C1]), device,
              order_profile=order_profile, order_evidence=order_evidence)


def _shared_adapt0(run_dir: str, device, *,
                   order_profile: str = '', order_evidence: str = ''):
    """Evaluate the untouched start once and copy that score to both arms."""
    both = [os.path.join(run_dir, ARM_DIRNAME[arm]) for arm in (ARM_C0, ARM_C1)]
    existing = [
        os.path.isfile(os.path.join(arm_dir, 'val_metrics_adapt_00000.json'))
        for arm_dir in both]
    if all(existing):
        print('adapt 0 already recorded', flush=True)
        return
    if any(existing):
        raise RuntimeError(
            'adapt 0 metrics exist on only one arm; refusing to rebuild the shared reference')
    state = _open_for_train(
        both[0], ARM_C0, device, 'checkpoint_start.pt',
        order_profile=order_profile, order_evidence=order_evidence)
    roi_plan = json.load(open(os.path.join(run_dir, 'protocol', 'roi_manifest.json')))
    probe = json.load(open(os.path.join(run_dir, 'protocol', 'probe_manifest.json')))
    summary = evaluate_arm(
        state['model'], state['loaders'][1], state['args'], device, state['metric'],
        adapt_epoch=0, source_epoch=int(state['pack']['source_epoch']),
        roi_plan=roi_plan, out_dirs=both)
    run_probe_isolated(
        state['model'], probe, device, state['metric'],
        state['loaders'][3], state['loaders'][4], both, 0)
    for arm_dir in both:
        _stamp_start_score(
            arm_dir, summary['psnr_rgb_mean'], summary['ssim_rgb_mean'])
    print(
        'adapt 0 shared val psnr %.4f ssim %.4f msgrad %.6f n %d' % (
            summary['psnr_rgb_mean'], summary['ssim_rgb_mean'],
            summary['msgrad_combined_mean'], summary['n']),
        flush=True)
    del state
    if device.type == 'cuda':
        torch.cuda.empty_cache()


def continue_pair(run_dir: str, *, cpu: bool = False,
                  order_profile: str = '', order_evidence: str = ''):
    """Train from checkpoints already derived in this run directory.

    Does not derive again and does not read the other arm's weights.
    """
    prefer_local_torch_home()
    if gpu_memory_used_mib() not in (None, 0) and not cpu:
        used = gpu_memory_used_mib()
        if used is not None and used > 500:
            raise RuntimeError(
                'GPU is in use (%d MiB). Refusing to continue the v3 pair.' % used)
    for arm in (ARM_C0, ARM_C1):
        start = os.path.join(run_dir, ARM_DIRNAME[arm], 'checkpoint_start.pt')
        if not os.path.isfile(start):
            raise FileNotFoundError('missing %s' % start)
    device = torch.device('cpu' if cpu or not torch.cuda.is_available() else 'cuda')
    _shared_adapt0(
        run_dir, device, order_profile=order_profile, order_evidence=order_evidence)
    train_pair_in_order(
        run_dir, device, order_profile=order_profile, order_evidence=order_evidence)
    return summarize(run_dir)


def resume_arm(run_dir: str, arm: str, *, cpu: bool = False,
               order_profile: str = '', order_evidence: str = ''):
    prefer_local_torch_home()
    arm_dir = os.path.join(run_dir, ARM_DIRNAME[arm])
    if not os.path.isfile(os.path.join(arm_dir, 'checkpoint_last.pt')) and not os.path.isfile(
            os.path.join(arm_dir, 'checkpoint_start.pt')):
        raise FileNotFoundError('nothing to resume in %s' % arm_dir)
    device = torch.device('cpu' if cpu or not torch.cuda.is_available() else 'cuda')
    return train_arm(
        arm_dir, device, order_profile=order_profile, order_evidence=order_evidence)


def _load_json(path):
    if not os.path.isfile(path):
        return None
    with open(path) as handle:
        return json.load(handle)


def summarize(run_dir: str):
    """Write the adapt-20 comparison. Missing arms are reported, not invented."""
    out = {'run_dir': run_dir, 'arms': {}, 'primary': {}}
    for arm in (ARM_C0, ARM_C1):
        arm_dir = os.path.join(run_dir, ARM_DIRNAME[arm])
        rows = []
        log_path = os.path.join(arm_dir, 'epoch_log.jsonl')
        if os.path.isfile(log_path):
            with open(log_path) as handle:
                for line in handle:
                    line = line.strip()
                    if line:
                        rows.append(json.loads(line))
        start = _load_json(os.path.join(arm_dir, 'val_metrics_adapt_00000.json'))
        final = _load_json(os.path.join(arm_dir, 'val_metrics_adapt_00020.json'))
        best_pack = None
        best_path = os.path.join(arm_dir, 'checkpoint_best_val_psnr.pt')
        if os.path.isfile(best_path):
            pack = load_local_checkpoint(best_path)
            best_pack = {
                'best_val_psnr': pack.get('best_val_psnr'),
                'best_adapt_epoch': pack.get('best_adapt_epoch'),
                'best_is_start': pack.get('best_adapt_epoch') == 0,
            }
        last5 = rows[-5:] if len(rows) >= 5 else rows
        out['arms'][arm] = {
            'n_logged_epochs': len(rows),
            'adapt0_psnr': None if not start else start.get('psnr_rgb_mean'),
            'adapt0_ssim': None if not start else start.get('ssim_rgb_mean'),
            'adapt0_msgrad': None if not start else start.get('msgrad_combined_mean'),
            'adapt20_psnr': None if not final else final.get('psnr_rgb_mean'),
            'adapt20_ssim': None if not final else final.get('ssim_rgb_mean'),
            'adapt20_msgrad': None if not final else final.get('msgrad_combined_mean'),
            'last5_val_psnr_mean': (
                None if not last5 else float(np.mean([r['val_psnr'] for r in last5]))),
            'best': best_pack,
        }
    c0 = out['arms'][ARM_C0]
    c1 = out['arms'][ARM_C1]
    out['primary'] = {
        'comparison': 'C0 adapt epoch 20 vs C1 adapt epoch 20',
        'c0_psnr': c0.get('adapt20_psnr'),
        'c1_psnr': c1.get('adapt20_psnr'),
        'c0_ssim': c0.get('adapt20_ssim'),
        'c1_ssim': c1.get('adapt20_ssim'),
        'c0_msgrad': c0.get('adapt20_msgrad'),
        'c1_msgrad': c1.get('adapt20_msgrad'),
        'note': (
            'Internal val PSNR remains the selection metric. '
            'msgrad and ROI numbers do not replace it. '
            'total_loss is not compared across arms.'
        ),
    }
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, 'summary.json'), 'w') as handle:
        json.dump(out, handle, indent=2)
    return out
