"""Engineering regressions for the FGRG launch, Adam order, splits and loss recipe.

The LTE stand-in is a test double. It is not VGG19 and these runs are not a
data or quality acceptance.
"""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
import stat
import subprocess
import sys
import tempfile

import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.chdir(ROOT)

B122247 = 'b122247432f3a1c321c7e830e877f7e5a2af3a58'
REORDER = '774701e46a5d18e89bf90039bf639d4da8a8d52e'


def _load_historical(rev, label):
    source = subprocess.check_output(
        ['git', 'show', '%s:model/CSFIUNet.py' % rev], cwd=ROOT)
    path = os.path.join(tempfile.mkdtemp(), 'CSFIUNet_%s.py' % label)
    with open(path, 'wb') as handle:
        handle.write(source)
    spec = importlib.util.spec_from_file_location('csfi_' + label, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.CSFIUNet


class _Wrap(nn.Module):
    """MainNet plus an independent RefCorrection group. LTE is frozen."""

    def __init__(self, main):
        super().__init__()
        self.MainNet = main
        self.RefCorrection = nn.Conv2d(4, 4, 1)
        self.LTE = nn.Conv2d(3, 3, 1)
        for param in self.LTE.parameters():
            param.requires_grad = False


def _opt_args():
    from types import SimpleNamespace
    return SimpleNamespace(
        lr_rate=1e-3, lr_rate_lte=1e-6, decay=50, gamma=0.5,
        beta1=0.9, beta2=0.999, eps=1e-8,
        use_global_illum=False, use_ref_illum=False, num_gpu=1)


def _moments(model, opt):
    names = {}
    for name, param in model.named_parameters():
        names[id(param)] = name
    out = {}
    for group in opt.param_groups:
        for param in group['params']:
            slot = opt.state.get(param)
            if not slot:
                out[names[id(param)]] = None
                continue
            out[names[id(param)]] = (
                slot['exp_avg'].detach().cpu().clone(),
                slot['exp_avg_sq'].detach().cpu().clone(),
                int(slot['step']),
            )
    return out


def _refs(x):
    gen = torch.Generator().manual_seed(123 + int(x.shape[-1]))
    n = x.shape[-1]

    def draw(*shape):
        return torch.randn(*shape, generator=gen)

    return (draw(1, 1, n // 4, n // 4), draw(1, 256, n // 4, n // 4),
            draw(1, 128, n // 2, n // 2), draw(1, 64, n, n))


def _step(wrap, opt, x):
    opt.zero_grad(set_to_none=True)
    s, t3, t2, t1 = _refs(x)
    image = wrap.MainNet(
        x, S=s, T_lv3=t3, T_lv2=t2, T_lv1=t1,
        apply_illum=False, apply_ref_illum=False)
    extra = wrap.RefCorrection(torch.zeros(1, 4, 2, 2))
    loss = image.float().mean() + extra.float().mean()
    loss.backward()
    opt.step()


def _roundtrip(state):
    buf = io.BytesIO()
    torch.save(state, buf)
    buf.seek(0)
    return torch.load(buf)


def _run_restore(hist_cls, kwargs, variant, freeze='', profile='legacy_b122247'):
    from block_amend_main import build_optimizer
    from block_amend_optim import restore_optimizer_state
    from trainer import Trainer

    torch.manual_seed(0)
    old_main = hist_cls(**kwargs)
    old = _Wrap(old_main)
    if freeze:
        Trainer.freeze_mainnet_stages(old, freeze)
    old_opt, _old_sched = build_optimizer(old, _opt_args())
    x = torch.randn(1, 3, 32, 32)
    _step(old, old_opt, x)
    _step(old, old_opt, x)
    packed_opt = _roundtrip(old_opt.state_dict())
    # The serialized copy must not share storage with the live optimizer.
    next(iter(packed_opt['state'].values()))['exp_avg'].add_(1)
    assert not torch.equal(
        next(iter(old_opt.state.values()))['exp_avg'].cpu(),
        next(iter(packed_opt['state'].values()))['exp_avg'])
    packed_opt = _roundtrip(old_opt.state_dict())

    torch.manual_seed(1)
    cur_main = __import__('model.CSFIUNet', fromlist=['CSFIUNet']).CSFIUNet(**kwargs)
    cur_main.load_state_dict(old_main.state_dict())
    cur = _Wrap(cur_main)
    cur.RefCorrection.load_state_dict(old.RefCorrection.state_dict())
    if freeze:
        Trainer.freeze_mainnet_stages(cur, freeze)
    cur_opt, _sched = build_optimizer(cur, _opt_args())
    pack = {'model_variant': variant, 'config': {'model_variant': variant}}
    how = restore_optimizer_state(
        cur, cur_opt, packed_opt, pack,
        order_profile=profile,
        order_evidence='test fixture: constructor loaded from the frozen commit named by this profile')
    assert how['method'] == 'explicit_profile'
    assert how['profile'] == profile
    assert 'human declaration' in how['boundary']
    got = _moments(cur, cur_opt)
    ref = _moments(old, old_opt)
    assert set(got) == set(ref)
    for name, value in ref.items():
        assert value is not None, name
        assert torch.equal(got[name][0], value[0]), name
        assert torch.equal(got[name][1], value[1]), name
        assert got[name][2] == value[2], name
    _step(old, old_opt, x)
    _step(cur, cur_opt, x)
    old_sd = dict(old.named_parameters())
    for name, param in cur.named_parameters():
        if not param.requires_grad:
            continue
        assert torch.allclose(old_sd[name], param), name
    after_old = _moments(old, old_opt)
    after_new = _moments(cur, cur_opt)
    for name, value in after_old.items():
        assert torch.equal(after_new[name][0], value[0]), name
        assert torch.equal(after_new[name][1], value[1]), name
    ref_names = [n for n in got if n.startswith('RefCorrection.')]
    assert ref_names and all(got[n][2] == 2 for n in ref_names)
    return profile


def test_legacy_adam_cross_commit():
    from block_amend_main import build_optimizer
    from block_amend_optim import restore_optimizer_state

    old_cls = _load_historical(B122247, 'b122247')
    re_cls = _load_historical(REORDER, 'e774701')
    v1 = dict(num_res_blocks='1+1+1+1', n_feats=16, restoration_blocks=(1, 1))
    v2 = dict(v1)
    v2['gain_estimator'] = 'multiscale_spatial_v1'
    assert _run_restore(old_cls, v1, 'csfi_lfca_v1') == 'legacy_b122247'
    assert _run_restore(old_cls, v2, 'csfi_lfca_mgain_topk_v2') == 'legacy_b122247'
    assert _run_restore(
        old_cls, v1, 'csfi_lfca_v1', freeze='stage1') == 'legacy_b122247'
    print('b122247 v1/v2 restore and next step ok')

    torch.manual_seed(0)
    re_main = re_cls(**v2)
    old_main = old_cls(**v2)
    # Same weights, two registration orders.
    old_main.load_state_dict(re_main.state_dict())
    re_wrap, old_wrap = _Wrap(re_main), _Wrap(old_main)
    re_wrap.RefCorrection.load_state_dict(old_wrap.RefCorrection.state_dict())
    re_opt, _ = build_optimizer(re_wrap, _opt_args())
    x = torch.randn(1, 3, 32, 32)
    _step(re_wrap, re_opt, x)
    old_main.load_state_dict(re_main.state_dict())
    old_wrap.RefCorrection.load_state_dict(re_wrap.RefCorrection.state_dict())
    saved = _roundtrip(re_opt.state_dict())
    cur_opt, _ = build_optimizer(old_wrap, _opt_args())
    re_names = []
    cur_names = []
    for group in re_opt.param_groups[0:1]:
        by_id = {id(p): n for n, p in re_wrap.named_parameters()}
        re_names = [by_id[id(p)] for p in group['params']]
    by_id = {id(p): n for n, p in old_wrap.named_parameters()}
    cur_names = [by_id[id(p)] for p in cur_opt.param_groups[0]['params']]
    shape_mismatch = None
    same_shape_swap = None
    for index, (a, b) in enumerate(zip(re_names, cur_names)):
        if a == b:
            continue
        sa = re_wrap.state_dict()[a].shape
        sb = old_wrap.state_dict()[b].shape
        if sa != sb and shape_mismatch is None:
            shape_mismatch = (index, a, tuple(sa), b, tuple(sb))
        if sa == sb and same_shape_swap is None:
            same_shape_swap = (index, a, b, tuple(sa))
    assert shape_mismatch is not None
    assert shape_mismatch[2] != shape_mismatch[4]
    assert same_shape_swap is not None
    # A positional load would hand ``a``'s moment to ``b``.
    assert re_names[same_shape_swap[0]] != cur_names[same_shape_swap[0]]
    how = restore_optimizer_state(
        old_wrap, cur_opt, saved,
        {'model_variant': 'csfi_lfca_mgain_topk_v2'},
        order_profile='legacy_774701e_reordered',
        order_evidence='test fixture: constructor loaded from commit 774701e')
    assert how['method'] == 'explicit_profile'
    assert how['profile'] == 'legacy_774701e_reordered'
    assert how['reordered'] is True
    got = _moments(old_wrap, cur_opt)
    ref = _moments(re_wrap, re_opt)
    for name, value in ref.items():
        assert torch.equal(got[name][0], value[0]), name
    # Positional load succeeds and the next step is the failure. Restore
    # already refused that mapping, so this copy is only here to show it.
    thrown = _Wrap(old_cls(**v2))
    thrown.MainNet.load_state_dict(re_main.state_dict())
    thrown.RefCorrection.load_state_dict(re_wrap.RefCorrection.state_dict())
    bad_opt, _ = build_optimizer(thrown, _opt_args())
    bad_opt.load_state_dict(saved)
    try:
        _step(thrown, bad_opt, x)
    except RuntimeError:
        pass
    else:
        raise AssertionError('positional Adam load should fail on the next step')
    _step(re_wrap, re_opt, x)
    _step(old_wrap, cur_opt, x)
    re_sd = dict(re_wrap.named_parameters())
    for name, param in old_wrap.named_parameters():
        if param.requires_grad:
            assert torch.allclose(re_sd[name], param), name
    print('774701e legacy remap ok', shape_mismatch[1], '->', shape_mismatch[3])

    # A unique shape match is not a source. This pack is the 774701e order.
    held = _Wrap(old_cls(**v2))
    fresh, _sched = build_optimizer(held, _opt_args())
    try:
        restore_optimizer_state(
            held, fresh, saved,
            {'model_variant': 'csfi_lfca_mgain_topk_v2'})
    except RuntimeError as exc:
        assert 'Shape sequences are not used' in str(exc)
        assert 'legacy_774701e_reordered' in str(exc)
    else:
        raise AssertionError('unique shape match must not select a profile')
    assert fresh.state == {}
    try:
        restore_optimizer_state(
            held, fresh, saved,
            {'model_variant': 'csfi_lfca_mgain_topk_v2'},
            order_profile='legacy_774701e_reordered', order_evidence='')
    except RuntimeError as exc:
        assert 'evidence' in str(exc)
    else:
        raise AssertionError('profile without evidence must be refused')
    assert fresh.state == {}
    print('unknown optimizer packs refused without an explicit profile')


def test_fgrg_optimizer_roundtrip():
    """Tiny FGRG, labeled as such. Not the 4,327,576-parameter network."""
    from block_amend_ckpt import build_checkpoint_pack
    from block_amend_main import build_optimizer
    from block_amend_optim import restore_optimizer_state
    from model.CSFIUNet import CSFIUNet

    torch.manual_seed(2)
    main = CSFIUNet(
        num_res_blocks='2+2+2+2', n_feats=16,
        restoration_layout='fgrg_interleaved_v1', restoration_block='fgrg',
        gain_estimator='multiscale_spatial_v1')
    wrap = _Wrap(main)
    opt, sched = build_optimizer(wrap, _opt_args())
    x = torch.randn(1, 3, 32, 32)
    _step(wrap, opt, x)
    from types import SimpleNamespace
    args = _opt_args()
    args.model_variant = 'csfi_fgrg_mgain_topk_v3'
    args.restoration_layout = 'fgrg_interleaved_v1'
    args.restoration_block = 'fgrg'
    args.loss_recipe = 'l1_msssim_signed_grad2scale_v1'
    args.msgrad_w = 0.1
    args.num_res_blocks = '2+2+2+2'
    args.n_feats = 16
    args.res_scale = 1.0
    from loss.multiscale_gradient_loss import bind_msgrad_recipe
    bind_msgrad_recipe(args)
    pack = build_checkpoint_pack(
        model=wrap, opt=opt, sched=sched, epoch=1, global_step=1,
        best_val_psnr=-1, best_epoch=0, validation_completed=False,
        args=args, split_identity={'train_hash': 'a', 'val_hash': 'b'},
        init_scope='fresh', init_checkpoint='', run_id='tiny-fgrg',
        rng_state={'python_random': None}, metric_protocol='rgb_float_clipped_v1')
    assert pack['optimizer_param_manifest']['version'] == 1
    roles = [g['role'] for g in pack['optimizer_param_manifest']['groups']]
    assert roles == ['MainNet', 'RefCorrection']
    packed = _roundtrip(pack)
    torch.manual_seed(3)
    other = _Wrap(CSFIUNet(
        num_res_blocks='2+2+2+2', n_feats=16,
        restoration_layout='fgrg_interleaved_v1', restoration_block='fgrg',
        gain_estimator='multiscale_spatial_v1'))
    other.MainNet.load_state_dict(main.state_dict())
    other.RefCorrection.load_state_dict(wrap.RefCorrection.state_dict())
    opt2, _ = build_optimizer(other, _opt_args())
    how = restore_optimizer_state(
        other, opt2, packed['optimizer_state_dict'], packed)
    assert how['method'] == 'manifest'
    assert how['profile'] == ''
    _step(wrap, opt, x)
    _step(other, opt2, x)
    live = dict(wrap.named_parameters())
    for name, param in other.named_parameters():
        if param.requires_grad:
            assert torch.allclose(live[name], param), name
    print('tiny FGRG manifest restore ok')


def _argv_after_script(argv):
    if 'block_amend_main.py' not in argv:
        raise AssertionError(argv)
    return argv[argv.index('block_amend_main.py') + 1:]


def test_script_parser_contract():
    from block_amend_main import build_parser, make_args
    stub_dir = tempfile.mkdtemp()
    stub = os.path.join(stub_dir, 'capture_python.py')
    with open(stub, 'w') as handle:
        handle.write(
            '#!/usr/bin/env python3\n'
            'import json, os, sys\n'
            'open(os.environ["ARGV_OUT"], "w").write(json.dumps(sys.argv))\n')
    os.chmod(stub, 0o755)
    script = os.path.join(ROOT, 'train', 'train_block_amend_fgrg_v3.sh')
    text = open(script).read()
    assert '|| true' not in text
    assert '--num_res_blocks' not in text
    assert '--n_feats' not in text
    assert '--res_scale' not in text

    def run(cmd, env_extra, out_name):
        out = os.path.join(stub_dir, out_name)
        env = os.environ.copy()
        env['PYTHON'] = stub
        env['ARGV_OUT'] = out
        env.pop('DATA', None)
        env.pop('TRAIN_REF', None)
        env.pop('TEST_REF', None)
        env.pop('SPLIT_DIR', None)
        env.pop('ALLOW_PARTIAL_COVERAGE', None)
        env.pop('NUM_WORKERS', None)
        env.update(env_extra)
        proc = subprocess.run(
            ['bash', script, cmd] if cmd else ['bash', script],
            env=env, cwd=ROOT, capture_output=True, text=True)
        return proc, out

    space_split = os.path.join(stub_dir, 'split dir')
    os.makedirs(space_split)
    space_pre = os.path.join(stub_dir, 'pre flight')
    space_train = os.path.join(stub_dir, 'train dir')
    proc, out = run('preflight', {
        'SPLIT_DIR': space_split,
        'PREFLIGHT_DIR': space_pre,
        'SAVE_DIR': space_train,
        'ALLOW_PARTIAL_COVERAGE': '0',
    }, 'pre.json')
    assert proc.returncode == 0, proc.stderr
    pre = _argv_after_script(json.load(open(out)))
    proc, out = run('train', {
        'SPLIT_DIR': space_split,
        'PREFLIGHT_DIR': space_pre,
        'SAVE_DIR': space_train,
        'ALLOW_PARTIAL_COVERAGE': '1',
    }, 'train.json')
    assert proc.returncode == 0, proc.stderr
    train = _argv_after_script(json.load(open(out)))
    dummy = os.path.join(stub_dir, 'not a pack.pt')
    open(dummy, 'wb').write(b'not a checkpoint')
    proc, out = run('resume', {'RESUME_CHECKPOINT': dummy}, 'resume.json')
    assert proc.returncode == 0, proc.stderr
    resume = _argv_after_script(json.load(open(out)))
    proc, out = run('val', {
        'MODEL_PATH': dummy,
        'VAL_DIR': os.path.join(stub_dir, 'val out'),
    }, 'val.json')
    assert proc.returncode == 0, proc.stderr
    val = _argv_after_script(json.load(open(out)))

    parser = build_parser()
    for label, argv in (('preflight', pre), ('train', train),
                        ('resume', resume), ('val', val)):
        parser.parse_args(argv)
        try:
            parser.parse_args(argv + ['--num_res_blocks', '8+8+4+2'])
        except SystemExit:
            pass
        else:
            raise AssertionError('%s accepted an undefined option' % label)
    assert pre[pre.index('--split_dir') + 1] == space_split
    assert train[train.index('--split_dir') + 1] == space_split
    assert '--allow_partial_coverage' not in pre
    assert '--allow_partial_coverage' in train
    assert pre[pre.index('--save_dir') + 1] == space_pre
    assert train[train.index('--save_dir') + 1] == space_train
    assert pre[pre.index('--save_dir') + 1] != train[train.index('--save_dir') + 1]
    for forbidden in ('--msgrad_w', '--lr_rate', '--num_epochs', '--dataset_dir',
                      '--train_ref_subdir', '--match_topk', '--loss_recipe'):
        assert forbidden not in resume, forbidden
        assert forbidden not in val, forbidden
    assert '--optimizer_order_profile' not in resume
    assert '--optimizer_order_evidence' not in resume
    assert resume[resume.index('--require_model_variant') + 1] == 'csfi_fgrg_mgain_topk_v3'
    assert val[val.index('--eval_split') + 1] == 'val'
    from block_amend_ckpt import explicit_cli_dests
    from model.restoration_config import resolve_restoration_aliases
    cli = parser.parse_args(train)
    resolve_restoration_aliases(cli, explicit_cli_dests(train))
    fresh = make_args(cli)
    assert fresh.num_res_blocks == '8+8+4+2'
    assert fresh.n_feats == 64 and fresh.res_scale == 1.0
    assert fresh.model_variant == 'csfi_fgrg_mgain_topk_v3'
    assert fresh.restoration_block == 'fgrg'
    assert fresh.restoration_layout == 'fgrg_interleaved_v1'
    proc, out = run('', {}, 'none.json')
    assert proc.returncode == 0 and not os.path.exists(out)
    assert 'not started' in proc.stdout.lower() or 'FGRG' in proc.stdout
    proc, _out = run('nope', {}, 'bad.json')
    assert proc.returncode != 0
    proc, out = run('preflight', {'ALLOW_PARTIAL_COVERAGE': '2'}, 'badpartial.json')
    assert proc.returncode != 0 and not os.path.exists(out)
    print('script parser contract ok')


def _png_tree(root, ids, ref_subdir='nanobanana_ref_v2', h=48, w=48, with_test=False):
    import numpy as np
    from imageio import imsave
    splits = ['Train'] + (['Test'] if with_test else [])
    for split in splits:
        for sub in ('Low', 'Normal', ref_subdir if split == 'Train' else 'nanobanana_ref_v3'):
            os.makedirs(os.path.join(root, split, sub), exist_ok=True)
        for sid in ids:
            low = np.zeros((h, w, 3), np.uint8)
            low[..., 0] = int(sid) % 256
            imsave(os.path.join(root, split, 'Low', 'low%s.png' % sid), low)
            imsave(os.path.join(root, split, 'Normal', 'normal%s.png' % sid), low)
            rdir = ref_subdir if split == 'Train' else 'nanobanana_ref_v3'
            imsave(os.path.join(root, split, rdir, 'low%s.png' % sid), low)


def _sha(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        digest.update(handle.read())
    return digest.hexdigest()


def test_explicit_split_and_partial():
    from dataset.block_amend_lolv2 import (
        collect_triplets, save_split_manifests, split_train_val)
    import block_amend_main as bam

    root = tempfile.mkdtemp()
    ids = ['%05d' % i for i in range(1, 6)]
    _png_tree(root, ids)
    # A sample outside the locked split has no reference.
    _png_tree(root, ['00006'])
    os.remove(os.path.join(
        root, 'Train', 'nanobanana_ref_v2', 'low00006.png'))
    # A reference that is not a split member.
    import numpy as np
    from imageio import imsave
    imsave(os.path.join(
        root, 'Train', 'nanobanana_ref_v2', 'low00007.png'),
        np.zeros((48, 48, 3), np.uint8))
    items, _missing = collect_triplets(
        root, 'Train', subset='real', ref_subdir='nanobanana_ref_v2',
        require_all=False)
    by_id = {it['id']: it for it in items}
    assert '00006' not in by_id and '00007' not in by_id
    train_items = [by_id[i] for i in ids[:4]]
    val_items = [by_id[ids[4]]]
    source = os.path.join(root, 'source_splits')
    save_split_manifests(
        train_items, val_items, source, dataset_dir=root,
        ref_subdir='nanobanana_ref_v2', batch_size=2)
    train_hash = _sha(os.path.join(source, 'split_train.json'))
    val_hash = _sha(os.path.join(source, 'split_val.json'))
    for name in os.listdir(source):
        os.chmod(os.path.join(source, name), stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    os.chmod(source, stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP)

    pre_dir = os.path.join(root, 'preflight')
    train_dir = os.path.join(root, 'train')
    common = [
        '--cpu', '--num_workers', '0', '--dataset_dir', root,
        '--model_variant', 'csfi_fgrg_mgain_topk_v3',
        '--restoration_layout', 'fgrg_interleaved_v1',
        '--gain_estimator', 'multiscale_spatial_v1',
        '--split_dir', source, '--batch_size', '2',
        '--train_crop_size', '32', '--num_epochs', '1',
        '--print_every', '100', '--val_every', '1',
        '--allow_partial_coverage',
    ]
    # Building the real FGRG network is the smoke test. Here the data path
    # only needs the split loader, so the backbone stays the parser default
    # unless this process later patches LTE. Preflight builds a model, so
    # use the stub and a tiny backbone via BASELINE for this data check.
    from tests.test_block_amend_round2 import _patch_lte
    _patch_lte()
    saved = dict(bam.BASELINE_FIXED)
    bam.BASELINE_FIXED.update(
        num_res_blocks='2+2+2+2', n_feats=16, ref_correction_feats=4,
        tile_size=32, tile_overlap=8)
    try:
        bam.main(['--mode', 'preflight', '--save_dir', pre_dir] + common)
        with open(os.path.join(pre_dir, 'preflight_split.json')) as handle:
            report = json.load(handle)
        assert report['train_count'] == 4 and report['val_count'] == 1
        assert report['priority'] == 'explicit_split'
        log = open(os.path.join(pre_dir, 'block_amend.log')).read()
        assert 'partial coverage does not' in log
        assert 'skips Official Test' in log
        bam.main(['--mode', 'train', '--save_dir', train_dir,
                  '--init_scope', 'fresh'] + common)
        assert _sha(os.path.join(source, 'split_train.json')) == train_hash
        assert _sha(os.path.join(source, 'split_val.json')) == val_hash
        copied = json.load(open(os.path.join(train_dir, 'splits', 'split_train.json')))
        assert [it['id'] for it in copied['items']] == ids[:4]
        source_record = json.load(open(os.path.join(
            train_dir, 'splits', 'split_source.json')))
        assert source_record['split_train_sha256'] == train_hash
        assert os.path.realpath(source_record['source_split_dir']) == os.path.realpath(source)
        last = os.path.join(train_dir, 'checkpoint_last.pt')
        bam.main(['--mode', 'resume', '--resume_checkpoint', last,
                  '--save_dir', train_dir, '--num_epochs', '2',
                  '--cpu', '--num_workers', '0'])
        pack = torch.load(last)
        assert pack['epoch'] == 2
        assert _sha(os.path.join(source, 'split_train.json')) == train_hash
        val_dir = os.path.join(root, 'val')
        bam.main(['--mode', 'eval', '--eval_split', 'val', '--model_path', last,
                  '--save_dir', val_dir, '--cpu', '--num_workers', '0'])
        summary = json.load(open(os.path.join(val_dir, 'eval_val.json')))
        assert summary['n'] == 1
    finally:
        bam.BASELINE_FIXED.clear()
        bam.BASELINE_FIXED.update(saved)

    broken = os.path.join(root, 'broken_split')
    os.makedirs(broken)
    for name in ('split_train.json', 'split_val.json'):
        data = open(os.path.join(source, name), 'rb').read()
        open(os.path.join(broken, name), 'wb').write(data)
    other = os.path.join(root, 'other_split')
    save_split_manifests(
        [by_id[ids[1]], by_id[ids[2]]], [by_id[ids[3]]], other,
        dataset_dir=root, ref_subdir='nanobanana_ref_v2', batch_size=2)
    os.remove(os.path.join(root, 'Train', 'nanobanana_ref_v2', 'low00001.png'))
    try:
        bam.main(['--mode', 'preflight', '--save_dir', os.path.join(root, 'bad_pre'),
                  '--cpu', '--num_workers', '0', '--dataset_dir', root,
                  '--model_variant', 'csfi_fgrg_mgain_topk_v3',
                  '--split_dir', broken])
    except (FileNotFoundError, RuntimeError, SystemExit):
        pass
    else:
        raise AssertionError('a listed missing reference must be refused')

    try:
        bam.main(['--mode', 'resume', '--resume_checkpoint',
                  os.path.join(train_dir, 'checkpoint_last.pt'),
                  '--save_dir', train_dir, '--split_dir', other,
                  '--cpu', '--num_workers', '0', '--num_epochs', '3'])
    except (RuntimeError, SystemExit):
        pass
    else:
        raise AssertionError('split identity conflict must be refused')
    print('explicit split preflight/train/resume/val ok')

    partial_root = tempfile.mkdtemp()
    _png_tree(partial_root, ['00001', '00002', '00003', '00004'])
    os.remove(os.path.join(
        partial_root, 'Train', 'nanobanana_ref_v2', 'low00004.png'))
    part_dir = os.path.join(partial_root, 'pre')
    bam.BASELINE_FIXED.update(
        num_res_blocks='2+2+2+2', n_feats=16, ref_correction_feats=4,
        tile_size=32, tile_overlap=8)
    try:
        bam.main([
            '--mode', 'preflight', '--save_dir', part_dir, '--cpu',
            '--num_workers', '0', '--dataset_dir', partial_root,
            '--model_variant', 'csfi_fgrg_mgain_topk_v3',
            '--allow_partial_coverage'])
    finally:
        bam.BASELINE_FIXED.clear()
        bam.BASELINE_FIXED.update(saved)
    cov = json.load(open(os.path.join(part_dir, 'coverage', 'coverage_report.json')))
    assert cov['include_count'] == 3 and cov['exclude_missing_ref'] == 1
    gt_root = tempfile.mkdtemp()
    _png_tree(gt_root, ['00001', '00002'])
    os.remove(os.path.join(gt_root, 'Train', 'Normal', 'normal00002.png'))
    try:
        bam.main([
            '--mode', 'preflight', '--save_dir', os.path.join(gt_root, 'pre'),
            '--cpu', '--num_workers', '0', '--dataset_dir', gt_root,
            '--model_variant', 'csfi_fgrg_mgain_topk_v3',
            '--allow_partial_coverage'])
    except (RuntimeError, SystemExit, FileNotFoundError):
        pass
    else:
        raise AssertionError('partial coverage must not drop a missing GT')
    print('partial coverage ok')


def test_loss_recipe_and_terms():
    from types import SimpleNamespace
    from block_amend_ckpt import (
        build_checkpoint_pack, explicit_cli_dests, merge_resume_config)
    from model.restoration_config import resolve_restoration_aliases
    from block_amend_main import (
        BASELINE_FIXED, build_parser, make_args, term_means, update_term_sums,
        write_epoch_metrics)
    from loss.block_amend_objective import compute_training_loss
    from loss.loss_enhance import get_loss_dict_enhance
    from loss.multiscale_gradient_loss import MSGRAD_RECIPE, bind_msgrad_recipe

    parser = build_parser()
    cli = parser.parse_args([
        '--mode', 'train', '--save_dir', tempfile.mkdtemp(),
        '--model_variant', 'csfi_fgrg_mgain_topk_v3',
        '--restoration_layout', 'fgrg_interleaved_v1',
        '--msgrad_w', '0.1',
        '--loss_recipe', 'l1_msssim_signed_grad2scale_v1'])
    raw = [
        '--mode', 'train', '--save_dir', cli.save_dir,
        '--model_variant', 'csfi_fgrg_mgain_topk_v3',
        '--restoration_layout', 'fgrg_interleaved_v1',
        '--msgrad_w', '0.1',
        '--loss_recipe', 'l1_msssim_signed_grad2scale_v1']
    resolve_restoration_aliases(cli, explicit_cli_dests(raw))
    args = make_args(cli)
    assert args.msgrad_w == 0.1
    assert args.loss_recipe == 'l1_msssim_signed_grad2scale_v1'
    assert args.msgrad_recipe_source == 'fixed_recipe_v1'
    for key, expected in MSGRAD_RECIPE.items():
        got = getattr(args, key)
        if isinstance(expected, list):
            assert [float(v) for v in got] == [float(v) for v in expected]
        else:
            assert got == expected, (key, got, expected)
    assert args.num_res_blocks == '8+8+4+2'
    assert args.n_feats == 64 and args.res_scale == 1.0

    from tests.test_block_amend_round2 import _patch_lte
    _patch_lte()
    from model.TTSREnhance import TTSREnhance
    tiny = SimpleNamespace(**vars(args))
    tiny.n_feats = 16
    tiny.num_res_blocks = '2+2+2+2'
    tiny.ref_correction_feats = 4
    model = TTSREnhance(tiny)
    from block_amend_main import build_optimizer
    opt, sched = build_optimizer(model, tiny)
    pack = build_checkpoint_pack(
        model=model, opt=opt, sched=sched, epoch=0, global_step=0,
        best_val_psnr=-1, best_epoch=0, validation_completed=False,
        args=args, split_identity={'train_hash': 't', 'val_hash': 'v'},
        init_scope='fresh', init_checkpoint='', run_id='recipe',
        rng_state={}, metric_protocol='rgb_float_clipped_v1')
    # The pack records the parser recipe. n_feats in this pack is the real
    # default because ``args`` was not rewritten; the module above is only a
    # tiny parameter holder and is not the recorded architecture.
    cfg = pack['config']
    assert cfg['msgrad_w'] == 0.1
    assert cfg['msgrad_eps'] == 1e-3
    assert cfg['msgrad_scale_weights'] == [1.0, 0.5]
    assert cfg['msgrad_scale_normalize'] is True
    assert cfg['msgrad_border'] == 3
    assert cfg['msgrad_domain'] == 'raw_01'
    assert cfg['msgrad_channels'] == 'rgb'
    assert cfg['msgrad_downsample'] == 'binomial5_then_stride2'
    assert cfg['msgrad_version'] == 'signed_rgb_sobel_binomial2_v1'
    assert cfg['loss_recipe'] == 'l1_msssim_signed_grad2scale_v1'
    assert cfg['n_feats'] == 64
    restored, _applied = merge_resume_config(
        cfg, parser.parse_args([
            '--mode', 'resume', '--save_dir', tempfile.mkdtemp(),
            '--resume_checkpoint', 'x']), set(), BASELINE_FIXED)
    bind_msgrad_recipe(restored, cfg)
    for key in ('msgrad_w', 'loss_recipe', 'msgrad_eps', 'msgrad_scale_weights',
                'msgrad_border', 'msgrad_domain', 'msgrad_channels',
                'msgrad_downsample', 'msgrad_version', 'msgrad_scale_normalize'):
        assert getattr(restored, key) == cfg[key], key

    historical = {k: v for k, v in vars(args).items()
                  if k not in MSGRAD_RECIPE and k != 'msgrad_recipe_source'}
    historical['model_variant'] = 'csfi_lfca_v1'
    historical.pop('msgrad_w', None)
    historical.pop('loss_recipe', None)
    hist_args, _ = merge_resume_config(
        historical, parser.parse_args([
            '--mode', 'resume', '--save_dir', tempfile.mkdtemp(),
            '--resume_checkpoint', 'x']), set(), BASELINE_FIXED)
    bind_msgrad_recipe(hist_args, historical)
    assert float(hist_args.msgrad_w) == 0.0
    assert hist_args.loss_recipe == 'l1_msssim_v1'
    assert hist_args.msgrad_recipe_source == 'resolved_from_historical_fixed_recipe'
    conflict = dict(cfg)
    conflict['msgrad_eps'] = 0.5
    try:
        bind_msgrad_recipe(SimpleNamespace(**conflict), conflict)
    except RuntimeError as exc:
        assert 'does not match' in str(exc)
    else:
        raise AssertionError('conflicting recipe field must be refused')

    torch.manual_seed(4)
    sr = torch.rand(2, 3, 48, 48, requires_grad=True)
    hr = torch.rand(2, 3, 48, 48)
    modules = get_loss_dict_enhance(args, None)
    loss, terms, _probe = compute_training_loss(sr, hr, modules, args)
    loss.backward()
    grad = sr.grad.detach().clone()
    args0 = SimpleNamespace(**vars(args))
    args0.msgrad_w = 0.0
    modules0 = get_loss_dict_enhance(args0, None)
    sr0 = sr.detach().clone().requires_grad_()
    loss0, terms0, _ = compute_training_loss(sr0, hr, modules0, args0)
    loss0.backward()
    sr1 = sr.detach().clone().requires_grad_()
    combined = modules['msgrad_loss'].forward_parts(sr1, hr)['combined']
    g_combined = torch.autograd.grad(combined, sr1)[0]
    once = sr0.grad + 0.1 * g_combined
    twice = sr0.grad + 0.2 * g_combined
    assert torch.allclose(grad, once, atol=1e-6, rtol=1e-5)
    assert (grad - twice).abs().mean() > 10 * (grad - once).abs().mean()
    assert terms0['msgrad_raw_computed'] is False
    assert terms0['msgrad_s0_raw'] is None
    assert float(terms0['msgrad_weighted']) == 0.0
    assert abs(float(terms['msgrad_weighted']) - 0.1 * float(terms['msgrad_combined_raw'])) < 1e-6
    print('loss recipe and single weight ok')

    def batch(total, l1, ms, grad_w, n, raw=True):
        z = torch.tensor(float(total))
        return {
            'l1_raw': torch.tensor(float(l1)),
            'l1_weighted': torch.tensor(float(l1)),
            'ms_ssim_raw': torch.tensor(float(ms)),
            'ms_ssim_weighted': torch.tensor(float(ms)),
            'msgrad_s0_raw': torch.tensor(0.2) if raw else None,
            'msgrad_s1_raw': torch.tensor(0.3) if raw else None,
            'msgrad_combined_raw': torch.tensor(float(grad_w)) if raw else None,
            'msgrad_weighted': torch.tensor(float(grad_w)),
            'total_loss': z,
        }
    sums = None
    sums = update_term_sums(sums, batch(1.0, 0.4, 0.5, 0.1, 2), 2)
    sums = update_term_sums(sums, batch(4.0, 1.0, 2.0, 1.0, 4), 4)
    means = term_means(sums, 6)
    assert abs(means['total_loss'] - (1.0 * 2 + 4.0 * 4) / 6) < 1e-8
    weighted_sum = (means['l1_weighted'] + means['ms_ssim_weighted']
                    + means['msgrad_weighted'])
    assert abs(weighted_sum - means['total_loss']) < 1e-8
    sums0 = update_term_sums(None, batch(1.0, 1.0, 0.0, 0.0, 3, raw=False), 3)
    means0 = term_means(sums0, 3)
    assert means0['msgrad_s0_raw'] is None
    assert means0['msgrad_weighted'] == 0.0
    record = {
        'epoch': 1, 'global_step': 2, 'num_batches': 2, 'num_samples_used': 6,
        'lr_used_this_epoch': [1e-4], 'lr_next_epoch': [1e-4],
        'model_variant': args.model_variant,
        'restoration_layout': args.restoration_layout,
        'loss_recipe': args.loss_recipe, 'msgrad_w': 0.1,
        'msgrad_recipe_source': args.msgrad_recipe_source,
        'run_id': 'recipe', 'terms': means,
    }
    dest = tempfile.mkdtemp()
    path = write_epoch_metrics(dest, record)
    loaded = json.load(open(path))
    assert loaded['epoch'] == 1
    assert isinstance(loaded['terms']['total_loss'], float)
    again = write_epoch_metrics(dest, record)
    assert again == path
    conflict = dict(record)
    conflict['global_step'] = 99
    try:
        write_epoch_metrics(dest, conflict)
    except RuntimeError as exc:
        assert 'conflict' in str(exc)
    else:
        raise AssertionError('conflicting epoch record must be refused')
    print('sample-weighted epoch terms ok')


def test_main_path_smoke():
    """Real parser, merge and checkpoint path on a labeled tiny FGRG.

    n_feats=16 and blocks 2+2+2+2 exist only inside this test, via
    BASELINE_FIXED. The stub LTE is not VGG19. This is not the
    4,327,576-parameter network and not a data acceptance run.
    """
    import block_amend_main as bam
    from tests.test_block_amend_round2 import _patch_lte
    _patch_lte()
    root = tempfile.mkdtemp()
    ids = ['%05d' % i for i in range(1, 6)]
    _png_tree(root, ids, h=48, w=48)
    from dataset.block_amend_lolv2 import collect_triplets, save_split_manifests
    items, _ = collect_triplets(
        root, 'Train', subset='real', ref_subdir='nanobanana_ref_v2',
        require_all=True)
    by_id = {it['id']: it for it in items}
    source = os.path.join(root, 'splits')
    save_split_manifests(
        [by_id[i] for i in ids[:4]], [by_id[ids[4]]], source,
        dataset_dir=root, ref_subdir='nanobanana_ref_v2', batch_size=2)
    saved_baseline = dict(bam.BASELINE_FIXED)
    bam.BASELINE_FIXED.update(
        num_res_blocks='2+2+2+2', n_feats=16, ref_correction_feats=4,
        tile_size=32, tile_overlap=8)
    pre = os.path.join(root, 'preflight')
    train = os.path.join(root, 'train')
    argv = [
        '--cpu', '--num_workers', '0', '--dataset_dir', root,
        '--model_variant', 'csfi_fgrg_mgain_topk_v3',
        '--restoration_layout', 'fgrg_interleaved_v1',
        '--gain_estimator', 'multiscale_spatial_v1',
        '--msgrad_w', '0.1',
        '--loss_recipe', 'l1_msssim_signed_grad2scale_v1',
        '--split_dir', source, '--batch_size', '2',
        '--train_crop_size', '32', '--num_epochs', '1',
        '--print_every', '1', '--val_every', '1',
        '--require_model_variant', 'csfi_fgrg_mgain_topk_v3']
    try:
        bam.main(['--mode', 'preflight', '--save_dir', pre] + argv)
        assert not os.path.isdir(os.path.join(root, 'Test'))
        bam.main(['--mode', 'train', '--save_dir', train,
                  '--init_scope', 'fresh'] + argv)
        last = os.path.join(train, 'checkpoint_last.pt')
        pack = torch.load(last)
        assert pack['model_variant'] == 'csfi_fgrg_mgain_topk_v3'
        assert pack['config']['msgrad_w'] == 0.1
        assert pack['config']['msgrad_eps'] == 1e-3
        assert pack['config']['msgrad_scale_weights'] == [1.0, 0.5]
        assert pack['config']['msgrad_border'] == 3
        assert pack['config']['msgrad_domain'] == 'raw_01'
        assert pack['config']['msgrad_channels'] == 'rgb'
        assert pack['config']['msgrad_downsample'] == 'binomial5_then_stride2'
        assert pack['optimizer_param_manifest']['version'] == 1
        assert pack['epoch'] == 1
        # This smoke records the tiny width. The parser default, checked
        # above in the contract test, remains 8+8+4+2 and 64.
        assert pack['config']['n_feats'] == 16
        metrics = json.load(open(os.path.join(train, 'train_metrics_ep00001.json')))
        assert metrics['num_samples_used'] == 4
        assert metrics['epoch'] == 1
        assert metrics['lr_used_this_epoch'][0] == 1e-4
        assert metrics['terms']['msgrad_s0_raw'] is not None
        bam.main(['--mode', 'resume', '--resume_checkpoint', last,
                  '--save_dir', train, '--num_epochs', '2',
                  '--cpu', '--num_workers', '0'])
        pack2 = torch.load(last)
        assert pack2['epoch'] == 2
        assert pack2['config']['msgrad_eps'] == 1e-3
        second = json.load(open(os.path.join(train, 'train_metrics_ep00002.json')))
        assert second['epoch'] == 2
        val = os.path.join(root, 'val')
        bam.main(['--mode', 'eval', '--eval_split', 'val', '--model_path', last,
                  '--save_dir', val, '--cpu', '--num_workers', '0',
                  '--require_model_variant', 'csfi_fgrg_mgain_topk_v3'])
        summary = json.load(open(os.path.join(val, 'eval_val.json')))
        assert summary['n'] == 1
        recipe_keys = (
            'msgrad_w', 'loss_recipe', 'msgrad_version', 'msgrad_eps',
            'msgrad_scale_weights', 'msgrad_scale_normalize', 'msgrad_border',
            'msgrad_domain', 'msgrad_channels', 'msgrad_downsample',
            'msgrad_recipe_source')
        print('SMOKE_CONFIG', json.dumps(
            {k: pack['config'].get(k) for k in recipe_keys}, sort_keys=True))
        print('SMOKE_METRICS', json.dumps(metrics, sort_keys=True))
    finally:
        bam.BASELINE_FIXED.clear()
        bam.BASELINE_FIXED.update(saved_baseline)
    print('main path smoke ok', metrics['terms']['total_loss'])


if __name__ == '__main__':
    test_script_parser_contract()
    test_loss_recipe_and_terms()
    test_legacy_adam_cross_commit()
    test_fgrg_optimizer_roundtrip()
    test_explicit_split_and_partial()
    test_main_path_smoke()
    print('fgrg engineering tests passed')
