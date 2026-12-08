"""Recovery reliability: epoch commit, explicit Adam profiles, real state ids.

CPU and a labeled LTE stub. Not a quality run and not the 4,327,576-parameter
network. Historical profiles are passed only for fixtures built in this file.
"""
from __future__ import annotations

import copy
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.chdir(ROOT)

EVIDENCE = 'test fixture: frozen constructor checked in this file'


def _eng():
    path = os.path.join(ROOT, 'tests', 'test_fgrg_engineering.py')
    spec = importlib.util.spec_from_file_location('fgrg_eng_helpers', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sha(path):
    import hashlib
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        digest.update(handle.read())
    return digest.hexdigest()


def _roundtrip(obj):
    import io
    buf = io.BytesIO()
    torch.save(obj, buf)
    buf.seek(0)
    return torch.load(buf)


def _assert_unchanged(opt, before_lrs, before_moments):
    lrs = [float(group['lr']) for group in opt.param_groups]
    assert lrs == before_lrs, (lrs, before_lrs)
    for param, moment in before_moments.items():
        slot = opt.state.get(param)
        if moment is None:
            assert not slot
        else:
            assert torch.equal(slot['exp_avg'], moment)


def _snapshot_opt(opt):
    lrs = [float(group['lr']) for group in opt.param_groups]
    moments = {}
    for group in opt.param_groups:
        for param in group['params']:
            slot = opt.state.get(param)
            moments[param] = None if not slot else slot['exp_avg'].detach().clone()
    return lrs, moments


def _must_refuse(model, opt, saved, pack, text, **kwargs):
    from block_amend_optim import restore_optimizer_state
    before = _snapshot_opt(opt)
    try:
        restore_optimizer_state(model, opt, saved, pack, **kwargs)
    except RuntimeError as exc:
        assert text in str(exc), str(exc)
    else:
        raise AssertionError('expected refusal containing %r' % text)
    _assert_unchanged(opt, *before)


def _names_of(model, opt, group=0):
    by_id = {id(param): name for name, param in model.named_parameters()}
    return [by_id[id(param)] for param in opt.param_groups[group]['params']]


def test_commit_id_does_not_draw_training_rng():
    import random
    import numpy as np
    from block_amend_epoch import new_epoch_commit_id
    random.seed(123)
    np.random.seed(123)
    torch.manual_seed(123)
    py = random.getstate()
    np_state = np.random.get_state()
    cpu = torch.get_rng_state().clone()
    ident = new_epoch_commit_id()
    assert isinstance(ident, str) and len(ident) >= 16
    assert random.getstate() == py
    assert np.array_equal(np.random.get_state()[1], np_state[1])
    assert torch.equal(torch.get_rng_state(), cpu)
    print('commit id leaves training RNGs untouched')


def test_hidden_same_shape_swap_and_manifest():
    """Two same-shape moments exchanged. The shape sequence still matches one profile."""
    eng = _eng()
    from block_amend_optim import (
        LEGACY_B122247_CHILDREN, LEGACY_774701E_CHILDREN, _child_names,
        optimizer_param_manifest, restore_optimizer_state)
    from model.CSFIUNet import CSFIUNet

    torch.manual_seed(0)
    main = CSFIUNet(
        num_res_blocks='1+1+1+1', n_feats=16, restoration_blocks=(1, 1),
        gain_estimator='multiscale_spatial_v1')
    wrap = eng._Wrap(main)
    from block_amend_main import build_optimizer
    opt, _sched = build_optimizer(wrap, eng._opt_args())
    eng._step(wrap, opt, torch.randn(1, 3, 32, 32))
    saved = _roundtrip(opt.state_dict())
    names = _names_of(wrap, opt)
    ids = list(saved['param_groups'][0]['params'])
    assert ids == list(range(len(ids)))
    shapes = [tuple(saved['state'][pid]['exp_avg'].shape) for pid in ids]
    pair = None
    for left in range(len(shapes)):
        for right in range(left + 1, len(shapes)):
            if shapes[left] == shapes[right]:
                pair = (left, right)
                break
        if pair:
            break
    assert pair is not None
    left, right = pair
    for index, pid in enumerate(ids):
        saved['state'][pid]['exp_avg'].fill_(float(index + 1))
        saved['state'][pid]['exp_avg_sq'].fill_(float(index + 3))
    saved['state'][ids[left]], saved['state'][ids[right]] = (
        saved['state'][ids[right]], saved['state'][ids[left]])
    swapped_shapes = [tuple(saved['state'][pid]['exp_avg'].shape) for pid in ids]
    assert swapped_shapes == shapes
    bare, bare_shapes = _child_names(main, LEGACY_B122247_CHILDREN, True)
    other, other_shapes = _child_names(main, LEGACY_774701E_CHILDREN, True)
    assert list(bare_shapes) == shapes
    assert list(other_shapes) != shapes
    pack = {
        'model_variant': 'csfi_lfca_mgain_topk_v2',
        'config': {'model_variant': 'csfi_lfca_mgain_topk_v2'},
    }
    held = eng._Wrap(CSFIUNet(
        num_res_blocks='1+1+1+1', n_feats=16, restoration_blocks=(1, 1),
        gain_estimator='multiscale_spatial_v1'))
    held.MainNet.load_state_dict(main.state_dict())
    held.RefCorrection.load_state_dict(wrap.RefCorrection.state_dict())
    fresh, _sched = build_optimizer(held, eng._opt_args())
    _must_refuse(held, fresh, saved, pack, 'Shape sequences are not used')
    with torch.no_grad():
        image = held.MainNet(
            torch.zeros(1, 3, 32, 32),
            S=torch.zeros(1, 1, 8, 8),
            T_lv3=torch.zeros(1, 256, 8, 8),
            T_lv2=torch.zeros(1, 128, 16, 16),
            T_lv1=torch.zeros(1, 64, 32, 32),
            apply_illum=False, apply_ref_illum=False)
    assert image.shape[0] == 1
    manifest = optimizer_param_manifest(wrap, opt)
    manifest['groups'][0]['names'][left], manifest['groups'][0]['names'][right] = (
        manifest['groups'][0]['names'][right], manifest['groups'][0]['names'][left])
    manifest['groups'][0]['shapes'][left], manifest['groups'][0]['shapes'][right] = (
        manifest['groups'][0]['shapes'][right], manifest['groups'][0]['shapes'][left])
    pack = dict(pack)
    pack['optimizer_param_manifest'] = manifest
    other_opt, _sched = build_optimizer(held, eng._opt_args())
    how = restore_optimizer_state(held, other_opt, saved, pack)
    assert how['method'] == 'manifest' and how['reordered'] is True
    got = eng._moments(held, other_opt)
    # Names follow the moments: the value filled at index k still belongs to names[k].
    assert torch.equal(got[names[left]][0], torch.full(shapes[left], float(left + 1)))
    assert torch.equal(got[names[right]][0], torch.full(shapes[right], float(right + 1)))
    print('same-shape hidden swap refused; manifest restore ok', names[left], names[right])


def test_explicit_profiles_and_fgrg_cross_commit():
    eng = _eng()
    from block_amend_optim import restore_optimizer_state
    print('b122247 explicit', eng._run_restore(
        eng._load_historical(eng.B122247, 'b122247'),
        dict(num_res_blocks='1+1+1+1', n_feats=16, restoration_blocks=(1, 1)),
        'csfi_lfca_v1', profile='legacy_b122247'))
    v2 = dict(num_res_blocks='1+1+1+1', n_feats=16, restoration_blocks=(1, 1),
              gain_estimator='multiscale_spatial_v1')
    print('774701e explicit', eng._run_restore(
        eng._load_historical(eng.REORDER, 'e774701b'),
        v2, 'csfi_lfca_mgain_topk_v2', profile='legacy_774701e_reordered'))
    hist = eng._load_historical(eng.REORDER, 'e774701f')
    kwargs = dict(
        num_res_blocks='2+2+2+2', n_feats=16,
        restoration_layout='fgrg_interleaved_v1', restoration_block='fgrg',
        gain_estimator='multiscale_spatial_v1')
    print('fgrg explicit', eng._run_restore(
        hist, kwargs, 'csfi_fgrg_mgain_topk_v3', profile='fgrg_774701e'))
    from block_amend_main import build_optimizer
    from model.CSFIUNet import CSFIUNet
    torch.manual_seed(0)
    old = eng._Wrap(hist(**kwargs))
    opt, _sched = build_optimizer(old, eng._opt_args())
    eng._step(old, opt, torch.randn(1, 3, 32, 32))
    saved = _roundtrip(opt.state_dict())
    cur = eng._Wrap(CSFIUNet(**kwargs))
    cur.MainNet.load_state_dict(old.MainNet.state_dict())
    fresh, _sched = build_optimizer(cur, eng._opt_args())
    pack = {'model_variant': 'csfi_fgrg_mgain_topk_v3',
            'config': {'model_variant': 'csfi_fgrg_mgain_topk_v3'}}
    _must_refuse(cur, fresh, saved, pack, 'Shape sequences are not used')
    _must_refuse(
        cur, fresh, saved, pack, 'not a tested order',
        order_profile='legacy_b122247', order_evidence=EVIDENCE)
    _must_refuse(
        cur, fresh, saved, pack, 'evidence',
        order_profile='fgrg_774701e', order_evidence='   ')
    dirty = dict(pack)
    dirty['git'] = {'dirty': True, 'commit': '774701e'}
    _must_refuse(
        cur, fresh, saved, dirty, 'dirty',
        order_profile='fgrg_774701e', order_evidence='commit 774701e only')
    how = restore_optimizer_state(
        cur, fresh, saved, dirty, order_profile='fgrg_774701e',
        order_evidence='tree was dirty; fixture checked the frozen 774701e constructor')
    assert how['method'] == 'explicit_profile'
    assert how['profile'] == 'fgrg_774701e'
    got = eng._moments(cur, fresh)
    ref = eng._moments(old, opt)
    for name, value in ref.items():
        assert torch.equal(got[name][0], value[0]), name
        assert got[name][0].data_ptr() != value[0].data_ptr()
    print('explicit FGRG profile matches frozen 774701e; wrong profile refused')


def test_state_ids_and_manifest_integrity():
    eng = _eng()
    from block_amend_main import build_optimizer
    from block_amend_optim import optimizer_param_manifest, restore_optimizer_state
    from model.CSFIUNet import CSFIUNet

    torch.manual_seed(4)
    main = CSFIUNet(
        num_res_blocks='1+1+1+1', n_feats=16, restoration_blocks=(1, 1),
        gain_estimator='multiscale_spatial_v1')
    wrap = eng._Wrap(main)
    opt, _sched = build_optimizer(wrap, eng._opt_args())
    x = torch.randn(1, 3, 32, 32)
    eng._step(wrap, opt, x)
    opt.param_groups[0]['lr'] = 0.011
    opt.param_groups[1]['lr'] = 0.022
    saved = _roundtrip(opt.state_dict())
    manifest = optimizer_param_manifest(wrap, opt)
    names = []
    for group in manifest['groups']:
        names.extend(group['names'])
    pack = {
        'model_variant': 'csfi_lfca_mgain_topk_v2',
        'config': {'model_variant': 'csfi_lfca_mgain_topk_v2'},
        'optimizer_param_manifest': manifest,
    }

    def fresh():
        model = eng._Wrap(CSFIUNet(
            num_res_blocks='1+1+1+1', n_feats=16, restoration_blocks=(1, 1),
            gain_estimator='multiscale_spatial_v1'))
        model.MainNet.load_state_dict(main.state_dict())
        model.RefCorrection.load_state_dict(wrap.RefCorrection.state_dict())
        new_opt, _sched = build_optimizer(model, eng._opt_args())
        return model, new_opt

    def renumber(state, mapping):
        out = _roundtrip(state)
        out['state'] = {mapping[key]: value for key, value in out['state'].items()}
        for group in out['param_groups']:
            group['params'] = [mapping[pid] for pid in group['params']]
        return out

    flat = [pid for group in saved['param_groups'] for pid in group['params']]
    scrambled = []
    for index, _pid in enumerate(flat):
        scrambled.append(8000 - index * 5 if index % 2 == 0 else 30 + index * 4)
    assert len(set(scrambled)) == len(scrambled)
    mapping = {old: new for old, new in zip(flat, scrambled)}
    model, new_opt = fresh()
    how = restore_optimizer_state(model, new_opt, renumber(saved, mapping), pack)
    assert how['method'] == 'manifest'
    assert len(new_opt.state) == len(saved['state'])
    assert len(new_opt.state) > 0
    got = eng._moments(model, new_opt)
    ref = eng._moments(wrap, opt)
    for name, value in ref.items():
        assert torch.equal(got[name][0], value[0]), name
        assert got[name][2] == value[2], name
        assert got[name][0].data_ptr() != value[0].data_ptr()
    assert float(new_opt.param_groups[0]['lr']) == 0.011
    assert float(new_opt.param_groups[1]['lr']) == 0.022
    eng._step(wrap, opt, x)
    eng._step(model, new_opt, x)
    after = eng._moments(model, new_opt)
    src = eng._moments(wrap, opt)
    for name, value in src.items():
        assert torch.equal(after[name][0], value[0]), name
    print('state ids renumbered to non-contiguous values; next step matches')

    offset = {old: 1000 + index for index, old in enumerate(flat)}
    shifted = renumber(saved, offset)
    # saved was captured before the extra step above. Rebuild from the
    # pre-step roundtrip already stored in `saved`.
    model, new_opt = fresh()
    # Drop one real id after the shift. That parameter stays uninitialized.
    dropped_new = offset[flat[0]]
    dropped_name = names[0]
    del shifted['state'][dropped_new]
    restore_optimizer_state(model, new_opt, shifted, pack)
    assert dropped_name not in [
        name for name, value in eng._moments(model, new_opt).items() if value is not None]
    present = [name for name, value in eng._moments(model, new_opt).items() if value is not None]
    assert len(present) == len(saved['state']) - 1
    print('partial missing state kept uninitialized', dropped_name)

    model, new_opt = fresh()
    orphan = renumber(saved, offset)
    orphan['state'][424242] = _roundtrip(orphan['state'][offset[flat[1]]])
    _must_refuse(model, new_opt, orphan, pack, 'does not belong')
    conflict = renumber(saved, offset)
    conflict['state']['%d' % offset[flat[0]]] = conflict['state'][offset[flat[0]]]
    _must_refuse(model, new_opt, conflict, pack, 'one identity')
    strings = renumber(saved, offset)
    strings['state'] = {str(key): value for key, value in strings['state'].items()}
    for group in strings['param_groups']:
        group['params'] = [str(pid) for pid in group['params']]
    model, new_opt = fresh()
    how = restore_optimizer_state(model, new_opt, strings, pack)
    assert how['method'] == 'manifest'
    assert len(new_opt.state) == len(saved['state'])
    print('string state ids normalized without a second identity')

    empty = _roundtrip(saved)
    empty['state'] = {}
    model, new_opt = fresh()
    how = restore_optimizer_state(
        model, new_opt, empty, {'model_variant': pack['model_variant']})
    assert how['method'] == 'empty_state'
    assert new_opt.state == {}
    wrong = _roundtrip(saved)
    wrong['param_groups'] = copy.deepcopy(saved['param_groups'])
    for group in wrong['param_groups']:
        group['params'] = [pid + 5000 for pid in group['params']]
    model, new_opt = fresh()
    eng._step(model, new_opt, x)
    _must_refuse(model, new_opt, wrong, pack, 'does not belong')
    print('empty state and unmatched ids are different results')

    damaged = _roundtrip(saved)
    first = next(iter(damaged['state']))
    del damaged['state'][first]['exp_avg']
    model, new_opt = fresh()
    _must_refuse(model, new_opt, damaged, pack, 'missing exp_avg')
    extra = _roundtrip(saved)
    slot = next(iter(extra['state'].values()))
    slot['max_exp_avg_sq'] = torch.zeros_like(slot['exp_avg'])
    model, new_opt = fresh()
    restore_optimizer_state(model, new_opt, extra, pack)
    bad_max = _roundtrip(extra)
    bad_slot = next(iter(bad_max['state'].values()))
    bad_slot['max_exp_avg_sq'] = torch.zeros(1, 1)
    model, new_opt = fresh()
    _must_refuse(model, new_opt, bad_max, pack, 'max_exp_avg_sq')
    print('damaged Adam slots refused; matching max_exp_avg_sq accepted')

    step_saved = _roundtrip(saved)
    for slot in step_saved['state'].values():
        slot['step'] = torch.tensor(4)
    if torch.cuda.is_available():
        model, _cpu_opt = fresh()
        model.cuda()
        new_opt, _sched = build_optimizer(model, eng._opt_args())
        restore_optimizer_state(model, new_opt, step_saved, pack)
        checked = 0
        for group in new_opt.param_groups:
            for param in group['params']:
                slot = new_opt.state.get(param)
                if not slot:
                    continue
                assert slot['exp_avg'].device.type == 'cuda'
                assert slot['step'].device.type == 'cpu'
                assert int(slot['step']) == 4
                checked += 1
        assert checked > 0
        print('step scalar stayed on CPU while moments followed CUDA parameters')
    else:
        model, new_opt = fresh()
        restore_optimizer_state(model, new_opt, step_saved, pack)
        for group in new_opt.param_groups:
            for param in group['params']:
                slot = new_opt.state.get(param)
                if slot:
                    assert slot['step'].device.type == 'cpu'
        print('step device checked CPU-only; CUDA is not available')

    # Manifest tampering refuses before the live optimizer changes.
    model, new_opt = fresh()
    eng._step(model, new_opt, x)
    cases = []
    role = copy.deepcopy(manifest)
    role['groups'][0]['role'] = 'LTE'
    cases.append((role, 'role'))
    shapes = copy.deepcopy(manifest)
    shapes['groups'][0]['shapes'][0] = [1, 1, 1, 1]
    cases.append((shapes, 'shape'))
    short = copy.deepcopy(manifest)
    short['groups'][0]['names'] = short['groups'][0]['names'][:-1]
    cases.append((short, 'lengths'))
    dup = copy.deepcopy(manifest)
    dup['groups'][0]['names'][1] = dup['groups'][0]['names'][0]
    cases.append((dup, 'repeats'))
    unknown = copy.deepcopy(manifest)
    unknown['groups'][0]['names'][0] = 'MainNet.not_a_parameter'
    cases.append((unknown, 'members'))
    moved = copy.deepcopy(manifest)
    moved['groups'][0]['names'][0] = moved['groups'][1]['names'][0]
    cases.append((moved, 'members'))
    version = copy.deepcopy(manifest)
    version['version'] = 99
    cases.append((version, 'not supported'))
    swapped = copy.deepcopy(manifest)
    swapped['groups'][0], swapped['groups'][1] = swapped['groups'][1], swapped['groups'][0]
    cases.append((swapped, 'role'))
    dup_id = _roundtrip(saved)
    dup_id['param_groups'][0]['params'][1] = dup_id['param_groups'][0]['params'][0]
    for spec, text in cases:
        bad_pack = dict(pack)
        bad_pack['optimizer_param_manifest'] = spec
        _must_refuse(model, new_opt, saved, bad_pack, text)
    _must_refuse(model, new_opt, dup_id, pack, 'used by group')
    _must_refuse(
        model, new_opt, saved, pack, 'cannot override',
        order_profile='legacy_b122247', order_evidence=EVIDENCE)
    broken = {'version': 2, 'groups': 'nope'}
    _must_refuse(
        model, new_opt, saved,
        {'model_variant': pack['model_variant'], 'optimizer_param_manifest': broken,
         'config': pack['config']},
        'guess')
    # Legal intra-group reorder of the live parameter list.
    model, new_opt = fresh()
    group = new_opt.param_groups[0]
    group['params'][0], group['params'][1] = group['params'][1], group['params'][0]
    how = restore_optimizer_state(model, new_opt, saved, pack)
    assert how['reordered'] is True
    got = eng._moments(model, new_opt)
    for name, value in eng._moments(wrap, opt).items():
        if name == names[0]:
            continue
        # `opt` was stepped again above; compare against the saved values.
    saved_moments = {}
    # Re-read the original saved slots by the original manifest order.
    from block_amend_optim import _index_saved_state
    state, ordered = _index_saved_state(saved)
    for name, cid in zip(names, ordered):
        saved_moments[name] = state[cid]['exp_avg'].clone()
    got = eng._moments(model, new_opt)
    for name, moment in saved_moments.items():
        assert torch.equal(got[name][0], moment), name
    assert float(new_opt.param_groups[0]['lr']) == 0.011
    assert float(new_opt.param_groups[1]['lr']) == 0.022
    print('manifest tamper refused before load; intra-group reorder ok')


def test_protocol_conflicts():
    from block_amend_ckpt import atomic_torch_save
    from block_amend_epoch import reconcile_committed_epoch

    def pack(epoch, best_epoch=0, psnr=-1.0, run='run-a', metrics=True):
        body = {
            'epoch': epoch,
            'best_epoch': best_epoch,
            'best_val_psnr': psnr,
            'run_id': run,
            'global_step': epoch * 2,
            'model_state_dict': {'weight': torch.tensor([float(epoch)])},
        }
        if metrics:
            body['epoch_commit_protocol'] = 'last_authoritative_v1'
            body['epoch_commit_id'] = 'commit-%d' % epoch
            body['epoch_metrics'] = {
                'run_id': run, 'epoch': epoch, 'global_step': epoch * 2,
                'num_batches': 1, 'num_samples_used': 2,
                'lr_used_this_epoch': [0.0001], 'lr_next_epoch': [0.0001],
                'model_variant': 'csfi_fgrg_mgain_topk_v3',
                'restoration_layout': 'fgrg_interleaved_v1',
                'loss_recipe': 'l1_msssim_signed_grad2scale_v1',
                'msgrad_w': 0.1,
                'terms': {'total_loss': 0.25, 'l1_raw': 0.25},
                'epoch_commit_id': 'commit-%d' % epoch,
                'epoch_commit_protocol': 'last_authoritative_v1',
            }
            body['validation_summary'] = None
        return body

    root = tempfile.mkdtemp()
    last = os.path.join(root, 'checkpoint_last.pt')
    atomic_torch_save(pack(1, best_epoch=1, psnr=10.0), last)
    orphan_path = os.path.join(root, 'train_metrics_ep00002.json')
    original = json.dumps({
        'epoch': 2, 'run_id': 'run-a', 'global_step': 9, 'terms': {'total_loss': 1}
    }).encode()
    open(orphan_path, 'wb').write(original)
    reconcile_committed_epoch(root, pack(1, best_epoch=1, psnr=10.0), last)
    orphans = os.path.join(root, 'recovery_orphans')
    archived = []
    for dirpath, _dirs, files in os.walk(orphans):
        if 'train_metrics_ep00002.json' in files:
            archived.append(os.path.join(dirpath, 'train_metrics_ep00002.json'))
    assert len(archived) == 1
    assert open(archived[0], 'rb').read() == original
    reconcile_committed_epoch(root, pack(1, best_epoch=1, psnr=10.0), last)
    archived2 = []
    for dirpath, _dirs, files in os.walk(orphans):
        if 'train_metrics_ep00002.json' in files:
            archived2.append(dirpath)
    assert len(archived2) == 1
    train = os.path.join(root, 'train_metrics_ep00001.json')
    first = _sha(train)
    reconcile_committed_epoch(root, pack(1, best_epoch=1, psnr=10.0), last)
    assert _sha(train) == first
    print('orphan archived once; identical commit republish is stable')

    clash = tempfile.mkdtemp()
    last = os.path.join(clash, 'checkpoint_last.pt')
    atomic_torch_save(pack(1, best_epoch=0, psnr=-1.0), last)
    foreign = os.path.join(clash, 'train_metrics_ep00001.json')
    open(foreign, 'w').write(json.dumps({
        'epoch': 1, 'run_id': 'other', 'global_step': 2, 'terms': {'total_loss': 0.25}
    }))
    foreign_hash = _sha(foreign)
    try:
        reconcile_committed_epoch(clash, pack(1, best_epoch=0, psnr=-1.0), last)
    except RuntimeError as exc:
        assert 'run_id' in str(exc)
    else:
        raise AssertionError('different run_id must be refused')
    assert _sha(foreign) == foreign_hash
    os.remove(foreign)
    open(foreign, 'w').write(json.dumps({
        'epoch': 1, 'run_id': 'run-a', 'global_step': 2,
        'terms': {'total_loss': 9.0},
        'epoch_commit_id': 'commit-1',
        'epoch_commit_protocol': 'last_authoritative_v1',
    }))
    bad_hash = _sha(foreign)
    try:
        reconcile_committed_epoch(clash, pack(1, best_epoch=0, psnr=-1.0), last)
    except RuntimeError as exc:
        assert 'conflict' in str(exc)
    else:
        raise AssertionError('conflicting metrics must be refused')
    assert _sha(foreign) == bad_hash
    print('run_id and metric conflicts refused without overwrite')

    ahead = tempfile.mkdtemp()
    last = os.path.join(ahead, 'checkpoint_last.pt')
    snap = os.path.join(ahead, 'checkpoint_epoch_0001.pt')
    atomic_torch_save(pack(2, best_epoch=2, psnr=12.0), last)
    atomic_torch_save(pack(1, best_epoch=1, psnr=10.0), snap)
    later = os.path.join(ahead, 'train_metrics_ep00002.json')
    open(later, 'w').write(json.dumps({
        'epoch': 2, 'run_id': 'run-a', 'global_step': 4}))
    try:
        reconcile_committed_epoch(ahead, pack(1, best_epoch=1, psnr=10.0), snap)
    except RuntimeError as exc:
        assert 'not archived' in str(exc) or 'roll' in str(exc)
    else:
        raise AssertionError('in-place rollback must be refused')
    assert os.path.isfile(later)
    assert not os.path.isdir(os.path.join(ahead, 'recovery_orphans'))
    print('older snapshot does not archive later records')

    missing_best = tempfile.mkdtemp()
    last = os.path.join(missing_best, 'checkpoint_last.pt')
    atomic_torch_save(pack(2, best_epoch=1, psnr=10.0), last)
    try:
        reconcile_committed_epoch(
            missing_best, pack(2, best_epoch=1, psnr=10.0), last)
    except RuntimeError as exc:
        assert 'best_epoch' in str(exc)
    else:
        raise AssertionError('missing earlier best must be refused')
    print('missing earlier best refused')

    better = tempfile.mkdtemp()
    last = os.path.join(better, 'checkpoint_last.pt')
    best = os.path.join(better, 'checkpoint_best_val_psnr.pt')
    atomic_torch_save(pack(1, best_epoch=1, psnr=10.0), last)
    atomic_torch_save(pack(2, best_epoch=2, psnr=18.0), best)
    best_hash = _sha(best)
    try:
        reconcile_committed_epoch(better, pack(1, best_epoch=1, psnr=10.0), last)
    except RuntimeError as exc:
        assert 'ahead' in str(exc)
    else:
        raise AssertionError('better best must be protected')
    assert _sha(best) == best_hash
    print('best ahead of last protected')

    old = tempfile.mkdtemp()
    last = os.path.join(old, 'checkpoint_last.pt')
    body = pack(1, best_epoch=0, psnr=-1.0, metrics=False)
    atomic_torch_save(body, last)
    reconcile_committed_epoch(old, body, last)
    marker = json.load(open(os.path.join(old, 'train_metrics_ep00001.json')))
    assert marker['historical_metrics'] == 'not_recorded'
    assert 'terms' not in marker
    kept = tempfile.mkdtemp()
    last = os.path.join(kept, 'checkpoint_last.pt')
    atomic_torch_save(body, last)
    existing = os.path.join(kept, 'train_metrics_ep00001.json')
    payload = {'epoch': 1, 'run_id': 'run-a', 'global_step': 2, 'terms': {'total_loss': 0.5}}
    open(existing, 'w').write(json.dumps(payload))
    before = open(existing, 'rb').read()
    reconcile_committed_epoch(kept, body, last)
    assert open(existing, 'rb').read() == before
    print('historical metrics are not invented')

    none = tempfile.mkdtemp()
    last = os.path.join(none, 'checkpoint_last.pt')
    atomic_torch_save(pack(1, best_epoch=0, psnr=-1.0), last)
    reconcile_committed_epoch(none, pack(1, best_epoch=0, psnr=-1.0), last)
    assert not os.path.isfile(os.path.join(none, 'checkpoint_best_val_psnr.pt'))
    print('no best yet is left absent')


def test_shell_profile_flags():
    stub_dir = tempfile.mkdtemp()
    stub = os.path.join(stub_dir, 'capture_python.py')
    with open(stub, 'w') as handle:
        handle.write(
            '#!/usr/bin/env python3\n'
            'import json, os, sys\n'
            'open(os.environ["ARGV_OUT"], "w").write(json.dumps(sys.argv))\n')
    os.chmod(stub, 0o755)
    dummy = os.path.join(stub_dir, 'checkpoint_last.pt')
    open(dummy, 'wb').write(b'not a checkpoint')
    script = os.path.join(ROOT, 'train', 'train_block_amend_fgrg_v3.sh')
    out = os.path.join(stub_dir, 'resume.json')
    env = os.environ.copy()
    env['PYTHON'] = stub
    env['ARGV_OUT'] = out
    env['RESUME_CHECKPOINT'] = dummy
    env['OPTIMIZER_ORDER_PROFILE'] = 'legacy_b122247'
    env['OPTIMIZER_ORDER_EVIDENCE'] = 'placeholder evidence, not a real source'
    proc = subprocess.run(['bash', script, 'resume'], env=env, cwd=ROOT,
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    argv = json.load(open(out))
    argv = argv[argv.index('block_amend_main.py') + 1:]
    from block_amend_main import build_parser
    build_parser().parse_args(argv)
    assert argv[argv.index('--optimizer_order_profile') + 1] == 'legacy_b122247'
    assert 'placeholder evidence' in argv[argv.index('--optimizer_order_evidence') + 1]
    env.pop('OPTIMIZER_ORDER_EVIDENCE')
    proc = subprocess.run(['bash', script, 'resume'], env=env, cwd=ROOT,
                          capture_output=True, text=True)
    assert proc.returncode != 0
    env['OPTIMIZER_ORDER_EVIDENCE'] = 'placeholder evidence, not a real source'
    out_train = os.path.join(stub_dir, 'train.json')
    env['ARGV_OUT'] = out_train
    proc = subprocess.run(['bash', script, 'train'], env=env, cwd=ROOT,
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    train_argv = json.load(open(out_train))
    assert '--optimizer_order_profile' not in train_argv
    from train.run_v3_msgrad_pair import main as v3_main
    try:
        v3_main(['resume-c0', '--run-dir', stub_dir,
                 '--optimizer-order-profile', 'not_a_profile',
                 '--optimizer-order-evidence', 'x'])
    except SystemExit as exc:
        assert 'unknown' in str(exc)
    else:
        raise AssertionError('v3 parser accepted an unknown profile')
    print('shell and v3 parser forward an explicit profile only')


def _data_root():
    eng = _eng()
    root = tempfile.mkdtemp()
    ids = ['%05d' % i for i in range(1, 6)]
    eng._png_tree(root, ids, h=48, w=48)
    from dataset.block_amend_lolv2 import collect_triplets, save_split_manifests
    items, _missing = collect_triplets(
        root, 'Train', subset='real', ref_subdir='nanobanana_ref_v2',
        require_all=True)
    by_id = {item['id']: item for item in items}
    source = os.path.join(root, 'splits')
    save_split_manifests(
        [by_id[i] for i in ids[:4]], [by_id[ids[4]]], source,
        dataset_dir=root, ref_subdir='nanobanana_ref_v2', batch_size=2)
    return root, source


def _argv(root, source, epochs):
    return [
        '--cpu', '--num_workers', '0', '--dataset_dir', root,
        '--model_variant', 'csfi_fgrg_mgain_topk_v3',
        '--restoration_layout', 'fgrg_interleaved_v1',
        '--gain_estimator', 'multiscale_spatial_v1',
        '--msgrad_w', '0.1',
        '--loss_recipe', 'l1_msssim_signed_grad2scale_v1',
        '--split_dir', source, '--batch_size', '2',
        '--train_crop_size', '32', '--num_epochs', str(epochs),
        '--print_every', '1', '--val_every', '1', '--seed', '42',
        '--require_model_variant', 'csfi_fgrg_mgain_topk_v3']


def _moments_by_name(pack):
    from block_amend_optim import _index_saved_state
    names = []
    for group in pack['optimizer_param_manifest']['groups']:
        names.extend(group['names'])
    state, ordered = _index_saved_state(pack['optimizer_state_dict'])
    out = {}
    for name, cid in zip(names, ordered):
        if cid not in state:
            out[name] = None
            continue
        slot = state[cid]
        step = slot['step']
        out[name] = (
            slot['exp_avg'].detach().cpu().clone(),
            slot['exp_avg_sq'].detach().cpu().clone(),
            int(step),
        )
    return out


def _rng_equal(left, right):
    for key in ('python_random', 'numpy', 'torch_cpu', 'train_generator', 'val_generator'):
        a, b = left[key], right[key]
        if torch.is_tensor(a):
            assert torch.equal(a.cpu(), b.cpu()), key
        else:
            assert a == b, key


def _assert_same_run_result(reference, candidate):
    for key, value in reference['model_state_dict'].items():
        other = candidate['model_state_dict'][key]
        assert torch.equal(value.cpu(), other.cpu()), key
    left = _moments_by_name(reference)
    right = _moments_by_name(candidate)
    assert set(left) == set(right)
    nonempty = 0
    for name, value in left.items():
        assert (value is None) == (right[name] is None), name
        if value is None:
            continue
        nonempty += 1
        assert torch.equal(value[0], right[name][0]), name
        assert torch.equal(value[1], right[name][1]), name
        assert value[2] == right[name][2], name
        assert value[0].data_ptr() != right[name][0].data_ptr()
    assert nonempty > 0
    assert reference['scheduler_state_dict']['last_epoch'] == candidate['scheduler_state_dict']['last_epoch']
    assert reference['best_epoch'] == candidate['best_epoch']
    assert float(reference['best_val_psnr']) == float(candidate['best_val_psnr'])
    assert reference['global_step'] == candidate['global_step']
    _rng_equal(reference['rng'], candidate['rng'])
    ref_terms = reference['epoch_metrics']['terms']
    got_terms = candidate['epoch_metrics']['terms']
    assert ref_terms.keys() == got_terms.keys()
    for key, value in ref_terms.items():
        assert value == got_terms[key], key


def test_main_faults_and_determinism():
    """Real main path. LTE is the test stub, n_feats=16, not VGG and not 4,327,576."""
    import block_amend_main as bam
    from tests.test_block_amend_round2 import _patch_lte
    _patch_lte()
    root, source = _data_root()
    saved = dict(bam.BASELINE_FIXED)
    bam.BASELINE_FIXED.update(
        num_res_blocks='2+2+2+2', n_feats=16, ref_correction_feats=4,
        tile_size=32, tile_overlap=8)
    base = _argv(root, source, 1)
    pre = os.path.join(root, 'preflight')
    try:
        bam.main(['--mode', 'preflight', '--save_dir', pre] + base)
        assert not os.path.isdir(os.path.join(root, 'Test'))
        blocked = os.path.join(root, 'blocked')
        os.environ['BLOCK_AMEND_COMMIT_FAULT'] = 'before_last'
        try:
            bam.main(['--mode', 'train', '--save_dir', blocked,
                      '--init_scope', 'fresh'] + base)
        except RuntimeError as exc:
            assert 'before_last' in str(exc)
        else:
            raise AssertionError('before_last fault did not fire')
        finally:
            os.environ.pop('BLOCK_AMEND_COMMIT_FAULT', None)
        assert not os.path.isfile(os.path.join(blocked, 'checkpoint_last.pt'))
        assert not os.path.isfile(os.path.join(blocked, 'train_metrics_ep00001.json'))
        print('main does not publish epoch JSON before last')

        train = os.path.join(root, 'train')
        os.environ['BLOCK_AMEND_SAVE_EVERY_EPOCH'] = '1'
        bam.main(['--mode', 'train', '--save_dir', train, '--init_scope', 'fresh'] + base)
        last = os.path.join(train, 'checkpoint_last.pt')
        pack = torch.load(last)
        metrics_path = os.path.join(train, 'train_metrics_ep00001.json')
        metrics = json.load(open(metrics_path))
        assert pack['epoch_commit_protocol'] == 'last_authoritative_v1'
        assert metrics['epoch_commit_id'] == pack['epoch_commit_id']
        assert os.path.getmtime(metrics_path) >= os.path.getmtime(last)
        run_id = pack['run_id']

        planted = os.path.join(train, 'train_metrics_ep00002.json')
        planted_bytes = json.dumps({
            'epoch': 2, 'run_id': run_id, 'global_step': 99,
            'terms': {'total_loss': 5.0},
        }).encode()
        open(planted, 'wb').write(planted_bytes)
        os.environ['BLOCK_AMEND_COMMIT_FAULT'] = 'during_val'
        try:
            bam.main(['--mode', 'resume', '--resume_checkpoint', last,
                      '--save_dir', train, '--num_epochs', '2',
                      '--cpu', '--num_workers', '0'])
        except RuntimeError as exc:
            assert 'during_val' in str(exc)
        else:
            raise AssertionError('during_val fault did not fire')
        finally:
            os.environ.pop('BLOCK_AMEND_COMMIT_FAULT', None)
        assert torch.load(last)['epoch'] == 1
        archived = []
        for dirpath, _dirs, files in os.walk(os.path.join(train, 'recovery_orphans')):
            if 'train_metrics_ep00002.json' in files:
                archived.append(os.path.join(dirpath, 'train_metrics_ep00002.json'))
        assert len(archived) == 1
        assert open(archived[0], 'rb').read() == planted_bytes
        bam.main(['--mode', 'resume', '--resume_checkpoint', last,
                  '--save_dir', train, '--num_epochs', '2',
                  '--cpu', '--num_workers', '0'])
        assert torch.load(last)['epoch'] == 2
        assert os.path.isfile(os.path.join(train, 'train_metrics_ep00002.json'))
        again = []
        for dirpath, _dirs, files in os.walk(os.path.join(train, 'recovery_orphans')):
            if 'train_metrics_ep00002.json' in files:
                again.append(dirpath)
        assert len(again) == 1
        val = os.path.join(root, 'val')
        bam.main(['--mode', 'eval', '--eval_split', 'val', '--model_path', last,
                  '--save_dir', val, '--cpu', '--num_workers', '0',
                  '--require_model_variant', 'csfi_fgrg_mgain_topk_v3'])
        summary = json.load(open(os.path.join(val, 'eval_val.json')))
        assert summary['n'] == 1
        print('P1 orphan archived and epoch 2 committed through main; internal val n=1')

        continuous = os.path.join(root, 'continuous')
        bam.main(['--mode', 'train', '--save_dir', continuous,
                  '--init_scope', 'fresh'] + _argv(root, source, 2))
        reference = torch.load(os.path.join(continuous, 'checkpoint_last.pt'))
        template = os.path.join(root, 'epoch1')
        bam.main(['--mode', 'train', '--save_dir', template,
                  '--init_scope', 'fresh'] + base)
        epoch1 = torch.load(os.path.join(template, 'checkpoint_epoch_0001.pt'))
        assert torch.equal(
            epoch1['model_state_dict'][next(iter(epoch1['model_state_dict']))],
            torch.load(os.path.join(continuous, 'checkpoint_epoch_0001.pt'))[
                'model_state_dict'][next(iter(epoch1['model_state_dict']))])

        faults = (
            'before_val', 'during_val', 'before_last', 'before_best',
            'during_snapshot', 'before_json', 'after_train_json')
        rows = []
        for fault in faults:
            work = os.path.join(root, 'fault_' + fault)
            shutil.copytree(template, work)
            last_path = os.path.join(work, 'checkpoint_last.pt')
            os.environ['BLOCK_AMEND_COMMIT_FAULT'] = fault
            try:
                bam.main(['--mode', 'resume', '--resume_checkpoint', last_path,
                          '--save_dir', work, '--num_epochs', '2',
                          '--cpu', '--num_workers', '0'])
            except RuntimeError as exc:
                assert fault in str(exc), exc
            else:
                raise AssertionError('%s did not fire' % fault)
            finally:
                os.environ.pop('BLOCK_AMEND_COMMIT_FAULT', None)
            midway = torch.load(last_path)
            os.environ.pop('BLOCK_AMEND_COMMIT_FAULT', None)
            bam.main(['--mode', 'resume', '--resume_checkpoint', last_path,
                      '--save_dir', work, '--num_epochs', '2',
                      '--cpu', '--num_workers', '0'])
            done = torch.load(last_path)
            _assert_same_run_result(reference, done)
            best = torch.load(os.path.join(work, 'checkpoint_best_val_psnr.pt'))
            ref_best = torch.load(os.path.join(continuous, 'checkpoint_best_val_psnr.pt'))
            for key, value in ref_best['model_state_dict'].items():
                assert torch.equal(value.cpu(), best['model_state_dict'][key].cpu()), key
            reran = int(midway['epoch']) == 1
            rows.append((fault, int(midway['epoch']), 'rerun' if reran else 'fill', 'match'))
            print('FAULT', fault, 'mid_epoch', midway['epoch'],
                  'final_epoch', done['epoch'],
                  'scheduler', done['scheduler_state_dict']['last_epoch'])
        print('FAULT_TABLE')
        for row in rows:
            print('%s | last_after_fault=%s | resume=%s | vs_continuous=%s' % row)
    finally:
        os.environ.pop('BLOCK_AMEND_COMMIT_FAULT', None)
        os.environ.pop('BLOCK_AMEND_SAVE_EVERY_EPOCH', None)
        bam.BASELINE_FIXED.clear()
        bam.BASELINE_FIXED.update(saved)


if __name__ == '__main__':
    test_commit_id_does_not_draw_training_rng()
    test_shell_profile_flags()
    test_protocol_conflicts()
    test_hidden_same_shape_swap_and_manifest()
    test_explicit_profiles_and_fgrg_cross_commit()
    test_state_ids_and_manifest_integrity()
    test_main_faults_and_determinism()
    print('fgrg recovery tests passed')
