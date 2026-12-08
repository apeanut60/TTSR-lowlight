"""v3 objective wiring, constant-lr derivation, and arm isolation. No VGG."""
from __future__ import annotations

import copy
import os
import random
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)

from block_amend_v3 import (  # noqa: E402
    ADAPT_LR, ARM_C0, ARM_C1, ConstantLRSchedule, isolated_call,
    probe_origin, select_probe_ids, train_pair_in_order, training_epoch_index,
)
from loss.block_amend_objective import compute_training_loss  # noqa: E402
from loss.loss_enhance import MSSSIMLoss, ReconstructionLoss, get_loss_dict_enhance  # noqa: E402
from loss.multiscale_gradient_loss import MultiScaleSignedGradientLoss  # noqa: E402
from tests.test_block_amend_round2 import _patch_lte, _tiny_args  # noqa: E402


def _raises(exc, fn, contains=None):
    try:
        fn()
    except exc as e:
        if contains is not None and contains not in str(e):
            raise AssertionError('%r not in %s' % (contains, e))
        return str(e)
    raise AssertionError('expected %s' % exc.__name__)


def _old_loss(sr, hr):
    return ReconstructionLoss('l1')(sr, hr) + MSSSIMLoss()(sr, hr)


def test_c0_matches_old_and_c1_adds_once():
    torch.manual_seed(2)
    sr = torch.randn(2, 3, 32, 32, requires_grad=True)
    hr = torch.randn(2, 3, 32, 32)
    old = _old_loss(sr, hr)
    g_old = torch.autograd.grad(old, sr, retain_graph=True)[0]
    modules = {
        'rec_loss': ReconstructionLoss('l1'),
        'ms_ssim_loss': MSSSIMLoss(),
        'msgrad_loss': MultiScaleSignedGradientLoss(),
    }
    c0_args = SimpleNamespace(rec_w=1.0, ms_ssim_w=1.0, msgrad_w=0.0)
    total0, terms0, _p = compute_training_loss(
        sr, hr, modules, c0_args, metric_msgrad=modules['msgrad_loss'])
    g0 = torch.autograd.grad(total0, sr, retain_graph=True)[0]
    assert torch.allclose(total0, old, atol=1e-6, rtol=1e-5)
    assert torch.allclose(g0, g_old, atol=1e-6, rtol=1e-5)
    assert float(terms0['msgrad_weighted']) == 0.0
    assert float(terms0['msgrad_combined_raw']) > 0.0

    c1_args = SimpleNamespace(rec_w=1.0, ms_ssim_w=1.0, msgrad_w=0.1)
    raw = modules['msgrad_loss'](sr, hr)
    total1, terms1, _p = compute_training_loss(sr, hr, modules, c1_args)
    assert torch.allclose(total1, old + 0.1 * raw, atol=1e-6, rtol=1e-5)
    assert torch.allclose(terms1['msgrad_weighted'], 0.1 * raw.detach(), atol=1e-6)
    # The module itself is unweighted, so the 0.1 is not applied twice.
    assert torch.allclose(raw, terms1['msgrad_combined_raw'], atol=1e-6)
    g1 = torch.autograd.grad(total1, sr, retain_graph=True)[0]
    g_ms = torch.autograd.grad(0.1 * raw, sr, retain_graph=False)[0]
    assert torch.allclose(g1, g_old + g_ms, atol=1e-5, rtol=1e-4)
    print('c0/c1 objective ok')


def test_backward_reaches_gain_trunk_and_not_lte():
    _patch_lte()
    from model.restoration_config import V2_DEFAULTS
    from model.TTSREnhance import TTSREnhance
    args = _tiny_args(
        model_variant='csfi_lfca_mgain_topk_v2', ms_ssim_w=1.0, msgrad_w=0.1,
        rec_w=1.0, freeze_lte=True)
    for key, value in V2_DEFAULTS.items():
        setattr(args, key, value)
    args.msgrad_w = 0.1
    args.ms_ssim_w = 1.0
    model = TTSREnhance(args).train()
    keys_before = tuple(model.state_dict().keys())
    modules = get_loss_dict_enhance(args, None)
    assert 'msgrad_loss' in modules
    torch.manual_seed(8)
    lr = torch.rand(1, 3, 32, 32) * 0.4 - 1
    hr = torch.rand(1, 3, 32, 32) * 2 - 1
    ref = torch.rand(1, 3, 32, 32) * 2 - 1
    ref.requires_grad_(True)
    model.zero_grad(set_to_none=True)
    sr = model(lr=lr, lrsr=lr, ref=ref, refsr=ref)[0]
    raw = modules['msgrad_loss'](sr, hr)
    assert all(p.grad is None for p in model.parameters())
    raw.backward()
    named = dict(model.named_parameters())

    def any_grad(prefix):
        found = False
        for name, param in named.items():
            if prefix in name and param.grad is not None and float(param.grad.abs().sum()) > 0:
                found = True
        return found

    assert any_grad('spatial_gain')
    assert any_grad('coarse_freq_block') or any_grad('SFE')
    assert any_grad('RefCorrection')
    assert all((not p.requires_grad) and p.grad is None
               for n, p in named.items() if n.startswith('LTE.'))
    assert ref.grad is not None and float(ref.grad.abs().sum()) > 0
    assert tuple(model.state_dict().keys()) == keys_before
    # A couple of real steps change a trunk weight and leave LTE unchanged.
    opt = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=1e-4)
    lte_before = {n: p.detach().clone() for n, p in named.items() if n.startswith('LTE.')}
    trunk = next(p for n, p in named.items() if 'coarse_freq_block' in n and p.requires_grad)
    before = trunk.detach().clone()
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        sr = model(lr=lr.detach(), lrsr=lr.detach(), ref=ref.detach(), refsr=ref.detach())[0]
        loss, _terms, _probe = compute_training_loss(sr, hr, modules, args)
        loss.backward()
        opt.step()
    assert not torch.equal(before, trunk.detach())
    for name, param in model.named_parameters():
        if name.startswith('LTE.'):
            assert torch.equal(lte_before[name], param.detach())
    print('stub gradient path ok')


def test_constant_lr_keeps_moments_and_resume_matches():
    torch.manual_seed(11)
    model = nn.Linear(5, 3)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        model(torch.randn(4, 5)).sum().backward()
        opt.step()
    before = {id(p): (st['exp_avg'].clone(), st['exp_avg_sq'].clone(), int(st['step']))
              for p, st in opt.state.items()}
    sched = ConstantLRSchedule(opt, ADAPT_LR)
    for p, st in opt.state.items():
        avg, sq, step = before[id(p)]
        assert torch.equal(avg, st['exp_avg'])
        assert torch.equal(sq, st['exp_avg_sq'])
        assert int(st['step']) == step
    assert abs(opt.param_groups[0]['lr'] - ADAPT_LR) < 1e-12
    for _ in range(20):
        sched.step()
    assert sched.last_epoch == 20
    assert abs(opt.param_groups[0]['lr'] - ADAPT_LR) < 1e-12

    def run(steps, resume_at=None):
        torch.manual_seed(4)
        net = nn.Linear(5, 3)
        net.load_state_dict(model.state_dict())
        optim = torch.optim.Adam(net.parameters(), lr=1e-4)
        optim.load_state_dict(opt.state_dict())
        schedule = ConstantLRSchedule(optim, ADAPT_LR)
        if resume_at is not None:
            schedule.load_state_dict(resume_at['sched'])
            net.load_state_dict(resume_at['weights'])
            optim.load_state_dict(resume_at['opt'])
            schedule.load_state_dict(resume_at['sched'])
        taken = 0
        start = 0 if resume_at is None else resume_at['done']
        saved = None
        while start + taken < steps:
            torch.manual_seed(100 + start + taken)
            optim.zero_grad(set_to_none=True)
            net(torch.randn(4, 5)).pow(2).mean().backward()
            assert abs(optim.param_groups[0]['lr'] - ADAPT_LR) < 1e-12
            optim.step()
            schedule.step()
            taken += 1
            if resume_at is None and start + taken == steps // 2:
                saved = {
                    'weights': {k: v.detach().clone() for k, v in net.state_dict().items()},
                    'opt': copy.deepcopy(optim.state_dict()),
                    'sched': dict(schedule.state_dict()),
                    'done': start + taken,
                }
        return {k: v.detach().clone() for k, v in net.state_dict().items()}, saved

    full, midpoint = run(4)
    resumed, _none = run(4, resume_at=midpoint)
    for key in full:
        assert torch.allclose(full[key], resumed[key], atol=1e-6, rtol=1e-5), key
    assert training_epoch_index(95, 1) == 96
    assert [training_epoch_index(95, i) for i in range(1, 21)] == list(range(96, 116))
    print('constant lr and resume ok')


def test_probe_and_rng_isolation():
    ids = ['b', 'a', 'c', 'd', 'e']
    torch.manual_seed(1)
    random.seed(1)
    before = torch.rand(4)
    again = select_probe_ids(ids, 3)
    after = torch.rand(4)
    torch.manual_seed(1)
    expect = torch.rand(4)
    assert torch.allclose(before, expect)
    # The second draw is the one after selection. Selection must not consume it,
    # so `after` equals a fresh second draw.
    torch.manual_seed(1)
    _ = torch.rand(4)
    second = torch.rand(4)
    assert torch.allclose(after, second)
    assert again == select_probe_ids(list(reversed(ids)), 3)
    y0, x0, y1, x1 = probe_origin('sample', 400, 600, 160)
    assert y1 - y0 == 160 and x1 - x0 == 160
    assert probe_origin('sample', 400, 600, 160) == (y0, x0, y1, x1)
    assert probe_origin('too-small', 40, 40, 160) is None

    train_gen = torch.Generator()
    val_gen = torch.Generator()
    train_gen.manual_seed(5)
    val_gen.manual_seed(6)
    train_state = train_gen.get_state().clone()
    torch.manual_seed(3)
    np.random.seed(3)
    random.seed(3)
    expected_t = torch.rand(3).clone()
    expected_n = np.random.rand(3).copy()
    expected_r = random.random()
    torch.manual_seed(3)
    np.random.seed(3)
    random.seed(3)

    def disturb():
        torch.randn(8)
        np.random.rand(4)
        random.random()
        train_gen.manual_seed(99)

    isolated_call(disturb, train_gen, val_gen)
    assert torch.equal(train_gen.get_state(), train_state)
    assert torch.allclose(torch.rand(3), expected_t)
    assert np.allclose(np.random.rand(3), expected_n)
    assert random.random() == expected_r
    print('probe and rng ok', again)


def test_absent_loss_is_not_upgraded_and_arms_do_not_replace_each_other():
    from block_amend_ckpt import (
        apply_absent_v3_loss, merge_resume_config, refuse_generic_resume_of_v3,
    )
    import block_amend_main as bam
    poison = dict(bam.BASELINE_FIXED)
    poison['msgrad_w'] = 0.1
    poison['experiment_version'] = 'v3'
    poison['loss_recipe'] = 'l1_msssim_signed_grad2scale_v1'
    old = {'model_variant': 'csfi_lfca_v1', 'rec_w': 1.0, 'ms_ssim_w': 1.0}
    args, _applied = merge_resume_config(old, SimpleNamespace(), set(), poison)
    assert float(args.msgrad_w) == 0.0
    assert args.loss_recipe == 'l1_msssim_v1'
    assert not hasattr(args, 'experiment_version')
    _raises(
        RuntimeError,
        lambda: merge_resume_config(
            old, SimpleNamespace(msgrad_w=0.1), {'msgrad_w'}, bam.BASELINE_FIXED),
        'msgrad_w')
    _raises(
        RuntimeError,
        lambda: refuse_generic_resume_of_v3(
            {'config': {'experiment_version': 'v3', 'scheduler_kind': 'constant_lr_v1'}}),
        'run_v3_msgrad_pair')
    merged = dict(poison)
    apply_absent_v3_loss(merged, old)
    assert merged['msgrad_w'] == 0.0
    assert 'experiment_version' not in merged

    tmp = tempfile.mkdtemp()
    try:
        bam.main([
            '--mode', 'train', '--msgrad_w', '0.1', '--save_dir', tmp,
            '--dataset_dir', tmp, '--num_epochs', '1', '--num_workers', '0'])
        raise AssertionError('generic train should refuse msgrad_w')
    except SystemExit as exc:
        assert 'msgrad' in str(exc).lower()

    calls = []

    def boom(arm_dir, device, **_k):
        calls.append(os.path.basename(arm_dir))
        if os.path.basename(arm_dir) == 'C0_control':
            raise RuntimeError('c0 failed')
        raise AssertionError('C1 was started after C0 failed')

    import block_amend_v3 as v3
    saved = v3.train_arm
    v3.train_arm = boom
    try:
        _raises(RuntimeError, lambda: train_pair_in_order(tmp, 'cpu'), 'c0 failed')
    finally:
        v3.train_arm = saved
    assert calls == ['C0_control']
    print('loss lock and arm isolation ok')


if __name__ == '__main__':
    print('Python', sys.version.split()[0], 'PyTorch', torch.__version__)
    test_c0_matches_old_and_c1_adds_once()
    test_backward_reaches_gain_trunk_and_not_lte()
    test_constant_lr_keeps_moments_and_resume_matches()
    test_probe_and_rng_isolation()
    test_absent_loss_is_not_upgraded_and_arms_do_not_replace_each_other()
    print('v3 msgrad pair tests passed')
