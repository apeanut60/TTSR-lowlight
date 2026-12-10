"""Last-level Zf affine on fgrg31/32/33.

CPU checks use a small FGRG and, where a full enhance model is required, the
LTE stub. They are not a VGG quality run. The real VGG forward is
``tests/smoke_fgrg_latecond_gpu.py``.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import torch
import torch.nn.functional as F

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)

from model.CSFIUNet import CSFIUNet
from model.restoration_config import (
    FGRG_DEFAULTS, GAIN_COND_LAST, GAIN_COND_NONE, LATECOND_DEFAULTS,
    LAYOUT_FGRG, MODEL_VARIANT_FGRG, MODEL_VARIANT_FGRG_LATECOND,
    refuse_incomplete_fgrg, restoration_config_from_args,
)
from model.weight_init import LATE_AFFINE_KEYS
from tests.test_csfi_fgrg_v3 import _fgrg_args, _fgrg_net


LATE = ('fgrg31', 'fgrg32', 'fgrg33')
EARLY = ('fgrg11', 'fgrg21', 'fgrg22')
AFFINE_SUFFIXES = tuple(key.split('MainNet.', 1)[1] for key in LATE_AFFINE_KEYS)


def _raises(exc, fn, text=None):
    try:
        fn()
    except exc as err:
        if text is not None and text not in str(err):
            raise AssertionError('missing %r in %s' % (text, err))
        return str(err)
    raise AssertionError('expected %s' % exc.__name__)


def _late_net(**kw):
    kw.setdefault('gain_conditioning', GAIN_COND_LAST)
    return _fgrg_net(**kw)


def _count(module):
    return sum(p.numel() for p in module.parameters())


def _late_args(**kw):
    args = _fgrg_args(**kw)
    args.model_variant = MODEL_VARIANT_FGRG_LATECOND
    for key, value in LATECOND_DEFAULTS.items():
        if not hasattr(args, key) or getattr(args, key) is None:
            setattr(args, key, value)
    args.model_variant = MODEL_VARIANT_FGRG_LATECOND
    return args


def _copy_shared(src, dst):
    missing, unexpected = dst.load_state_dict(src.state_dict(), strict=False)
    assert list(unexpected) == []
    assert set(missing) == set(AFFINE_SUFFIXES), missing
    for name in LATE:
        conv = getattr(dst, name).gain_affine
        assert float(conv.weight.detach().abs().sum()) == 0.0
        assert float(conv.bias.detach().abs().sum()) == 0.0


def _ref_forward(net, x, **kw):
    return net(
        x,
        S=torch.randn(x.shape[0], 1, max(x.shape[-2] // 4, 1), max(x.shape[-1] // 4, 1)),
        T_lv3=torch.randn(x.shape[0], 256, max(x.shape[-2] // 4, 1), max(x.shape[-1] // 4, 1)),
        T_lv2=torch.randn(x.shape[0], 128, max(x.shape[-2] // 2, 1), max(x.shape[-1] // 2, 1)),
        T_lv1=torch.randn(x.shape[0], 64, x.shape[-2], x.shape[-1]),
        apply_illum=False, apply_ref_illum=False, **kw)


def test_params_and_call_site():
    old = _fgrg_net(n_feats=64)
    new = _late_net(n_feats=64)
    assert old.model_variant == MODEL_VARIANT_FGRG
    assert old.gain_conditioning == GAIN_COND_NONE
    assert new.model_variant == MODEL_VARIANT_FGRG_LATECOND
    assert new.gain_conditioning == GAIN_COND_LAST
    cg = int(new.spatial_gain.channels[0])
    one = cg * (2 * 64) + (2 * 64)
    delta = _count(new) - _count(old)
    print('affine_one=%d delta=%d cg=%d' % (one, delta, cg))
    assert one == 4224, one
    assert delta == 3 * one == 12672, delta
    pointers = []
    for name in LATE:
        conv = getattr(new, name).gain_affine
        assert isinstance(conv, torch.nn.Conv2d)
        assert conv.kernel_size == (1, 1)
        assert _count(conv) == one
        assert float(conv.weight.detach().abs().sum()) == 0.0
        assert float(conv.bias.detach().abs().sum()) == 0.0
        pointers.append(conv.weight.data_ptr())
        pointers.append(conv.bias.data_ptr())
    assert len(pointers) == len(set(pointers))
    for name in EARLY:
        assert getattr(new, name).gain_affine is None
        assert getattr(old, name).gain_affine is None
        assert not any(k.startswith(name + '.gain_affine') for k in new.state_dict())
    assert not any('gain_affine' in k for k in old.state_dict())
    ident = new.restoration_identity()
    assert ident['gain_conditioning'] == GAIN_COND_LAST
    flags = {g['name']: g['gain_affine'] for g in ident['groups']}
    assert flags == {
        'fgrg11': False, 'fgrg21': False, 'fgrg22': False,
        'fgrg31': True, 'fgrg32': True, 'fgrg33': True,
    }
    cfg_old = restoration_config_from_args(SimpleNamespace(
        model_variant=MODEL_VARIANT_FGRG))
    cfg_new = restoration_config_from_args(SimpleNamespace(
        model_variant=MODEL_VARIANT_FGRG_LATECOND))
    assert cfg_old == FGRG_DEFAULTS
    assert cfg_old['gain_conditioning'] == GAIN_COND_NONE
    assert cfg_new == LATECOND_DEFAULTS
    assert cfg_new['gain_context_source'] == 'zf'
    assert cfg_new['gain_context_groups'] == 'fgrg31,fgrg32,fgrg33'
    assert cfg_new['gain_affine_form'] == 'conv1x1_affine_v1'
    assert cfg_new['gain_affine_init'] == 'zeros'
    assert cfg_new['match_topk'] == 4
    assert cfg_new['match_temperature'] == 0.1
    assert cfg_new['gain_estimator'] == 'multiscale_spatial_v1'
    bare = {'model_variant': MODEL_VARIANT_FGRG, 'restoration_layout': LAYOUT_FGRG,
            'fgrg_inner_block': 'lfca', 'fgrg_lfca_depth': 1, 'fgrg_split': 'balanced'}
    refuse_incomplete_fgrg(bare)
    _raises(ValueError, lambda: refuse_incomplete_fgrg({
        'model_variant': MODEL_VARIANT_FGRG_LATECOND,
        'restoration_layout': LAYOUT_FGRG,
        'fgrg_inner_block': 'lfca', 'fgrg_lfca_depth': 1, 'fgrg_split': 'balanced',
    }), 'gain_conditioning')
    print('params_and_call_site ok')


def test_only_last_level_receives_context():
    torch.manual_seed(0)
    net = _late_net(n_feats=8, blocks='2+2+2+2')
    net.eval()
    seen = {}

    def _pre(name):
        def _hook(module, inputs):
            seen[name] = 'context' if len(inputs) > 1 and inputs[1] is not None else 'plain'
        return _hook

    hooks = [getattr(net, name).register_forward_pre_hook(_pre(name))
             for name in EARLY + LATE]
    box = {}

    def _zf(module, inputs, output):
        box['zf'] = output[0]
    zhook = net.spatial_gain.register_forward_hook(_zf)
    x = torch.randn(1, 3, 32, 32)
    y = net(x, use_reference=False, apply_illum=False, apply_ref_illum=False)
    for hook in hooks:
        hook.remove()
    zhook.remove()
    assert y.shape[-2:] == (32, 32)
    assert seen[EARLY[0]] == 'plain' and seen['fgrg21'] == 'plain'
    assert seen['fgrg22'] == 'plain'
    assert all(seen[name] == 'context' for name in LATE)
    stem = {}
    zhook = net.spatial_gain.register_forward_hook(_zf)
    encoded = net.encode_low_stem(x)
    zhook.remove()
    assert 'gain_context31' not in stem
    assert encoded['gain_context31'].data_ptr() == box['zf'].data_ptr()
    assert encoded['gain_context32'].shape[-2:] == encoded['e1'].shape[-2:]
    assert encoded['gain_context33'].shape[-2:] == encoded['e0'].shape[-2:]
    assert encoded['gain_context32'].data_ptr() != box['zf'].data_ptr()
    assert encoded['gain_context33'].data_ptr() != box['zf'].data_ptr()
    old = _fgrg_net(n_feats=8, blocks='2+2+2+2')
    old_stem = old.encode_low_stem(x)
    assert 'gain_context31' not in old_stem
    _raises(RuntimeError, lambda: net.fgrg11(
        torch.randn(1, 8, 8, 8), torch.randn(1, 32, 8, 8)), 'no gain_affine')
    broken = dict(encoded)
    del broken['gain_context32']
    _raises(RuntimeError, lambda: net(
        x, stem=broken, use_reference=False, apply_illum=False,
        apply_ref_illum=False), 'gain_context32')
    bad = dict(encoded)
    bad['gain_context31'] = bad['gain_context31'][..., :1, :]
    _raises(RuntimeError, lambda: net(
        x, stem=bad, use_reference=False, apply_illum=False,
        apply_ref_illum=False), 'spatial')
    print('only_last_level ok')


def test_zero_init_matches_old():
    from tests.test_block_amend_round2 import _patch_lte
    _patch_lte()
    from model.TTSREnhance import TTSREnhance
    from model.tiled_infer import tiled_forward

    torch.manual_seed(2)
    old = _fgrg_net(n_feats=8, blocks='2+2+2+2')
    new = _late_net(n_feats=8, blocks='2+2+2+2')
    _copy_shared(old, new)
    old.eval()
    new.eval()
    x = torch.randn(1, 3, 32, 36)
    with torch.no_grad():
        a = old(x, use_reference=False, apply_illum=False, apply_ref_illum=False)
        b = new(x, use_reference=False, apply_illum=False, apply_ref_illum=False)
    assert torch.allclose(a, b, atol=1e-6, rtol=1e-6), (a - b).abs().max()

    src_args = _fgrg_args(n_feats=8, num_res_blocks='2+2+2+2')
    dst_args = _late_args(n_feats=8, num_res_blocks='2+2+2+2')
    src = TTSREnhance(src_args).eval()
    dst = TTSREnhance(dst_args).eval()
    missing, unexpected = dst.load_state_dict(src.state_dict(), strict=False)
    assert list(unexpected) == []
    assert set(missing) == set(LATE_AFFINE_KEYS), missing
    batch = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        direct_a = src(lr=batch, lrsr=batch, ref=batch, refsr=batch,
                       apply_illum=False, apply_ref_illum=False)[0]
        direct_b = dst(lr=batch, lrsr=batch, ref=batch, refsr=batch,
                       apply_illum=False, apply_ref_illum=False)[0]
        tile_a = tiled_forward(
            src, batch, batch, batch, batch, tile_size=24, overlap=8,
            apply_illum=False, apply_ref_illum=False)
        tile_b = tiled_forward(
            dst, batch, batch, batch, batch, tile_size=24, overlap=8,
            apply_illum=False, apply_ref_illum=False)
    assert torch.allclose(direct_a, direct_b, atol=1e-5, rtol=1e-5)
    assert torch.allclose(tile_a, tile_b, atol=1e-5, rtol=1e-5)
    print('zero_init direct_max', float((direct_a - direct_b).abs().max()),
          'tile_max', float((tile_a - tile_b).abs().max()))


def test_nonzero_path_and_grad():
    torch.manual_seed(3)
    old = _fgrg_net(n_feats=8, blocks='2+2+2+2').eval()
    new = _late_net(n_feats=8, blocks='2+2+2+2').eval()
    _copy_shared(old, new)
    captured = {'old': {}, 'new': {}}

    def _keep(slot, name):
        def _hook(module, inputs, output):
            captured[slot][name] = output
        return _hook

    hooks = []
    for slot, net in (('old', old), ('new', new)):
        hooks.append(net.ex123.register_forward_hook(_keep(slot, 'ex123')))
        hooks.append(net.fgrg11.register_forward_hook(_keep(slot, 'fgrg11')))
        hooks.append(net.fgrg33.register_forward_hook(_keep(slot, 'fgrg33')))
    with torch.no_grad():
        for name in LATE:
            conv = getattr(new, name).gain_affine
            conv.weight.normal_(0, 0.05)
            conv.bias.normal_(0, 0.05)
    x = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        y_old = old(x, use_reference=False, apply_illum=False, apply_ref_illum=False)
        y_new = new(x, use_reference=False, apply_illum=False, apply_ref_illum=False)
    for hook in hooks:
        hook.remove()
    for part, other in zip(captured['old']['ex123'], captured['new']['ex123']):
        assert torch.allclose(part, other, atol=1e-5, rtol=1e-5)
    assert torch.allclose(
        captured['old']['fgrg11'], captured['new']['fgrg11'], atol=1e-5, rtol=1e-5)
    fgrg33_delta = float((captured['old']['fgrg33'] - captured['new']['fgrg33']).abs().max())
    output_delta = float((y_old - y_new).abs().max())
    # MergeTail's last 1x1 is scaled by 0.01, so the image delta is much
    # smaller than the group delta. Both must move; neither is a quality claim.
    assert fgrg33_delta > 1e-3, fgrg33_delta
    assert output_delta > 1e-6, output_delta
    print('nonzero fgrg33_delta', fgrg33_delta, 'output_delta', output_delta)

    stem = new.encode_low_stem(x)
    with torch.no_grad():
        base_out = new(x, stem=stem, use_reference=False,
                       apply_illum=False, apply_ref_illum=False)
        changed = dict(stem)
        changed['gain_context33'] = torch.randn_like(stem['gain_context33'])
        moved = new(x, stem=changed, use_reference=False,
                    apply_illum=False, apply_ref_illum=False)
    assert not torch.allclose(base_out, moved, atol=1e-4, rtol=1e-4)

    net = _late_net(n_feats=8, blocks='2+2+2+2').train()
    for name in LATE:
        conv = getattr(net, name).gain_affine
        torch.nn.init.zeros_(conv.weight)
        torch.nn.init.zeros_(conv.bias)
    held = {}

    def _gain(module, inputs, output):
        output[0].retain_grad()
        held['zf'] = output[0]

    def _tail(module, inputs, output):
        held['residual'] = output

    ghook = net.spatial_gain.register_forward_hook(_gain)
    thook = net.merge_tail.register_forward_hook(_tail)
    x = torch.randn(1, 3, 32, 32)
    net(x, use_reference=False, apply_illum=False, apply_ref_illum=False)
    held['residual'].sum().backward()
    for name in LATE:
        weight = getattr(net, name).gain_affine.weight
        assert weight.grad is not None and torch.isfinite(weight.grad).all()
        assert float(weight.grad.abs().sum()) > 0
    assert held['zf'].grad is not None
    assert torch.allclose(held['zf'].grad, torch.zeros_like(held['zf'].grad))
    assert net.spatial_gain.readout.weight.grad is None

    net.zero_grad(set_to_none=True)
    with torch.no_grad():
        for name in LATE:
            getattr(net, name).gain_affine.weight.normal_(0, 0.05)
    net(x, use_reference=False, apply_illum=False, apply_ref_illum=False)
    held['residual'].sum().backward()
    assert torch.isfinite(held['zf'].grad).all()
    assert float(held['zf'].grad.abs().sum()) > 0
    assert net.spatial_gain.readout.weight.grad is None
    ghook.remove()
    thook.remove()

    fresh = _late_net(n_feats=8, blocks='2+2+2+2').train()
    params = [p for name in LATE for p in getattr(fresh, name).gain_affine.parameters()]
    opt = torch.optim.Adam(params, lr=1e-2)
    held = {}
    ghook = fresh.spatial_gain.register_forward_hook(_gain)
    thook = fresh.merge_tail.register_forward_hook(_tail)
    fresh(x, use_reference=False, apply_illum=False, apply_ref_illum=False)
    held['residual'].sum().backward()
    opt.step()
    assert float(fresh.fgrg33.gain_affine.weight.detach().abs().sum()) > 0
    fresh.zero_grad(set_to_none=True)
    fresh(x, use_reference=False, apply_illum=False, apply_ref_illum=False)
    held['residual'].sum().backward()
    assert float(held['zf'].grad.abs().sum()) > 0
    assert torch.isfinite(held['zf'].grad).all()
    ghook.remove()
    thook.remove()

    bypass = _late_net(n_feats=8, blocks='2+2+2+2').eval()
    fired = []
    hook = bypass.fgrg33.gain_affine.register_forward_hook(
        lambda m, i, o: fired.append(1))
    _ref_forward(
        bypass, torch.randn(1, 3, 32, 32),
        stage_mode_lv3='branch_bypass', stage_mode_lv2='branch_bypass',
        stage_mode_lv1='branch_bypass')
    hook.remove()
    assert fired == [1]
    noref = []
    hook = bypass.fgrg31.gain_affine.register_forward_hook(
        lambda m, i, o: noref.append(tuple(i[0].shape)))
    bypass(torch.randn(1, 3, 32, 32), use_reference=False,
           apply_illum=False, apply_ref_illum=False)
    hook.remove()
    assert len(noref) == 1 and noref[0][1] == 32
    print('nonzero_path_and_grad ok')


def test_tile_context_coordinates():
    from tests.test_block_amend_round2 import _patch_lte
    _patch_lte()
    from model.TTSREnhance import TTSREnhance
    from model.tiled_infer import pad_to_multiple, tile_spans, tiled_forward

    torch.manual_seed(4)
    model = TTSREnhance(_late_args(n_feats=8, num_res_blocks='2+2+2+2')).eval()
    with torch.no_grad():
        for name in LATE:
            conv = getattr(model.MainNet, name).gain_affine
            conv.weight.normal_(0, 0.05)
            conv.bias.normal_(0, 0.02)
    assert model.SearchTransfer.match_topk == 4
    assert model.SearchTransfer.matching_mode == 'topk_soft'

    def resize_ref(src, size):
        size = (int(size[0]), int(size[1]))
        if tuple(src.shape[-2:]) == size:
            return src
        return F.interpolate(src, size=size, mode='bilinear', align_corners=False)

    def check(h, w, tile, overlap):
        lr = torch.randn(1, 3, h, w)
        records = {name: [] for name in LATE}
        shapes = {}
        counts = {'sfe': 0, 'gain': 0}
        hooks = []
        for name in LATE:
            conv = getattr(model.MainNet, name).gain_affine

            def _conv(module, inputs, output, name=name):
                records[name].append((
                    inputs[0].detach().clone(), output.detach().clone()))
            hooks.append(conv.register_forward_hook(_conv))

        def _sfe(module, inputs, output):
            shapes['e0'] = tuple(output.shape[-2:])
            counts['sfe'] += 1

        def _down1(module, inputs, output):
            shapes['e1'] = tuple(output.shape[-2:])

        def _down2(module, inputs, output):
            shapes['e2'] = tuple(output.shape[-2:])

        def _gain(module, inputs, output):
            shapes['zf'] = output[0].detach().clone()
            counts['gain'] += 1

        hooks.append(model.MainNet.SFE.register_forward_hook(_sfe))
        hooks.append(model.MainNet.down1.register_forward_hook(_down1))
        hooks.append(model.MainNet.down2.register_forward_hook(_down2))
        hooks.append(model.MainNet.spatial_gain.register_forward_hook(_gain))
        model.MainNet.gain_forward_calls = 0
        try:
            tiled_forward(
                model, lr, lr, None, None, tile_size=tile, overlap=overlap,
                apply_illum=False, apply_ref_illum=False)
        finally:
            for hook in hooks:
                hook.remove()
        assert model.MainNet.gain_forward_calls == 1, (h, w, tile)
        assert counts['gain'] == 1 and counts['sfe'] == 1
        assert float(shapes['zf'].std()) > 1e-4
        full = {
            'fgrg31': resize_ref(shapes['zf'], shapes['e2']),
            'fgrg32': resize_ref(shapes['zf'], shapes['e1']),
            'fgrg33': resize_ref(shapes['zf'], shapes['e0']),
        }
        lr_w, _ = pad_to_multiple(lr, 4)
        tile_used = int(math.ceil(int(tile) / 4.0) * 4)
        overlap_used = int(math.floor(int(overlap) / 4.0) * 4)
        spans_y = tile_spans(int(lr_w.shape[-2]), tile_used, overlap_used)
        spans_x = tile_spans(int(lr_w.shape[-1]), tile_used, overlap_used)
        scale = {'fgrg31': 4, 'fgrg32': 2, 'fgrg33': 1}
        worst = 0.0
        index = 0
        for y0, y1 in spans_y:
            for x0, x1 in spans_x:
                for name in LATE:
                    got_in, got_out = records[name][index]
                    div = scale[name]
                    ref = full[name][..., y0 // div:y1 // div, x0 // div:x1 // div]
                    assert got_in.shape == ref.shape, (name, got_in.shape, ref.shape)
                    diff = float((got_in - ref).abs().max())
                    worst = max(worst, diff)
                    assert torch.allclose(got_in, ref, atol=1e-5, rtol=1e-5), (
                        h, w, name, diff)
                    pred = getattr(model.MainNet, name).gain_affine(ref)
                    out_diff = float((got_out - pred).abs().max())
                    worst = max(worst, out_diff)
                    assert torch.allclose(got_out, pred, atol=1e-5, rtol=1e-5)
                index += 1
        assert index == len(records['fgrg31']) >= 1
        print('tile', (h, w), 'tiles', index, 'worst', worst)

    check(64, 64, 64, 0)
    check(96, 80, 64, 32)
    check(31, 33, 24, 8)
    print('tile_context_coordinates ok')


def _pack_from(model, args, **kw):
    from block_amend_ckpt import build_checkpoint_pack
    from block_amend_main import build_optimizer
    opt, sched = build_optimizer(model, args)
    pack = build_checkpoint_pack(
        model=model, opt=opt, sched=sched, epoch=kw.get('epoch', 4),
        global_step=2, best_val_psnr=-1, best_epoch=0,
        validation_completed=False, args=args,
        split_identity={'train_hash': 'a', 'val_hash': 'b'},
        init_scope='fresh', init_checkpoint='', run_id='late-src',
        rng_state={'python_random': None}, metric_protocol='rgb_float_clipped_v1')
    return pack


def test_weights_only_loader():
    from tests.test_block_amend_round2 import _patch_lte
    _patch_lte()
    from model.TTSREnhance import TTSREnhance
    from model.weight_init import load_fgrg_weights_only

    torch.manual_seed(5)
    src_args = _fgrg_args(n_feats=8, num_res_blocks='2+2+2+2')
    dst_args = _late_args(n_feats=8, num_res_blocks='2+2+2+2')
    src = TTSREnhance(src_args)
    dst = TTSREnhance(dst_args)
    with torch.no_grad():
        src.MainNet.fgrg11.tail.weight.add_(0.25)
    pack = _pack_from(src, src_args)
    pack['optimizer_state_dict'] = {'sentinel': 1}
    pack['epoch'] = 9
    before = {k: v.detach().clone() for k, v in dst.state_dict().items()
              if k in LATE_AFFINE_KEYS}
    load_fgrg_weights_only(dst, 'source.pt', preloaded=pack)
    assert torch.allclose(
        dst.MainNet.fgrg11.tail.weight, src.MainNet.fgrg11.tail.weight)
    for key, value in before.items():
        assert torch.equal(dst.state_dict()[key], value)
    same = TTSREnhance(dst_args)
    with torch.no_grad():
        dst.MainNet.fgrg33.gain_affine.weight.add_(0.1)
    late_pack = _pack_from(dst, dst_args)
    load_fgrg_weights_only(same, 'late.pt', preloaded=late_pack)
    assert torch.allclose(
        same.MainNet.fgrg33.gain_affine.weight,
        dst.MainNet.fgrg33.gain_affine.weight)

    broken = dict(pack)
    broken['model_state_dict'] = dict(pack['model_state_dict'])
    del broken['model_state_dict']['MainNet.fgrg11.tail.weight']
    victim = TTSREnhance(dst_args)
    _raises(RuntimeError, lambda: load_fgrg_weights_only(
        victim, 'bad.pt', preloaded=broken), 'missing')
    extra = dict(pack)
    extra['model_state_dict'] = dict(pack['model_state_dict'])
    extra['model_state_dict']['MainNet.extra.weight'] = torch.zeros(1)
    victim = TTSREnhance(dst_args)
    _raises(RuntimeError, lambda: load_fgrg_weights_only(
        victim, 'extra.pt', preloaded=extra), 'unexpected')
    v2 = dict(pack)
    v2['model_variant'] = 'csfi_lfca_mgain_topk_v2'
    v2['config'] = dict(pack['config'])
    v2['config']['model_variant'] = 'csfi_lfca_mgain_topk_v2'
    _raises(RuntimeError, lambda: load_fgrg_weights_only(
        TTSREnhance(dst_args), 'v2.pt', preloaded=v2), 'weights-only')
    print('weights_only_loader ok')


def test_script_and_main_path():
    import block_amend_main as bam
    from dataset.block_amend_lolv2 import collect_triplets, save_split_manifests
    from tests.test_block_amend_round2 import _patch_lte
    from tests.test_fgrg_engineering import _png_tree

    script = os.path.join(ROOT, 'train', 'train_block_amend_fgrg_latecond.sh')
    proc = subprocess.run(['bash', '-n', script], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    stub_dir = tempfile.mkdtemp()
    stub = os.path.join(stub_dir, 'capture_python.py')
    with open(stub, 'w') as handle:
        handle.write(
            '#!/usr/bin/env python3\n'
            'import json, os, sys\n'
            'open(os.environ["ARGV_OUT"], "w").write(json.dumps(sys.argv))\n')
    os.chmod(stub, 0o755)
    split = os.path.join(stub_dir, 'splits')
    os.makedirs(split)
    dummy = os.path.join(stub_dir, 'source.pt')
    open(dummy, 'wb').write(b'not-a-real-pack')

    def capture(cmd, extra, name):
        out = os.path.join(stub_dir, name)
        env = os.environ.copy()
        env['PYTHON'] = stub
        env['ARGV_OUT'] = out
        for key in ('DATA', 'TRAIN_REF', 'TEST_REF', 'SPLIT_DIR',
                    'ALLOW_PARTIAL_COVERAGE', 'NUM_WORKERS', 'INIT_CHECKPOINT',
                    'RESUME_CHECKPOINT', 'MODEL_PATH', 'MATCH_TOPK',
                    'EXPERIMENT_VERSION', 'TRAINING_RECIPE'):
            env.pop(key, None)
        env.update(extra)
        ran = subprocess.run(
            ['bash', script, cmd], env=env, cwd=ROOT, capture_output=True, text=True)
        assert ran.returncode == 0, ran.stderr
        argv = json.load(open(out))
        argv = argv[argv.index('block_amend_main.py') + 1:]
        bam.build_parser().parse_args(argv)
        return argv

    pre = capture('preflight', {
        'SPLIT_DIR': split,
        'PREFLIGHT_DIR': os.path.join(stub_dir, 'pre'),
        'SAVE_DIR': os.path.join(stub_dir, 'train'),
    }, 'pre.json')
    assert pre[pre.index('--model_variant') + 1] == MODEL_VARIANT_FGRG_LATECOND
    assert pre[pre.index('--init_scope') + 1] == 'fresh'
    assert pre[pre.index('--msgrad_w') + 1] == '0.1'
    assert pre[pre.index('--match_topk') + 1] == '4'
    fresh = capture('train', {
        'SPLIT_DIR': split,
        'SAVE_DIR': os.path.join(stub_dir, 'train'),
    }, 'train.json')
    assert fresh[fresh.index('--init_scope') + 1] == 'fresh'
    loaded = capture('train', {
        'SPLIT_DIR': split,
        'SAVE_DIR': os.path.join(stub_dir, 'from-weights'),
        'INIT_CHECKPOINT': dummy,
    }, 'init.json')
    assert loaded[loaded.index('--init_scope') + 1] == 'weights_only'
    assert loaded[loaded.index('--init_checkpoint') + 1] == dummy

    _patch_lte()
    root = tempfile.mkdtemp()
    ids = ['%05d' % i for i in range(1, 6)]
    _png_tree(root, ids, h=48, w=48)
    items, _ = collect_triplets(
        root, 'Train', subset='real', ref_subdir='nanobanana_ref_v2',
        require_all=True)
    by_id = {it['id']: it for it in items}
    source = os.path.join(root, 'splits')
    save_split_manifests(
        [by_id[i] for i in ids[:4]], [by_id[ids[4]]], source,
        dataset_dir=root, ref_subdir='nanobanana_ref_v2', batch_size=2)
    saved = dict(bam.BASELINE_FIXED)
    bam.BASELINE_FIXED.update(
        num_res_blocks='2+2+2+2', n_feats=16, ref_correction_feats=4,
        tile_size=32, tile_overlap=8)
    argv = [
        '--cpu', '--num_workers', '0', '--dataset_dir', root,
        '--model_variant', MODEL_VARIANT_FGRG_LATECOND,
        '--restoration_layout', LAYOUT_FGRG,
        '--gain_estimator', 'multiscale_spatial_v1',
        '--msgrad_w', '0.1',
        '--loss_recipe', 'l1_msssim_signed_grad2scale_v1',
        '--split_dir', source, '--batch_size', '2',
        '--train_crop_size', '32', '--num_epochs', '1',
        '--print_every', '1', '--val_every', '1',
        '--require_model_variant', MODEL_VARIANT_FGRG_LATECOND]
    try:
        train = os.path.join(root, 'train')
        bam.main(['--mode', 'train', '--save_dir', train,
                  '--init_scope', 'fresh'] + argv)
        last = os.path.join(train, 'checkpoint_last.pt')
        pack = torch.load(last)
        assert pack['model_variant'] == MODEL_VARIANT_FGRG_LATECOND
        assert pack['config']['gain_conditioning'] == GAIN_COND_LAST
        assert pack['config']['gain_context_source'] == 'zf'
        assert pack['config']['msgrad_w'] == 0.1
        assert pack['config']['loss_recipe'] == 'l1_msssim_signed_grad2scale_v1'
        assert pack['config']['match_topk'] == 4
        assert pack['epoch'] == 1
        names = []
        for group in pack['optimizer_param_manifest']['groups']:
            names.extend(group['names'])
        for key in LATE_AFFINE_KEYS:
            assert names.count(key) == 1, key
        metrics = json.load(open(os.path.join(train, 'train_metrics_ep00001.json')))
        assert metrics['terms']['msgrad_s0_raw'] is not None
        bam.main(['--mode', 'resume', '--resume_checkpoint', last,
                  '--save_dir', train, '--num_epochs', '2',
                  '--cpu', '--num_workers', '0'])
        assert torch.load(last)['epoch'] == 2
        val = os.path.join(root, 'val')
        bam.main(['--mode', 'eval', '--eval_split', 'val', '--model_path', last,
                  '--save_dir', val, '--cpu', '--num_workers', '0',
                  '--require_model_variant', MODEL_VARIANT_FGRG_LATECOND])
        summary = json.load(open(os.path.join(val, 'eval_val.json')))
        assert summary['n'] == 1
        assert summary['model_variant'] == MODEL_VARIANT_FGRG_LATECOND
        print('main_loop', metrics['terms']['total_loss'], 'val_n', summary['n'])

        from model.TTSREnhance import TTSREnhance
        src_args = _fgrg_args(n_feats=16, num_res_blocks='2+2+2+2')
        src = TTSREnhance(src_args)
        source_pack = _pack_from(src, src_args, epoch=9)
        source_pack['optimizer_state_dict'] = {'sentinel': 1}
        source_pack['epoch'] = 9
        source_path = os.path.join(root, 'plain_fgrg.pt')
        torch.save(source_pack, source_path)
        warmed = os.path.join(root, 'warm')
        bam.main(['--mode', 'train', '--save_dir', warmed,
                  '--init_scope', 'weights_only',
                  '--init_checkpoint', source_path] + argv)
        warm_pack = torch.load(os.path.join(warmed, 'checkpoint_last.pt'))
        assert warm_pack['epoch'] == 1
        assert warm_pack['model_variant'] == MODEL_VARIANT_FGRG_LATECOND
        assert warm_pack['init_scope'] == 'weights_only'
        log = open(os.path.join(warmed, 'block_amend.log')).read()
        assert 'mode=weights_only' in log
        assert 'source_variant=%s' % MODEL_VARIANT_FGRG in log
        assert 'source_optimizer_ignored=True' in log
        print('weights_only_main ok')
    finally:
        bam.BASELINE_FIXED.clear()
        bam.BASELINE_FIXED.update(saved)


if __name__ == '__main__':
    test_params_and_call_site()
    test_only_last_level_receives_context()
    test_zero_init_matches_old()
    test_nonzero_path_and_grad()
    test_tile_context_coordinates()
    test_weights_only_loader()
    test_script_and_main_path()
    print('test_fgrg_latecond passed')
