"""Six-group FGRG layout, old-layout regression, save/restore, tiled path."""
from __future__ import annotations

import os
import sys
import tempfile
from types import SimpleNamespace

import torch
import torch.nn as nn

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)

from model.CSFIUNet import CSFIUNet, ResBlock as TrunkResBlock
from model.frequency_mixer import LFCABlock
from model.restoration_config import (
    FGRG_DEFAULTS, LAYOUT_FGRG, MODEL_VARIANT, MODEL_VARIANT_FGRG,
    MODEL_VARIANT_V2, V2_DEFAULTS, refuse_incomplete_fgrg,
    restoration_config_from_args,
)
from model.restoration_groups import ResBlock as GroupResBlock
from tests.test_block_amend_round2 import _StubLTE, _patch_lte, _tiny_args


OLD_MARKERS = (
    'RB11.', 'RB21.', 'RB22.', 'RB31.', 'RB32.', 'RB33.',
    'conv11_tail.', 'conv21_tail.', 'conv22_tail.',
    'conv31_tail.', 'conv32_tail.', 'conv33_tail.',
    'coarse_freq_block.', 'middle_freq_block.',
)
GROUP_NAMES = ('fgrg11', 'fgrg21', 'fgrg22', 'fgrg31', 'fgrg32', 'fgrg33')


def _raises(exc, fn, text=None):
    try:
        fn()
    except exc as e:
        if text is not None and text not in str(e):
            raise AssertionError('missing %r in %s' % (text, e))
        return
    raise AssertionError('expected %s' % exc.__name__)


def _fgrg_net(n_feats=16, blocks='8+8+4+2', **kw):
    cfg = dict(
        num_res_blocks=blocks,
        n_feats=n_feats,
        restoration_block='fgrg',
        restoration_layout=LAYOUT_FGRG,
        gain_estimator='multiscale_spatial_v1',
        gain_channels=(32, 64),
        gain_res_blocks=(2, 2, 1),
    )
    cfg.update(kw)
    return CSFIUNet(**cfg)


def _legacy_net(variant_gain='local_affine', **kw):
    cfg = dict(
        num_res_blocks='8+8+4+2',
        n_feats=64,
        restoration_block='lfca',
        gain_estimator=variant_gain,
    )
    cfg.update(kw)
    return CSFIUNet(**cfg)


def _count_params(module):
    return sum(p.numel() for p in module.parameters())


def _count_trainable(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def test_param_arithmetic():
    old = _legacy_net('multiscale_spatial_v1')
    new = _fgrg_net(n_feats=64)
    one = sum(p.numel() for p in new.fgrg11.lfca.parameters())
    assert one == sum(p.numel() for p in old.coarse_freq_block.parameters())
    old_n = _count_params(old)
    new_n = _count_params(new)
    delta = new_n - old_n
    print('CSFIUNet old=%d new=%d delta=%d one_lfca=%d' % (
        old_n, new_n, delta, one))
    assert delta == 4 * one, (old_n, new_n, one, delta)
    # Quoted structure check. Report the measured values either way.
    print('quoted old 4116372 measured %d; quoted new 4327576 measured %d' % (
        old_n, new_n))
    per = {name: _count_params(getattr(new, name)) for name in GROUP_NAMES}
    print('fgrg params %s' % per)
    assert len(set(per.values())) == 3  # 8, 4 and 2 are three sizes; pairs match
    assert per['fgrg21'] == per['fgrg22']
    assert per['fgrg31'] == per['fgrg32'] == per['fgrg33']
    assert (new.fgrg11.n_pre, new.fgrg11.n_post) == (4, 4)
    assert (new.fgrg21.n_pre, new.fgrg22.n_pre) == (2, 2)
    assert (new.fgrg31.n_pre, new.fgrg32.n_pre, new.fgrg33.n_pre) == (1, 1, 1)
    sfe = sum(isinstance(m, TrunkResBlock) for m in new.SFE.modules())
    groups = sum(isinstance(m, GroupResBlock) for m in new.modules())
    assert sfe == 8 and groups == 22, (sfe, groups)
    lfcab = [m for m in new.modules() if isinstance(m, LFCABlock)]
    assert len(lfcab) == 6
    keys = list(new.state_dict())
    assert not any(any(k.startswith(m) or ('.' + m) in k for m in (
        'RB11', 'coarse_freq_block', 'middle_freq_block')) for k in keys)
    assert all(any(k.startswith(name + '.') for k in keys) for name in GROUP_NAMES)
    ptrs = []
    for name in GROUP_NAMES:
        for p in getattr(new, name).parameters():
            ptrs.append(p.data_ptr())
    assert len(ptrs) == len(set(ptrs))
    print('param_arithmetic ok')


def test_call_sites():
    torch.manual_seed(1)
    net = _fgrg_net(n_feats=8, blocks='2+2+2+2')
    # Depth 2 at every stage still places each LFCA at the right scale.
    # The default 8/4/2 split is checked on the C=64 model above.
    net.eval()
    calls = {name: [] for name in GROUP_NAMES}
    lfca_runs = []

    def hook(name):
        def _h(module, inputs, output):
            calls[name].append(tuple(output.shape[-2:]))
        return _h

    for name in GROUP_NAMES:
        getattr(net, name).register_forward_hook(hook(name))
    for module in net.modules():
        if isinstance(module, LFCABlock):
            module.register_forward_hook(
                lambda m, i, o: lfca_runs.append(tuple(o.shape[-2:])))
    csfi = {}
    def _keep(slot):
        def _h(module, inputs, output):
            csfi[slot] = output
        return _h

    net.ex12.register_forward_hook(_keep('ex12'))
    net.ex123.register_forward_hook(_keep('ex123'))

    def run(h, w, ref=True, **kw):
        x = torch.randn(2, 3, h, w)
        if not ref:
            return net(x, use_reference=False, **kw)
        return net(
            x,
            S=torch.randn(2, 1, h // 4, w // 4),
            T_lv3=torch.randn(2, 256, max(h // 4, 1), max(w // 4, 1)),
            T_lv2=torch.randn(2, 128, max(h // 2, 1), max(w // 2, 1)),
            T_lv1=torch.randn(2, 64, h, w),
            **kw)

    for name in calls:
        calls[name].clear()
    lfca_runs.clear()
    y = run(160, 160)
    assert y.shape[-2:] == (160, 160)
    assert calls['fgrg11'] == [(40, 40)]
    assert calls['fgrg21'] == [(40, 40)]
    assert calls['fgrg22'] == [(80, 80)]
    assert calls['fgrg31'] == [(40, 40)]
    assert calls['fgrg32'] == [(80, 80)]
    assert calls['fgrg33'] == [(160, 160)]
    assert len(lfca_runs) == 6
    assert (160, 160) in lfca_runs
    assert len(csfi['ex12']) == 2 and len(csfi['ex123']) == 3

    for name in calls:
        calls[name].clear()
    lfca_runs.clear()
    y = run(160, 160, ref=False)
    assert y.shape[-2:] == (160, 160)
    assert all(len(calls[name]) == 1 for name in GROUP_NAMES)
    assert len(lfca_runs) == 6

    for name in calls:
        calls[name].clear()
    y = run(161, 159, stage_mode_lv3='branch_bypass',
            stage_mode_lv2='branch_bypass', stage_mode_lv1='branch_bypass')
    assert y.shape[-2:] == (161, 159)
    assert calls['fgrg33'] == [(164, 160)]
    assert all(len(v) == 1 for v in calls.values())
    print('call_sites ok')


def test_default_depth_scales():
    """Default 8+8+4+2 layout, one 160x160 forward, six independent groups."""
    net = _fgrg_net(n_feats=8)
    assert [net.fgrg11.num_res_blocks, net.fgrg21.num_res_blocks,
            net.fgrg33.num_res_blocks] == [8, 4, 2]
    seen = {}

    def _hook(name):
        def _h(module, inputs, output):
            seen[name] = tuple(output.shape[-2:])
        return _h

    for name in GROUP_NAMES:
        getattr(net, name).register_forward_hook(_hook(name))
    y = net(torch.randn(1, 3, 160, 160), use_reference=False,
            apply_illum=False, apply_ref_illum=False)
    assert y.shape[-2:] == (160, 160)
    assert seen == {
        'fgrg11': (40, 40), 'fgrg21': (40, 40), 'fgrg22': (80, 80),
        'fgrg31': (40, 40), 'fgrg32': (80, 80), 'fgrg33': (160, 160),
    }
    print('default_depth_scales ok')


def _fgrg_args(**kw):
    _patch_lte()
    d = _tiny_args(
        model_variant=MODEL_VARIANT_FGRG,
        restoration_block='fgrg',
        restoration_layout=LAYOUT_FGRG,
        fgrg_inner_block='lfca',
        fgrg_lfca_depth=1,
        fgrg_split='balanced',
        num_res_blocks='1+2+2+2',
        n_feats=16,
        msgrad_w=0.1,
        loss_recipe='l1_msssim_signed_grad2scale_v1',
        experiment_version='v3',
        training_recipe='fgrg_fresh_v1',
        ms_ssim_w=1.0,
        gain_estimator='multiscale_spatial_v1',
        gain_channels='32,64',
        gain_res_blocks='2,2,1',
        gain_attn_heads=4,
        gain_attn_depth=1,
        gain_attn_ffn_expansion=2,
        gain_max_tokens=400,
        gain_downsample='binomial5_stride2',
        gain_readout_scale=4,
        gain_grid_policy='scaled_budget_v1',
        matching_mode='topk_soft',
        match_topk=4,
        match_temperature=0.1,
        match_query_chunk_size=128,
        match_transfer_recompute=True,
        lowpass_kernel='binomial',
        lowpass_kernel_size=5,
    )
    for k, v in kw.items():
        setattr(d, k, v)
    return d


def _enhance(args=None):
    from model.TTSREnhance import TTSREnhance
    args = args or _fgrg_args()
    model = TTSREnhance(args)
    model.eval()
    return model


def _batch(h, w, b=1, ref=True):
    lr = torch.randn(b, 3, h, w)
    if not ref:
        return dict(lr=lr, lrsr=lr, ref=None, refsr=None)
    ref = torch.randn(b, 3, h, w)
    return dict(lr=lr, lrsr=lr, ref=ref, refsr=ref)


def test_enhance_paths():
    torch.manual_seed(2)
    model = _enhance()
    assert model.model_variant == MODEL_VARIANT_FGRG
    assert model.MainNet.model_variant == MODEL_VARIANT_FGRG
    assert not hasattr(model.MainNet, 'RB11')
    assert not hasattr(model.MainNet, 'coarse_freq_block')
    base_box = {}
    residual_box = {}

    def stem_hook(module, inputs, output):
        base_box['base'] = output['base']
        base_box['hw'] = output['orig_hw']

    def tail_hook(module, inputs, output):
        residual_box['rgb'] = output

    model.MainNet.encode_low_stem = _wrap_encode(
        model.MainNet.encode_low_stem, stem_hook)
    model.MainNet.merge_tail.register_forward_hook(tail_hook)

    out = model(**_batch(32, 32), apply_illum=False, apply_ref_illum=False)
    sr = out[0]
    hw = base_box['hw']
    base = base_box['base'][..., :hw[0], :hw[1]]
    rgb = residual_box['rgb'][..., :hw[0], :hw[1]]
    assert torch.allclose(sr, base + rgb, atol=1e-5)

    diag = model(**_batch(32, 30), return_diag=True,
                 apply_illum=False, apply_ref_illum=False,
                 collect_residual_decomp=True)
    assert diag[0].shape[-2:] == (32, 30)
    assert len(diag) == 7
    decomp = model.MainNet.last_residual_decomp
    assert set(decomp) >= {'coarse', 'middle', 'fine', 'base', 'rgb_residual'}
    assert decomp['coarse'].shape[1] == 16

    y = model(**_batch(31, 33, b=2, ref=False), apply_illum=False,
              apply_ref_illum=False)
    assert y[0].shape == (2, 3, 31, 33)

    for mode in ('branch_bypass', 'texture_zero', 'normal'):
        z = model(**_batch(32, 32), stage_mode_lv1=mode,
                  stage_mode_lv2=mode, stage_mode_lv3=mode,
                  apply_illum=False, apply_ref_illum=False)
        assert torch.isfinite(z[0]).all()
    print('enhance_paths ok')


def _wrap_encode(fn, hook):
    def wrapped(x):
        out = fn(x)
        hook(None, (x,), out)
        return out
    return wrapped


def test_loss_and_grads():
    torch.manual_seed(3)
    args = _fgrg_args()
    model = _enhance(args)
    model.train()
    from loss.block_amend_objective import backward_training_loss
    from loss.loss_enhance import get_loss_dict_enhance
    modules = get_loss_dict_enhance(args, logger=None)
    assert 'msgrad_loss' in modules
    batch = _batch(32, 32, ref=True)
    ref = batch['ref'].detach().requires_grad_(True)
    out = model(lr=batch['lr'], lrsr=batch['lrsr'], ref=ref, refsr=batch['refsr'],
                apply_illum=False, apply_ref_illum=False)
    sr = out[0]
    hr = torch.randn_like(sr)
    total, terms, _ = backward_training_loss(
        model, sr, hr, modules, args, 0, 0, 'fgrg')
    assert torch.isfinite(total)
    assert 'msgrad_weighted' in terms
    for name in GROUP_NAMES:
        tail = getattr(model.MainNet, name).tail.weight
        assert tail.grad is not None and torch.isfinite(tail.grad).all()
        assert tail.grad.abs().sum() > 0, name
    for p in model.LTE.parameters():
        assert p.grad is None
    assert ref.grad is not None and torch.isfinite(ref.grad).all()
    assert ref.grad.abs().sum() > 0
    print('loss_and_grads ok')


def test_optimizer_membership():
    from block_amend_main import build_optimizer
    args = _fgrg_args(freeze_stages='stage1')
    model = _enhance(args)
    from trainer import Trainer
    Trainer.freeze_mainnet_stages(model, 'stage1')
    opt, _ = build_optimizer(model, args)
    opt_ids = {id(p) for g in opt.param_groups for p in g['params']}
    for name in GROUP_NAMES:
        group = getattr(model.MainNet, name)
        params = [p for p in group.parameters()]
        if name == 'fgrg11':
            assert all(not p.requires_grad for p in params)
            assert all(id(p) not in opt_ids for p in params)
        else:
            assert all(p.requires_grad for p in params)
            assert all(id(p) in opt_ids for p in params)
            assert len(params) == len({id(p) for p in params})
    for name, buf in model.MainNet.named_buffers():
        if 'lowpass' in name or 'binomial' in name or 'sobel' in name:
            assert id(buf) not in opt_ids
    for p in model.LTE.parameters():
        assert id(p) not in opt_ids
    assert not any('RB11' in n for n, _ in model.named_parameters())
    print('optimizer_membership ok')


def test_tiled():
    from model.tiled_infer import tiled_forward
    torch.manual_seed(4)
    model = _enhance()
    model.eval()

    def direct(batch):
        return model(**batch, apply_illum=False, apply_ref_illum=False)[0]

    def tiled(batch, tile, overlap):
        return tiled_forward(
            model, batch['lr'], batch['lrsr'], batch['ref'], batch['refsr'],
            tile_size=tile, overlap=overlap, apply_illum=False,
            apply_ref_illum=False)

    one = _batch(32, 32)
    model.MainNet.gain_forward_calls = 0
    a = direct(one)
    direct_calls = model.MainNet.gain_forward_calls
    model.MainNet.gain_forward_calls = 0
    b = tiled(one, 64, 16)
    assert direct_calls == 1
    assert model.MainNet.gain_forward_calls == 1
    assert torch.allclose(a, b, atol=1e-5, rtol=1e-5)

    odd = _batch(31, 33, ref=False)
    model.MainNet.gain_forward_calls = 0
    c = direct(odd)
    d = tiled(odd, 64, 0)
    assert c.shape == d.shape == (1, 3, 31, 33)
    assert torch.allclose(c, d, atol=1e-5, rtol=1e-5)
    assert model.MainNet.gain_forward_calls == 2

    multi = _batch(48, 48, ref=False)
    model.MainNet.gain_forward_calls = 0
    e = tiled(multi, 16, 8)
    assert e.shape == (1, 3, 48, 48)
    assert torch.isfinite(e).all()
    assert model.MainNet.gain_forward_calls == 1
    print('tiled ok')


def test_old_layout_unchanged():
    torch.manual_seed(5)
    v1 = _legacy_net('local_affine', n_feats=16, num_res_blocks='1+1+1+1')
    v2 = _legacy_net('multiscale_spatial_v1', n_feats=16, num_res_blocks='1+1+1+1')
    assert v1.model_variant == MODEL_VARIANT
    assert v2.model_variant == MODEL_VARIANT_V2
    for net in (v1, v2):
        keys = list(net.state_dict())
        assert any(k.startswith('RB11.') for k in keys)
        assert any(k.startswith('coarse_freq_block.') for k in keys)
        assert any(k.startswith('middle_freq_block.') for k in keys)
        assert not any(k.startswith('fgrg') for k in keys)
        ident = net.restoration_identity()
        assert 'groups' not in ident
        assert ident['coarse_depth'] == 1 and ident['middle_depth'] == 1
    x = torch.randn(1, 3, 16, 16)
    kwargs = dict(
        S=torch.randn(1, 1, 4, 4),
        T_lv3=torch.randn(1, 256, 4, 4),
        T_lv2=torch.randn(1, 128, 8, 8),
        T_lv1=torch.randn(1, 64, 16, 16),
        apply_illum=False, apply_ref_illum=False)
    y1 = v2(x, **kwargs)
    clone = _legacy_net('multiscale_spatial_v1', n_feats=16, num_res_blocks='1+1+1+1')
    clone.load_state_dict(v2.state_dict(), strict=True)
    y2 = clone(x, **kwargs)
    assert torch.equal(y1, y2)
    cfg_v2 = restoration_config_from_args(SimpleNamespace(
        model_variant=MODEL_VARIANT_V2))
    cfg_f = restoration_config_from_args(SimpleNamespace(
        model_variant=MODEL_VARIANT_FGRG))
    assert cfg_v2['model_variant'] == MODEL_VARIANT_V2
    assert cfg_v2['restoration_block'] == 'lfca'
    assert 'restoration_layout' not in cfg_v2
    assert cfg_f['model_variant'] == MODEL_VARIANT_FGRG
    assert cfg_f['restoration_layout'] == LAYOUT_FGRG
    assert cfg_f == FGRG_DEFAULTS
    _raises(ValueError, lambda: restoration_config_from_args(SimpleNamespace(
        model_variant=MODEL_VARIANT_FGRG, restoration_blocks='2,2')),
        'restoration_blocks')
    _raises(ValueError, lambda: restoration_config_from_args(SimpleNamespace(
        model_variant=MODEL_VARIANT_V2, restoration_layout=LAYOUT_FGRG)))
    _raises(RuntimeError, lambda: clone.load_state_dict(
        _fgrg_net(n_feats=16, blocks='1+2+2+2').state_dict(), strict=True))
    print('old_layout_unchanged ok')


def test_save_restore():
    from block_amend_ckpt import (
        build_checkpoint_pack, capture_rng_state, merge_resume_config,
        refuse_generic_resume_of_v3, restore_rng_state,
    )
    from block_amend_main import build_optimizer
    from model.TTSREnhance import TTSREnhance
    from model.weight_init import load_lte_only

    torch.manual_seed(6)
    args = _fgrg_args()
    model = TTSREnhance(args)
    opt, sched = build_optimizer(model, args)
    x = torch.randn(1, 3, 32, 32)
    sr = model(lr=x, lrsr=x, ref=x, refsr=x, apply_illum=False,
               apply_ref_illum=False)[0]
    sr.sum().backward()
    opt.step()
    sched.step()
    opt.zero_grad(set_to_none=True)
    train_gen = torch.Generator()
    val_gen = torch.Generator()
    train_gen.manual_seed(7)
    val_gen.manual_seed(8)
    rng = capture_rng_state(train_gen, val_gen)
    pack = build_checkpoint_pack(
        model=model, opt=opt, sched=sched, epoch=1, global_step=3,
        best_val_psnr=1.0, best_epoch=1, validation_completed=True,
        args=args, split_identity={'train_hash': 'a', 'val_hash': 'b'},
        init_scope='fresh', init_checkpoint='', run_id='fgrg-test',
        rng_state=rng, metric_protocol='rgb_float_clipped_v1')
    assert pack['model_variant'] == MODEL_VARIANT_FGRG
    assert pack['config']['restoration_layout'] == LAYOUT_FGRG
    assert pack['config']['loss_recipe'] == 'l1_msssim_signed_grad2scale_v1'
    assert pack['config']['experiment_version'] == 'v3'
    assert pack['config']['training_recipe'] == 'fgrg_fresh_v1'
    refuse_generic_resume_of_v3(pack)

    cli = _fgrg_args(mode='resume')
    restored, _ = merge_resume_config(pack['config'], cli, set(), {})
    assert restored.model_variant == MODEL_VARIANT_FGRG
    assert restored.restoration_layout == LAYOUT_FGRG
    model2 = TTSREnhance(restored)
    missing, unexpected = model2.load_state_dict(pack['model_state_dict'], strict=False)
    # LTE_copy is not in the pack. Everything else must match.
    assert not unexpected
    assert all(k.startswith('LTE_copy.') for k in missing), missing
    opt2, sched2 = build_optimizer(model2, restored)
    opt2.load_state_dict(pack['optimizer_state_dict'])
    sched2.load_state_dict(pack['scheduler_state_dict'])
    restore_rng_state(pack['rng'], train_gen, val_gen)
    y1 = model(lr=x, lrsr=x, ref=None, refsr=None, apply_illum=False,
               apply_ref_illum=False)[0]
    y2 = model2(lr=x, lrsr=x, ref=None, refsr=None, apply_illum=False,
                apply_ref_illum=False)[0]
    assert torch.allclose(y1, y2, atol=1e-6)

    # One more step on both sides from the restored optimizer.
    for live, optimizer in ((model, opt), (model2, opt2)):
        live.zero_grad(set_to_none=True)
        out = live(lr=x, lrsr=x, ref=None, refsr=None, apply_illum=False,
                   apply_ref_illum=False)[0]
        out.sum().backward()
        optimizer.step()
    a = model.MainNet.fgrg33.tail.weight.detach()
    b = model2.MainNet.fgrg33.tail.weight.detach()
    assert torch.allclose(a, b, atol=1e-6)

    broken = dict(pack['config'])
    broken.pop('restoration_layout')
    _raises(ValueError, lambda: refuse_incomplete_fgrg(broken), 'restoration_layout')
    _raises(ValueError, lambda: merge_resume_config(broken, cli, set(), {}))

    bad = dict(pack)
    bad['config'] = dict(pack['config'])
    bad['config']['model_variant'] = MODEL_VARIANT_V2
    bad['model_variant'] = MODEL_VARIANT_FGRG
    from block_amend_ckpt import require_model_variant
    _raises(RuntimeError, lambda: require_model_variant(bad, 'bad.pt'),
            'model_variant')

    path = os.path.join(tempfile.mkdtemp(), 'lte.pt')
    torch.save(pack, path)
    before = {k: v.detach().clone() for k, v in model2.MainNet.state_dict().items()}
    # Point LTE at a different tensor, then LTE-only load must restore LTE
    # and leave the trunk alone.
    with torch.no_grad():
        model2.LTE.slice1.weight.add_(1.0)
        model2.MainNet.fgrg11.tail.weight.add_(0.5)
    load_lte_only(model2, path, device='cpu')
    assert torch.equal(
        model2.MainNet.fgrg11.tail.weight,
        before['fgrg11.tail.weight'] + 0.5)
    assert torch.allclose(model2.LTE.slice1.weight, model.LTE.slice1.weight)
    print('save_restore ok')


def test_factories_do_not_relabel():
    net = _fgrg_net(n_feats=8, blocks='2+2+2+2')
    assert net.model_variant == MODEL_VARIANT_FGRG
    assert net.gain_estimator_name == 'multiscale_spatial_v1'
    ident = net.restoration_identity()
    assert ident['lfca_count'] == 6
    assert [g['name'] for g in ident['groups']] == list(GROUP_NAMES)
    assert ident['groups'][-1]['scale'] == 'H'
    assert ident['groups'][0]['n_pre'] == 1
    print('factories_do_not_relabel ok')


if __name__ == '__main__':
    test_param_arithmetic()
    test_call_sites()
    test_default_depth_scales()
    test_enhance_paths()
    test_loss_and_grads()
    test_optimizer_membership()
    test_tiled()
    test_old_layout_unchanged()
    test_save_restore()
    test_factories_do_not_relabel()
    print('test_csfi_fgrg_v3 passed')
