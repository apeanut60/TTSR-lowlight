"""One real-LTE forward and backward of the late-level candidate.

Not a training run and not a quality claim. Skips when CUDA or the cached
VGG19 file is unavailable, and when the GPU already holds a large allocation.
"""
from __future__ import annotations

import os
import sys

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)

os.environ.setdefault('TORCH_HOME', '/root/data/cache/torch')


def main():
    vgg = os.path.join(
        os.environ['TORCH_HOME'], 'hub/checkpoints/vgg19-dcbb9e9d.pth')
    if not torch.cuda.is_available():
        print('GPU_SMOKE status=not_run reason=no_cuda')
        return 0
    if not os.path.isfile(vgg):
        print('GPU_SMOKE status=not_run reason=vgg_cache_missing path=%s' % vgg)
        return 0
    used = torch.cuda.memory_allocated()
    if used > 500 * 1024 * 1024:
        print('GPU_SMOKE status=not_run reason=gpu_busy allocated=%d' % used)
        return 0

    from types import SimpleNamespace
    from block_amend_main import build_optimizer
    from loss.block_amend_objective import backward_training_loss
    from loss.loss_enhance import get_loss_dict_enhance
    from loss.multiscale_gradient_loss import bind_msgrad_recipe
    from model.TTSREnhance import TTSREnhance
    from model.restoration_config import LATECOND_DEFAULTS

    args = SimpleNamespace(**LATECOND_DEFAULTS)
    extra = dict(
        backbone='csfi_unet', num_res_blocks='8+8+4+2', n_feats=64,
        res_scale=1.0, enable_lightup=True, use_global_illum=False,
        use_ref_illum=False, ref_correction=True, ref_correction_feats=16,
        ref_illum_pool=8, freeze_lte=True, freeze_stages='',
        query_illum_align=False, query_illum_alpha=0.0, query_hist_beta=0.0,
        query_gamma_min=0.3, query_gamma_max=1.0, query_hist_bins=256,
        texture_fusion=False, texture_fusion_lambda=0.0,
        texture_fusion_s_source='a0', gate_mode=None, gate_shift='',
        gate_smooth_kernel=31, collect_gate_stats=False,
        collect_residual_decomp=False, disable_T_lv3=False,
        disable_T_lv2=False, disable_T_lv1=False,
        stage_mode_lv3='normal', stage_mode_lv2='normal', stage_mode_lv1='normal',
        tile_size=256, tile_overlap=96, beta1=0.9, beta2=0.999, eps=1e-8,
        rec_loss_type='l1', rec_w=1.0, ms_ssim_w=1.0, per_w=0.0, tpl_w=0.0,
        adv_w=0.0, illum_smooth_w=0.0, color_w=0.0, exposure_w=0.0,
        illum_match_w=0.0, ref_correct_w=0.0, enhance_mode=True,
        ref_degrade=False, lr_rate=1e-4, lr_rate_lte=1e-5, decay=50, gamma=0.5,
        batch_size=4, train_crop_size=160, seed=42, msgrad_w=0.1,
        loss_recipe='l1_msssim_signed_grad2scale_v1', cpu=False, num_gpu=1,
    )
    for key, value in extra.items():
        setattr(args, key, value)
    bind_msgrad_recipe(args)

    device = torch.device('cuda')
    model = TTSREnhance(args).to(device)
    model.train()
    opt, _ = build_optimizer(model, args)
    opt_ids = {id(p) for g in opt.param_groups for p in g['params']}
    affine = []
    for name in ('fgrg31', 'fgrg32', 'fgrg33'):
        conv = getattr(model.MainNet, name).gain_affine
        affine.extend(list(conv.parameters()))
    n_affine = sum(p.numel() for p in affine)
    assert n_affine == 12672, n_affine
    assert all(id(p) in opt_ids for p in affine)
    assert len(affine) == len({id(p) for p in affine})
    assert model.SearchTransfer.match_topk == 4
    assert float(args.msgrad_w) == 0.1
    for name in ('fgrg11', 'fgrg21', 'fgrg22'):
        assert getattr(model.MainNet, name).gain_affine is None

    modules = get_loss_dict_enhance(args, logger=None)
    lr = torch.randn(4, 3, 160, 160, device=device)
    ref = torch.randn(4, 3, 160, 160, device=device)
    hr = torch.randn(4, 3, 160, 160, device=device)
    torch.cuda.reset_peak_memory_stats()
    try:
        sr = model(lr=lr, lrsr=lr, ref=ref, refsr=ref)[0]
        loss, terms, _ = backward_training_loss(
            model, sr, hr, modules, args, 0, 0, 'latecond-gpu')
        opt.step()
    except RuntimeError as exc:
        print('GPU_SMOKE status=oom where=forward_or_backward '
              'batch=4 crop=160 error=%s' % exc)
        return 1
    finite_grad = all(torch.isfinite(p.grad).all() for p in affine)
    moved = float(model.MainNet.fgrg33.gain_affine.weight.detach().abs().sum()) > 0
    finite = bool(torch.isfinite(loss).all() and torch.isfinite(sr).all()
                  and finite_grad and moved)
    print('GPU_SMOKE status=ok real_vgg=yes batch=4 crop=160 '
          'affine_params=%d finite=%s moved=%s '
          'max_memory_allocated=%d loss=%.6f msgrad_weighted=%.6f' % (
              n_affine, finite, moved,
              torch.cuda.max_memory_allocated(),
              float(loss.detach()),
              float(terms['msgrad_weighted'].detach())))
    return 0 if finite else 1


if __name__ == '__main__':
    sys.exit(main())
