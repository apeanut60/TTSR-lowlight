"""Shared training objective for block-amend.

Old objective, unchanged::

    L_old = rec_w * L1(sr, gt) + ms_ssim_w * MSSSIM(sr, gt)

Both terms stay in the native [-1, 1] tensors. MS-SSIM keeps its own internal
mapping. The v3 term is added at most once::

    L_total = L_old + msgrad_w * L_msgrad

``msgrad_w == 0`` does not put the new term on the optimization graph.
A detached copy can still be logged. The 0.1 diagnostic gradient is computed
with ``autograd.grad`` and does not write ``parameter.grad`` or step the
optimizer.
"""
from __future__ import annotations

from typing import Dict, Optional

import torch

from block_amend_ckpt import check_grad_finite


def _as_float_weight(value) -> float:
    if value is None:
        return 0.0
    return float(value)


def compute_training_loss(
    sr,
    hr,
    modules: Dict,
    args,
    *,
    metric_msgrad=None,
    probe_sr_grads: bool = False,
):
    """Return ``(total, terms, probe)``.

    ``terms`` values are detached scalars (0-dim tensors). ``total`` is the
    tensor that must be backwarded. ``probe`` is present only when requested.
    """
    if 'rec_loss' not in modules:
        raise RuntimeError('training objective requires rec_loss')
    l1 = modules['rec_loss'](sr, hr)
    rec_w = _as_float_weight(getattr(args, 'rec_w', 1.0))
    total = rec_w * l1
    terms = {
        'l1_raw': l1.detach(),
        'l1_weighted': (rec_w * l1).detach(),
    }
    ms_w = _as_float_weight(getattr(args, 'ms_ssim_w', 0.0))
    if 'ms_ssim_loss' in modules and ms_w > 0.0:
        ms = modules['ms_ssim_loss'](sr, hr)
        total = total + ms_w * ms
        terms['ms_ssim_raw'] = ms.detach()
        terms['ms_ssim_weighted'] = (ms_w * ms).detach()
    else:
        terms['ms_ssim_raw'] = sr.detach().new_zeros(())
        terms['ms_ssim_weighted'] = sr.detach().new_zeros(())

    grad_w = _as_float_weight(getattr(args, 'msgrad_w', 0.0))
    if grad_w < 0.0:
        raise RuntimeError('msgrad_w must be >= 0, got %r' % grad_w)
    module = modules.get('msgrad_loss', metric_msgrad)
    parts_live = None
    if grad_w > 0.0:
        if module is None:
            raise RuntimeError('msgrad_w=%s but no msgrad module is available' % grad_w)
        if 'msgrad_loss' in modules and metric_msgrad is not None and metric_msgrad is not modules['msgrad_loss']:
            raise RuntimeError('two different msgrad modules were passed; refusing to apply the weight twice')
        parts_live = module.forward_parts(sr, hr)
        # The module returns the unweighted combination. Multiply once, here.
        weighted = grad_w * parts_live['combined']
        total = total + weighted
        terms['msgrad_s0_raw'] = parts_live['s0'].detach()
        terms['msgrad_s1_raw'] = parts_live['s1'].detach()
        terms['msgrad_combined_raw'] = parts_live['combined'].detach()
        terms['msgrad_weighted'] = weighted.detach()
        terms['msgrad_raw_computed'] = True
    else:
        zero = sr.detach().new_zeros(())
        terms['msgrad_weighted'] = zero
        if module is not None:
            with torch.no_grad():
                parked = module.forward_parts(sr.detach(), hr)
            terms['msgrad_s0_raw'] = parked['s0'].detach()
            terms['msgrad_s1_raw'] = parked['s1'].detach()
            terms['msgrad_combined_raw'] = parked['combined'].detach()
            terms['msgrad_raw_computed'] = True
        else:
            # Not a measured zero. The training graph does not evaluate them.
            terms['msgrad_s0_raw'] = None
            terms['msgrad_s1_raw'] = None
            terms['msgrad_combined_raw'] = None
            terms['msgrad_raw_computed'] = False

    terms['total_loss'] = total.detach()
    probe = None
    if probe_sr_grads:
        if not sr.requires_grad:
            raise RuntimeError('sr gradient probe requires sr.requires_grad')
        # dL_old/dsr from the graph that is actually being optimized, and
        # d(0.1*L_msgrad)/dsr as a magnitude diagnostic. The 0.1 factor here
        # is the recorded candidate, not a second training multiplier.
        old = total
        if grad_w > 0.0:
            old = total - grad_w * parts_live['combined']
        g_old = torch.autograd.grad(old, sr, retain_graph=True)[0]
        if grad_w > 0.0:
            g_ms = torch.autograd.grad(
                grad_w * parts_live['combined'], sr, retain_graph=True)[0]
        else:
            if module is None:
                raise RuntimeError('sr gradient probe needs an msgrad module')
            live = module.forward_parts(sr, hr)['combined']
            g_ms = torch.autograd.grad(0.1 * live, sr, retain_graph=False)[0]
        probe = {
            'l_old_grad_norm': float(g_old.detach().norm()),
            'msgrad_0p1_grad_norm': float(g_ms.detach().norm()),
            'optimized_msgrad_w': grad_w,
        }
    return total, terms, probe


def backward_training_loss(
    model,
    sr,
    hr,
    modules,
    args,
    epoch,
    step,
    sample_id,
    *,
    metric_msgrad=None,
    probe_sr_grads: bool = False,
):
    """Backward the shared objective. Does not call ``optimizer.step``."""
    loss, terms, probe = compute_training_loss(
        sr, hr, modules, args,
        metric_msgrad=metric_msgrad, probe_sr_grads=probe_sr_grads)
    finite_loss = torch.isfinite(loss).all()
    finite_sr = torch.isfinite(sr).all()
    if (not finite_loss) or (not finite_sr):
        raise RuntimeError(
            'Non-finite loss/output epoch=%s step=%s id=%s loss=%s'
            % (epoch, step, sample_id, loss.detach()))
    loss.backward()
    check_grad_finite(model, epoch, step, sample_id, loss, sr)
    return loss, terms, probe


def term_floats(terms: Dict) -> Dict[str, float]:
    out = {}
    for key, value in terms.items():
        if torch.is_tensor(value):
            out[key] = float(value.detach())
        else:
            out[key] = float(value)
    return out
