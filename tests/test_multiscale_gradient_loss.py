"""Math checks for MultiScaleSignedGradientLoss. CPU only, no VGG."""
from __future__ import annotations

import os
import sys

import torch
import torch.nn.functional as F

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)

from loss.multiscale_gradient_loss import (  # noqa: E402
    MSGRAD_EPS, MultiScaleSignedGradientLoss,
)


def _raises(exc, fn, contains=None):
    try:
        fn()
    except exc as e:
        if contains is not None and contains not in str(e):
            raise AssertionError('%r not in %s' % (contains, e))
        return e
    raise AssertionError('expected %s' % exc.__name__)


def _kernels(dtype, device):
    sx = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        dtype=dtype, device=device) / 8.0
    k = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0], dtype=dtype, device=device) / 16.0
    return sx, sx.t().contiguous(), torch.outer(k, k)


def _dw(x, kernel):
    c = x.shape[1]
    k = kernel.shape[-1]
    pad = k // 2
    weight = kernel.view(1, 1, k, k).repeat(c, 1, 1, 1)
    return F.conv2d(F.pad(x, (pad, pad, pad, pad), mode='reflect'), weight, groups=c)


def _reference(sr, gt, eps=MSGRAD_EPS, border=3):
    """Independent formula. Does not call the module."""
    pred = (sr + 1.0) * 0.5
    gt01 = (gt + 1.0) * 0.5
    sx, sy, binomial = _kernels(sr.dtype, sr.device)

    def rho(z):
        return torch.sqrt(z * z + eps * eps) - eps

    def level(a, b):
        ex = _dw(a, sx) - _dw(b, sx)
        ey = _dw(a, sy) - _dw(b, sy)
        ex = ex[..., border:-border, border:-border]
        ey = ey[..., border:-border, border:-border]
        return 0.5 * (rho(ex).mean() + rho(ey).mean())

    down_p = _dw(pred, binomial)[..., ::2, ::2]
    down_g = _dw(gt01, binomial)[..., ::2, ::2]
    s0 = level(pred, gt01)
    s1 = level(down_p, down_g)
    return {'s0': s0, 's1': s1, 'combined': (s0 + 0.5 * s1) / 1.5}


def test_kernels_and_reference():
    mod = MultiScaleSignedGradientLoss()
    sx, sy, binomial = _kernels(torch.float32, torch.device('cpu'))
    assert list(mod.parameters()) == []
    assert not mod.sobel_x.requires_grad
    assert torch.allclose(mod.sobel_x, sx)
    assert torch.allclose(mod.sobel_y, sy)
    assert torch.allclose(mod.binomial, binomial, atol=1e-7)
    assert abs(float(mod.binomial.sum()) - 1.0) < 1e-6
    # Depthwise: a change in channel 0 does not move channel 1.
    impulse = torch.zeros(1, 3, 15, 17)
    impulse[0, 0, 7, 8] = 1.0
    blurred = mod._depthwise(impulse, mod.binomial)
    assert float(blurred[0, 1].abs().max()) == 0.0
    assert float(blurred[0, 2].abs().max()) == 0.0
    torch.manual_seed(4)
    sr = torch.randn(2, 3, 17, 19)
    gt = torch.randn(2, 3, 17, 19)
    parts = mod.forward_parts(sr, gt)
    ref = _reference(sr, gt)
    for key in ('s0', 's1', 'combined'):
        assert torch.allclose(parts[key], ref[key], atol=1e-6, rtol=1e-5), key
    # Odd, non-square, and a normal even size.
    for shape in [(1, 3, 16, 16), (2, 3, 21, 15), (1, 3, 15, 20)]:
        a = torch.randn(*shape)
        b = torch.randn(*shape)
        got = mod.forward_parts(a, b)
        exp = _reference(a, b)
        assert torch.allclose(got['combined'], exp['combined'], atol=1e-6, rtol=1e-5)
    print('kernels and reference ok')


def test_identities():
    mod = MultiScaleSignedGradientLoss().double()
    torch.manual_seed(1)
    gt = torch.randn(2, 3, 20, 18, dtype=torch.float64)
    pred = gt.detach().clone().requires_grad_(True)
    loss = mod(pred, gt)
    assert float(loss) < 1e-10
    loss.backward()
    assert float(pred.grad.abs().max()) < 1e-8

    # A constant RGB bias has no gradient. L1 still sees it.
    biased = (gt + 0.25).detach().requires_grad_(True)
    gloss = mod(biased, gt)
    assert float(gloss) < 1e-8
    gloss.backward()
    assert float(biased.grad.abs().max()) < 1e-7
    l1 = torch.nn.functional.l1_loss(biased, gt)
    assert float(l1) > 0.2

    # Opposite edges are not a match just because the magnitude matches.
    step = torch.zeros(1, 3, 24, 24, dtype=torch.float64)
    step[..., :, 12:] = 0.8
    flipped = -step
    assert float(mod(step, step)) < 1e-10
    assert float(mod(flipped, step)) > 1e-3

    # A blurred edge against the sharp GT is not zero.
    sx, _sy, binomial = _kernels(torch.float64, torch.device('cpu'))
    sharp = step
    blur = _dw((sharp + 1) * 0.5, binomial)
    blur = blur * 2 - 1
    assert float(mod(blur, sharp)) > 1e-4

    # Noise on a flat GT increases the loss.
    flat = torch.full((1, 3, 20, 18), 0.2, dtype=torch.float64)
    noise = flat + 0.05 * torch.randn_like(flat)
    assert float(mod(noise, flat)) > float(mod(flat, flat)) + 1e-4

    # An R-up / G-down step can cancel in Y' and still be a per-channel error.
    rgb = torch.zeros(1, 3, 24, 24, dtype=torch.float64)
    rgb[:, 0, :, 12:] = 0.4
    rgb[:, 1, :, 12:] = -0.4 * 0.299 / 0.587
    y = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
    assert float((y[..., :, 12:] - y[..., :, :12]).abs().mean()) < 1e-6
    assert float(mod(rgb, torch.zeros_like(rgb))) > 1e-3

    # Duplicating the batch does not change the mean.
    one = mod(gt[:1], gt[:1])
    three = mod(gt[:1].repeat(3, 1, 1, 1), gt[:1].repeat(3, 1, 1, 1))
    assert torch.allclose(one, three, atol=1e-10)
    print('identities ok')


def test_out_of_range_still_has_grad():
    mod = MultiScaleSignedGradientLoss()
    gt = torch.zeros(1, 3, 16, 16)
    wave = torch.linspace(-0.2, 0.2, 16).view(1, 1, 1, 16).expand(1, 3, 16, 16)
    # (pred+1)/2 is entirely above 1, so a clip would erase the wave.
    pred = (1.5 + wave).clone().requires_grad_(True)
    raw01 = (pred.detach() + 1) * 0.5
    assert float(raw01.min()) > 1.0
    loss = mod(pred, gt)
    loss.backward()
    assert float(pred.grad.abs().sum()) > 0
    clipped = (raw01.clamp(0, 1) * 2 - 1).requires_grad_(True)
    cl = mod(clipped, gt)
    cl.backward()
    # The clipped field is constant, so the gradient loss has nothing to fit.
    assert float(clipped.grad.abs().sum()) < 1e-6
    print('out of range grad ok', float(loss), float(pred.grad.abs().sum()))


def test_errors_and_gradcheck():
    mod = MultiScaleSignedGradientLoss()
    _raises(ValueError, lambda: mod(torch.randn(1, 1, 16, 16), torch.randn(1, 1, 16, 16)), 'RGB')
    _raises(ValueError, lambda: mod(torch.randn(1, 3, 16, 16), torch.randn(1, 3, 16, 18)), 'mismatch')
    _raises(ValueError, lambda: mod(torch.randn(3, 16, 16), torch.randn(3, 16, 16)))
    _raises(RuntimeError, lambda: mod(torch.randn(1, 3, 8, 8), torch.randn(1, 3, 8, 8)), 'no valid')
    _raises(RuntimeError, lambda: mod(torch.randn(1, 3, 12, 7), torch.randn(1, 3, 12, 7)), 'no valid')
    _raises(ValueError, lambda: MultiScaleSignedGradientLoss(eps=0))
    _raises(ValueError, lambda: MultiScaleSignedGradientLoss(eps=-1e-3))
    _raises(ValueError, lambda: MultiScaleSignedGradientLoss(border=0))
    _raises(ValueError, lambda: MultiScaleSignedGradientLoss(scale_weights=(1.0,)))
    _raises(ValueError, lambda: MultiScaleSignedGradientLoss(normalize=False), 'normalize')

    loss_fn = MultiScaleSignedGradientLoss().double()
    sr = torch.randn(1, 3, 16, 18, dtype=torch.float64, requires_grad=True)
    gt = torch.randn(1, 3, 16, 18, dtype=torch.float64)
    assert torch.autograd.gradcheck(
        lambda p: loss_fn(p, gt), (sr,), eps=1e-6, atol=1e-5, rtol=1e-4)
    print('errors and gradcheck ok')


if __name__ == '__main__':
    print('Python', sys.version.split()[0], 'PyTorch', torch.__version__)
    test_kernels_and_reference()
    test_identities()
    test_out_of_range_still_has_grad()
    test_errors_and_gradcheck()
    print('multiscale gradient loss tests passed')
