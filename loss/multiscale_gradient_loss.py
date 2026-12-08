"""Multi-scale signed RGB gradient loss for the v3 training recipe.

The module has no trainable parameters. It compares signed Sobel gradients of
the prediction and the GT. It does not reward large gradients, does not apply
TV to the prediction, and does not clip the prediction before the derivative.
"""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


MSGRAD_VERSION = 'signed_rgb_sobel_binomial2_v1'
MSGRAD_EPS = 1e-3
MSGRAD_SCALE_WEIGHTS = (1.0, 0.5)
MSGRAD_BORDER = 3

# Recorded with the checkpoint. The weight itself is not part of this dict.
MSGRAD_RECIPE = {
    'msgrad_version': MSGRAD_VERSION,
    'msgrad_eps': MSGRAD_EPS,
    'msgrad_scale_weights': [1.0, 0.5],
    'msgrad_scale_normalize': True,
    'msgrad_border': MSGRAD_BORDER,
    'msgrad_domain': 'raw_01',
    'msgrad_channels': 'rgb',
    'msgrad_downsample': 'binomial5_then_stride2',
}


def _binom_kernel() -> torch.Tensor:
    k = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0], dtype=torch.float64) / 16.0
    return torch.outer(k, k).to(dtype=torch.float32)


def _sobel_x() -> torch.Tensor:
    return torch.tensor(
        [[-1.0, 0.0, 1.0],
         [-2.0, 0.0, 2.0],
         [-1.0, 0.0, 1.0]], dtype=torch.float32) / 8.0


class MultiScaleSignedGradientLoss(nn.Module):
    """L_msgrad = (L0 + 0.5 * L1) / 1.5 on signed per-channel Sobel residuals.

    ``forward`` returns the unweighted combined loss. The training weight is
    applied once by the caller.
    """

    def __init__(self, eps: float = MSGRAD_EPS, border: int = MSGRAD_BORDER,
                 scale_weights=MSGRAD_SCALE_WEIGHTS, normalize: bool = True):
        super().__init__()
        if isinstance(eps, bool) or not isinstance(eps, (int, float)):
            raise ValueError('msgrad eps must be a positive float, got %r' % (eps,))
        if float(eps) <= 0.0 or not torch.isfinite(torch.tensor(float(eps))):
            raise ValueError('msgrad eps must be positive and finite, got %r' % (eps,))
        if isinstance(border, bool) or not isinstance(border, (int, float)):
            raise ValueError('msgrad border must be an integer >= 1, got %r' % (border,))
        if int(border) != border or int(border) < 1:
            raise ValueError('msgrad border must be an integer >= 1, got %r' % (border,))
        weights = [float(w) for w in scale_weights]
        if len(weights) != 2:
            raise ValueError(
                'msgrad uses exactly two scales, got %d weights' % len(weights))
        if any(w < 0.0 or not torch.isfinite(torch.tensor(w)) for w in weights):
            raise ValueError('msgrad scale weights must be finite and >= 0, got %s' % weights)
        if abs(sum(weights)) <= 0.0:
            raise ValueError('msgrad scale weights sum to 0')
        if not normalize:
            raise ValueError('msgrad_scale_normalize must be True')
        self.eps = float(eps)
        self.border = int(border)
        self.scale_weights = (weights[0], weights[1])
        self.normalize = True
        # Buffers follow .to(device/dtype). They are not parameters.
        self.register_buffer('sobel_x', _sobel_x(), persistent=False)
        self.register_buffer('sobel_y', _sobel_x().t().contiguous(), persistent=False)
        self.register_buffer('binomial', _binom_kernel(), persistent=False)

    def forward(self, sr_neg11: torch.Tensor, gt_neg11: torch.Tensor) -> torch.Tensor:
        return self.forward_parts(sr_neg11, gt_neg11)['combined']

    def forward_parts(self, sr_neg11: torch.Tensor,
                      gt_neg11: torch.Tensor) -> Dict[str, torch.Tensor]:
        self._check_pair(sr_neg11, gt_neg11)
        # Raw [0, 1] coordinate. Do not clip: out-of-range edges must keep a gradient.
        pred = (sr_neg11 + 1.0) * 0.5
        gt = (gt_neg11 + 1.0) * 0.5
        level0 = self._level(pred, gt, scale=0)
        level1 = self._level(self._downsample(pred), self._downsample(gt), scale=1)
        w0, w1 = self.scale_weights
        denom = (w0 + w1) if self.normalize else 1.0
        combined = (w0 * level0 + w1 * level1) / denom
        return {'s0': level0, 's1': level1, 'combined': combined}

    def _check_pair(self, sr: torch.Tensor, gt: torch.Tensor) -> None:
        if sr.ndim != 4 or gt.ndim != 4:
            raise ValueError(
                'msgrad expects NCHW tensors, got sr=%s gt=%s' % (tuple(sr.shape), tuple(gt.shape)))
        if tuple(sr.shape) != tuple(gt.shape):
            raise ValueError(
                'msgrad sr/GT shape mismatch: %s vs %s' % (tuple(sr.shape), tuple(gt.shape)))
        if sr.shape[1] != 3:
            raise ValueError('msgrad expects RGB (C=3), got C=%d' % sr.shape[1])
        if sr.numel() == 0 or gt.numel() == 0:
            raise ValueError('msgrad received an empty tensor')

    def _depthwise(self, x: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
        channels = int(x.shape[1])
        k = int(kernel.shape[-1])
        pad = k // 2
        if x.shape[-2] <= pad or x.shape[-1] <= pad:
            raise RuntimeError(
                'msgrad cannot reflect-pad a %dx%d map with pad=%d'
                % (int(x.shape[-2]), int(x.shape[-1]), pad))
        weight = kernel.to(dtype=x.dtype, device=x.device).view(1, 1, k, k).repeat(
            channels, 1, 1, 1)
        padded = F.pad(x, (pad, pad, pad, pad), mode='reflect')
        return F.conv2d(padded, weight, stride=1, padding=0, groups=channels)

    def _downsample(self, x: torch.Tensor) -> torch.Tensor:
        # Full-resolution binomial low-pass, then the fixed even grid. Not avg-pool.
        blurred = self._depthwise(x, self.binomial)
        down = blurred[..., ::2, ::2]
        if down.shape[-2] < 1 or down.shape[-1] < 1:
            raise RuntimeError(
                'msgrad stride-2 grid is empty for input %dx%d'
                % (int(x.shape[-2]), int(x.shape[-1])))
        return down

    def _sobel(self, x: torch.Tensor):
        return self._depthwise(x, self.sobel_x), self._depthwise(x, self.sobel_y)

    def _valid(self, gx: torch.Tensor, gy: torch.Tensor, scale: int):
        border = self.border
        height, width = int(gx.shape[-2]), int(gx.shape[-1])
        if height <= 2 * border or width <= 2 * border:
            raise RuntimeError(
                'msgrad scale %d has no valid pixels after excluding %d px on '
                'each side (gradient map is %dx%d). Refusing to drop the scale, '
                'change its weight, or return 0.'
                % (scale, border, height, width))
        return gx[..., border:-border, border:-border], gy[..., border:-border, border:-border]

    def _rho(self, residual: torch.Tensor) -> torch.Tensor:
        eps = residual.new_tensor(self.eps)
        return torch.sqrt(residual * residual + eps * eps) - eps

    def _level(self, pred: torch.Tensor, gt: torch.Tensor, scale: int) -> torch.Tensor:
        px, py = self._sobel(pred)
        gx, gy = self._sobel(gt)
        ex, ey = self._valid(px - gx, py - gy, scale)
        # Mean over batch, RGB, and the valid spatial locations. Not a sum.
        return 0.5 * (self._rho(ex).mean() + self._rho(ey).mean())


def _recipe_matches(key, got, expected) -> bool:
    if key == 'msgrad_scale_weights':
        return [float(v) for v in got] == [float(v) for v in expected]
    if isinstance(expected, float):
        return abs(float(got) - float(expected)) == 0.0
    if isinstance(expected, bool):
        return bool(got) is bool(expected)
    return got == expected


def _recipe_json(expected):
    if isinstance(expected, (list, tuple)):
        return [float(v) if isinstance(v, (int, float)) else v for v in expected]
    return expected


def bind_msgrad_recipe(args, recorded=None) -> str:
    """Put the fixed gradient recipe on ``args``.

    A checkpoint field that disagrees with the fixed definition is refused.
    Fields the checkpoint never stored are filled from that definition and
    marked as resolved, not as values that were already in the file.
    """
    recorded = recorded if isinstance(recorded, dict) else None
    for key, expected in MSGRAD_RECIPE.items():
        if recorded is not None and key in recorded and recorded[key] not in (None, ''):
            if not _recipe_matches(key, recorded[key], expected):
                raise RuntimeError(
                    'checkpoint %s=%r does not match the fixed gradient recipe %r'
                    % (key, recorded[key], expected))
        else:
            current = getattr(args, key, None)
            if current not in (None, ''):
                if not _recipe_matches(key, current, expected):
                    raise RuntimeError(
                        'msgrad config %s=%r does not match the fixed recipe %r'
                        % (key, current, expected))
        setattr(args, key, _recipe_json(expected))
    if recorded is None:
        source = 'fixed_recipe_v1'
    elif any(key not in recorded or recorded.get(key) in (None, '')
             for key in MSGRAD_RECIPE):
        source = 'resolved_from_historical_fixed_recipe'
    else:
        source = 'checkpoint'
    args.msgrad_recipe_source = source
    return source


def assert_recipe(args) -> None:
    """Reject a config that disagrees with the fixed v3 gradient definition.

    Missing fields mean "use the fixed definition". A present field with a
    different value is an error. This round does not search these values.
    """
    for key, expected in MSGRAD_RECIPE.items():
        if not hasattr(args, key):
            continue
        got = getattr(args, key)
        if got is None or got == '':
            continue
        if key == 'msgrad_scale_weights':
            got_list = [float(v) for v in got]
            if got_list != [float(v) for v in expected]:
                raise RuntimeError(
                    'msgrad config %s=%r does not match the fixed recipe %r'
                    % (key, got, expected))
            continue
        if isinstance(expected, float):
            if abs(float(got) - float(expected)) > 0.0:
                raise RuntimeError(
                    'msgrad config %s=%r does not match the fixed recipe %r'
                    % (key, got, expected))
            continue
        if got != expected:
            raise RuntimeError(
                'msgrad config %s=%r does not match the fixed recipe %r'
                % (key, got, expected))
