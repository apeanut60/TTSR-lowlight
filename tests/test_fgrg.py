"""FGRG formula, order, residual, and illegal-depth checks."""
from __future__ import annotations

import os
import sys

import torch
import torch.nn as nn

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)

from model.CSFIUNet import ResBlock as TrunkResBlock
from model.frequency_mixer import LFCABlock
from model.restoration_groups import FrequencyGuidedResidualGroup, ResBlock


def _explicit(x, group):
    """Same weights, without calling group.forward."""
    z = x
    for block in group.pre_rbs:
        z = block(z)
    z = group.lfca(z)
    for block in group.post_rbs:
        z = block(z)
    return x + group.tail(z)


def _raises(exc, fn):
    try:
        fn()
    except exc:
        return
    raise AssertionError('expected %s' % exc.__name__)


def test_resblock_matches_trunk():
    a = TrunkResBlock(8, res_scale=1.0)
    b = ResBlock(8, res_scale=1.0)
    b.load_state_dict(a.state_dict())
    x = torch.randn(2, 8, 9, 7)
    y_a = a(x)
    y_b = b(x)
    assert torch.allclose(y_a, y_b)
    assert y_a.shape == x.shape
    print('resblock_matches_trunk ok')


def test_formula_n():
    torch.manual_seed(0)
    for n in (2, 4, 8):
        group = FrequencyGuidedResidualGroup(8, n, res_scale=1.0, lfca_heads=1)
        assert len(group.pre_rbs) == n // 2
        assert len(group.post_rbs) == n // 2
        assert len(group.lfca.blocks) == 1
        assert isinstance(group.lfca.blocks[0], LFCABlock)
        assert group.tail.kernel_size == (3, 3)
        assert group.tail.weight.abs().sum() > 0
        x = torch.randn(2, 8, 12, 10, requires_grad=True)
        y_ref = _explicit(x, group)
        grads = {}
        y_ref.sum().backward()
        for name, param in group.named_parameters():
            grads[name] = param.grad.detach().clone()
        x_grad = x.grad.detach().clone()
        group.zero_grad(set_to_none=True)
        x2 = x.detach().requires_grad_(True)
        y = group(x2)
        assert y.shape == x2.shape
        assert torch.allclose(y, y_ref.detach(), atol=1e-6, rtol=1e-5)
        y.sum().backward()
        for name, param in group.named_parameters():
            assert torch.allclose(param.grad, grads[name], atol=1e-6, rtol=1e-5), name
        assert torch.allclose(x2.grad, x_grad, atol=1e-6, rtol=1e-5)
        # Test-only zero tail. The production module is left unchanged.
        clone = FrequencyGuidedResidualGroup(8, n)
        clone.load_state_dict(group.state_dict())
        nn.init.zeros_(clone.tail.weight)
        nn.init.zeros_(clone.tail.bias)
        z = torch.randn(1, 8, 6, 5)
        assert torch.equal(clone(z), z)
        assert group.tail.weight.abs().sum() > 0
    print('formula_n ok')


def test_illegal():
    _raises(ValueError, lambda: FrequencyGuidedResidualGroup(8, 1))
    _raises(ValueError, lambda: FrequencyGuidedResidualGroup(8, 3))
    _raises(ValueError, lambda: FrequencyGuidedResidualGroup(8, 0))
    _raises(ValueError, lambda: FrequencyGuidedResidualGroup(8, 2, lfca_heads=0))
    _raises(ValueError, lambda: FrequencyGuidedResidualGroup(8, 2, lfca_heads=3))
    _raises(ValueError, lambda: FrequencyGuidedResidualGroup(8, 2, lfca_depth=2))
    print('illegal ok')


def test_finite_shapes():
    group = FrequencyGuidedResidualGroup(4, 2)
    for hw in ((8, 8), (5, 7), (9, 4), (6, 11)):
        x = torch.randn(2, 4, hw[0], hw[1], requires_grad=True)
        y = group(x)
        assert y.shape == x.shape
        y.sum().backward()
        assert torch.isfinite(y).all()
        assert torch.isfinite(x.grad).all()
        group.zero_grad(set_to_none=True)
    print('finite_shapes ok')


if __name__ == '__main__':
    test_resblock_matches_trunk()
    test_formula_n()
    test_illegal()
    test_finite_shapes()
    print('test_fgrg passed')
