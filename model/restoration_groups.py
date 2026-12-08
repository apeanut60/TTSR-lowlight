"""Frequency-Guided Residual Group for the block-amend restoration trunk.

One group is

    G_n(F) = F + Tail(PostRBs(LFCA(PreRBs(F))))

with n even, n/2 residual blocks before the single LFCA and n/2 after it.
The residual block matches ``CSFIUNet.ResBlock`` (two 3x3 convolutions, ReLU,
``res_scale``). It lives here so this module does not import ``CSFIUNet``.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from model.frequency_mixer import LFCA


def conv3x3(in_ch, out_ch):
    return nn.Conv2d(in_ch, out_ch, 3, stride=1, padding=1, bias=True)


class ResBlock(nn.Module):
    """Same computation as ``model.CSFIUNet.ResBlock``."""

    def __init__(self, channels, res_scale=1.):
        super().__init__()
        self.res_scale = res_scale
        self.conv1 = conv3x3(channels, channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(channels, channels)

    def forward(self, x):
        return x + self.res_scale * self.conv2(self.relu(self.conv1(x)))


class FrequencyGuidedResidualGroup(nn.Module):
    """pre RBs → one LFCA → post RBs → 3x3 tail → add the group input."""

    def __init__(
        self,
        channels,
        num_res_blocks,
        res_scale=1.,
        lfca_heads=1,
        lfca_ffn_expansion=4,
        lfca_depth=1,
    ):
        super().__init__()
        channels = int(channels)
        num_res_blocks = int(num_res_blocks)
        lfca_heads = int(lfca_heads)
        lfca_ffn_expansion = int(lfca_ffn_expansion)
        lfca_depth = int(lfca_depth)
        if num_res_blocks < 2 or num_res_blocks % 2 != 0:
            raise ValueError(
                'FGRG num_res_blocks must be a positive even integer >= 2, '
                'got %r' % (num_res_blocks,))
        if lfca_depth != 1:
            raise ValueError(
                'FGRG lfca_depth is fixed at 1 this round, got %r' % (
                    lfca_depth,))
        if lfca_heads < 1 or channels % lfca_heads:
            raise ValueError(
                'channels=%d must be divisible by lfca_heads=%d'
                % (channels, lfca_heads))
        if lfca_ffn_expansion < 1:
            raise ValueError(
                'lfca_ffn_expansion must be >= 1, got %r' % (
                    lfca_ffn_expansion,))
        self.channels = channels
        self.num_res_blocks = num_res_blocks
        self.n_pre = num_res_blocks // 2
        self.n_post = num_res_blocks // 2
        self.res_scale = res_scale
        self.lfca_heads = lfca_heads
        self.lfca_ffn_expansion = lfca_ffn_expansion
        self.lfca_depth = lfca_depth
        self.pre_rbs = nn.ModuleList([
            ResBlock(channels, res_scale) for _ in range(self.n_pre)])
        self.lfca = LFCA(
            channels, num_blocks=lfca_depth, heads=lfca_heads,
            ffn_expansion=lfca_ffn_expansion)
        self.post_rbs = nn.ModuleList([
            ResBlock(channels, res_scale) for _ in range(self.n_post)])
        self.tail = conv3x3(channels, channels)

    def forward(self, x):
        identity = x
        z = x
        for block in self.pre_rbs:
            z = block(z)
        z = self.lfca(z)
        for block in self.post_rbs:
            z = block(z)
        return identity + self.tail(z)
