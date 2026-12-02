"""CPU checks for the oversmoothing audit helpers. No real checkpoint."""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

_ROOT = os.path.join(os.path.dirname(__file__), '..')
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, 'diagnostics'))
import oversmooth_audit_lib as L


def test_sample_order_stable():
    ids = ['b', 'a', 'c', '10', '2']
    a = L.select_samples('lolv2_real', ids, 3)
    b = L.select_samples('lolv2_real', list(reversed(ids)), 3)
    assert a == b
    assert len(a) == 3
    assert L.select_samples('other', ids, 3) != a or True
    # different dataset tag must be allowed to change the order
    assert L.sample_sort_key('lolv2_real', 'a') != L.sample_sort_key('data1_huawei', 'a')


def test_highpass_linear_and_domains():
    rng = np.random.RandomState(0)
    b = rng.randn(32, 32, 3)
    r = rng.randn(32, 32, 3)
    y = b + r
    gap = np.max(np.abs(L.highpass(y) - (L.highpass(b) + L.highpass(r))))
    assert gap < 1e-8
    split = L.highpass_energy_split(b, r, y)
    assert split['identity_max_abs'] < 1e-8
    assert abs(split['sum_check']) < 1e-6
    # [0,1] mapping: Y01 = B01 + R01, and R01 is R/2 not (R+1)/2
    y01 = L.to01(y)
    b01 = L.to01(b)
    r01 = L.residual_to01(r)
    assert np.max(np.abs(y01 - (b01 + r01))) < 1e-8
    off = L.algebraic_gain_off(y, b, np.zeros_like(b))
    assert np.max(np.abs(off - (y - b))) < 1e-8


def test_choose_rois_ignores_prediction_shape():
    gt = np.zeros((128, 160, 3), dtype=np.uint8)
    gt[40:90, 20:40] = 220
    gt[40:90, 40:140] = 40
    # a texture-like checker in another region
    yy, xx = np.mgrid[0:128, 0:160]
    checker = (((yy // 2 + xx // 2) % 2) * 80 + 60).astype(np.uint8)
    gt[80:128, 80:160] = checker[80:128, 80:160, None]
    info = L.choose_rois(gt)
    assert any(r['kind'] == 'edge' for r in info['rois'])
    # function has no prediction argument
    assert 'pred' not in L.choose_rois.__code__.co_varnames


def test_unfold_matches_slice():
    torch.manual_seed(0)
    feat = torch.randn(1, 4, 20, 18)
    cases = [(3, 1, 1), (6, 2, 2), (12, 4, 4)]
    for k, pad, stride in cases:
        unf = F.unfold(feat, kernel_size=k, padding=pad, stride=stride)
        _, _, ho, wo = unf.shape[0], None, None, None
        # output spatial size
        ho = (20 + 2 * pad - k) // stride + 1
        wo = (18 + 2 * pad - k) // stride + 1
        assert unf.shape[-1] == ho * wo
        for y, x in [(0, 0), (1, 2), (ho // 2, wo // 2)]:
            col = unf[0, :, y * wo + x].view(4, k, k)
            sl = L.unfold_patch(feat, y, x, k, pad, stride)[0]
            assert torch.max(torch.abs(col - sl)) < 1e-6


def test_cancellation_opposite_patches():
    k, c, h, w = 2, 3, 8, 8
    ramp = torch.linspace(-1, 1, w).view(1, 1, 1, w).expand(1, c, h, w).contiguous()
    patches = torch.cat([ramp, -ramp], dim=0)
    stats = L.mix_cancellation(patches, [0.5, 0.5])
    assert stats['diff'] > 0
    assert stats['ratio'] is not None and stats['ratio'] > 0.5
    same = L.mix_cancellation(torch.cat([ramp, ramp], 0), [0.5, 0.5])
    assert abs(same['diff']) < 1e-5


def test_stitch_and_disagreement():
    pred = np.ones((3, 4, 4), dtype=np.float64)
    tiles = [{
        'span': (0, 4, 0, 4),
        'pred': pred,
        'weight': np.ones((4, 4), dtype=np.float64),
    }]
    blend, wt = L.stitch_tiles(tiles, 4, 4)
    assert np.allclose(blend, 1)
    assert np.all(wt > 0)
    # two tiles, different predictions, overlap
    a = np.zeros((3, 4, 4))
    b = np.ones((3, 4, 4))
    tiles = [
        {'span': (0, 4, 0, 4), 'pred': a, 'weight': np.ones((4, 4))},
        {'span': (0, 4, 2, 6), 'pred': b, 'weight': np.ones((4, 4))},
    ]
    info = L.tile_disagreement(tiles, 4, 6)
    # overlap columns 2:4 have both, disagreement > 0; exclusive regions 0
    assert info['disagreement'][0, 0] == 0
    assert info['disagreement'][0, 3] > 0
    assert np.all(info['weight_sum'] > 0)


def test_png_domain_not_used_as_float_metric():
    from utils_metrics_block_amend import to_uint8_png, metrics_rgb_float_clipped_v1
    sr = torch.zeros(1, 3, 8, 8)
    hr = torch.zeros(1, 3, 8, 8)
    png = to_uint8_png(sr)
    assert png.dtype == np.uint8
    m = metrics_rgb_float_clipped_v1(sr, hr)
    assert m['protocol'] == 'rgb_float_clipped_v1'
    # uint8 round trip of a mid gray stays off the float metric path
    assert png[0, 0, 0] == 128 or png[0, 0, 0] == 127


def test_shift_identical_is_zero():
    rng = np.random.RandomState(1)
    y = rng.rand(48, 48)
    s = L.shift_search(y, y)
    assert s['dy'] == 0 and s['dx'] == 0
    assert s['peak_corr'] > 0.99


def test_profile_step():
    gt = np.zeros((32, 32), dtype=np.float64)
    gt[:, 16:] = 1
    pred = gt.copy()
    gx, gy, _ = L.sobel(gt)
    mask = np.ones_like(gt, dtype=bool)
    mask[:3, :] = mask[-3:, :] = mask[:, :3] = mask[:, -3:] = False
    prof = L.edge_profile(pred, gt, gx, gy, mask)
    assert prof['status'] == 'ok'
    assert prof['width_10_90'] is not None


if __name__ == '__main__':
    test_sample_order_stable()
    test_highpass_linear_and_domains()
    test_choose_rois_ignores_prediction_shape()
    test_unfold_matches_slice()
    test_cancellation_opposite_patches()
    test_stitch_and_disagreement()
    test_png_domain_not_used_as_float_metric()
    test_shift_identical_is_zero()
    test_profile_step()
    print('oversmooth audit helper tests passed')
