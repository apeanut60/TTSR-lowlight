#!/usr/bin/env python3
"""Fixed-weight oversmoothing audit. Does not train or edit checkpoints.

Default output:
  diagnostics/oversmoothing_audit_20261202/
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import sys
import traceback
import warnings
from types import SimpleNamespace

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('TORCH_HOME', '/root/data/cache/torch')

import oversmooth_audit_lib as L

EXP = '/root/data/experiments/TTSR-lowlight-block-amend'
DATASETS = {
    'lolv2_real': {
        'run': 'csfi_lfca_mgain_topk_v2_lolv2_partial_20261127',
        'v1_run': 'csfi_lfca_v1_lolv2_partial_20261119',
        'n': 12,
        'direct_off': 3,
        'v1_n': 2,
    },
    'data1_huawei': {
        'run': 'csfi_lfca_mgain_topk_v2_data1_huawei_partial_20261127',
        'v1_run': 'csfi_lfca_v1_data1_huawei_partial_20261119',
        'n': 4,
        'direct_off': 1,
        'v1_n': 2,
    },
    'data1_nikon': {
        'run': 'csfi_lfca_mgain_topk_v2_data1_nikon_partial_20261127',
        'v1_run': 'csfi_lfca_v1_data1_nikon_partial_20261119',
        'n': 4,
        'direct_off': 1,
        'v1_n': 2,
    },
}
MAX_FORWARDS = 60


def log(msg):
    print(msg, flush=True)


def sha_state(model):
    h = hashlib.sha256()
    for k, v in model.state_dict().items():
        if '_copy' in k:
            continue
        h.update(k.encode())
        a = np.ascontiguousarray(v.detach().cpu().numpy())
        h.update(a.view(np.uint8).tobytes())
    return h.hexdigest()


def load_pack(path, device):
    import torch
    from block_amend_ckpt import load_local_checkpoint
    from block_amend_main import BASELINE_FIXED, build_model
    from model.restoration_config import apply_absent_grid_policy
    from model.weight_init import load_strict_state
    raw = load_local_checkpoint(path)
    if not isinstance(raw, dict) or 'config' not in raw or 'model_state_dict' not in raw:
        raise RuntimeError('not a complete pack: %s' % path)
    if int(raw.get('epoch', -1)) != int(raw.get('best_epoch', -2)):
        raise RuntimeError(
            'refusing a pack whose epoch != best_epoch (%s epoch=%s best=%s)'
            % (path, raw.get('epoch'), raw.get('best_epoch')))
    if 'short_ft' in path.replace('\\', '/'):
        raise RuntimeError('refusing short_ft weights: %s' % path)
    cfg = dict(BASELINE_FIXED)
    cfg.update(raw['config'])
    apply_absent_grid_policy(cfg, raw['config'])
    args = SimpleNamespace(**cfg)
    model = build_model(args, device)
    load_strict_state(model, path, device=device, preloaded=raw, mode='inference')
    model.eval()
    return model, args, raw


class Trace:
    """Temporary wrappers around the live tiled path. Restored on exit."""

    def __init__(self, model, queries, tile_size, overlap, capture_qk=True):
        self.model = model
        self.queries = list(queries)
        self.tile_size = int(tile_size)
        self.overlap = int(overlap)
        self.capture_qk = bool(capture_qk)
        self.qk_limit = 10 ** 9
        self.reset()

    def reset(self):
        self.tiles = []
        self.stem = None
        self.spans = []
        self.i = 0
        self.pending = None
        self.active = None
        self.query_rows = []
        self.qk = []
        self.padded_hw = None
        self.n_st = 0

    def begin(self, lr):
        import model.tiled_infer as ti
        self.reset()
        tile = int(self.tile_size)
        overlap = max(0, min(int(self.overlap), max(tile // 2, 0)))
        tile = int(math.ceil(tile / 4.0) * 4)
        overlap = int(math.floor(overlap / 4.0) * 4)
        lr_w, _ = ti.pad_to_multiple(lr, 4)
        h, w = int(lr_w.shape[-2]), int(lr_w.shape[-1])
        spans = []
        for y0, y1 in ti.tile_spans(h, tile, overlap):
            for x0, x1 in ti.tile_spans(w, tile, overlap):
                spans.append((int(y0), int(y1), int(x0), int(x1)))
        self.spans = spans
        self.padded_hw = (h, w)
        self.tile_rounded = tile
        self.overlap_rounded = overlap
        # q/k storage budget: keep every tile unless it would exceed ~1 GB.
        bytes_one = 2 * 3 * 256 * 256 * 4  # placeholder, refined after first tile
        self.qk_limit = max(2, int((1 << 30) / max(bytes_one, 1)))

    def __enter__(self):
        import model.tiled_infer as ti
        self._ti = ti
        m = self.model
        self._old = {
            'forward': m.forward,
            'stem': m.MainNet.encode_low_stem,
            'st': m.SearchTransfer.forward,
            'blend': ti.tile_blend_weight,
        }
        m.forward = self._forward
        m.MainNet.encode_low_stem = self._stem
        m.SearchTransfer.forward = self._st
        ti.tile_blend_weight = self._blend
        if m.RefCorrection is not None:
            self._old['rc'] = m.RefCorrection.forward
            m.RefCorrection.forward = self._rc
        self._rc_tensor = None
        return self

    def __exit__(self, exc_type, exc, tb):
        m = self.model
        m.forward = self._old['forward']
        m.MainNet.encode_low_stem = self._old['stem']
        m.SearchTransfer.forward = self._old['st']
        self._ti.tile_blend_weight = self._old['blend']
        if 'rc' in self._old and m.RefCorrection is not None:
            m.RefCorrection.forward = self._old['rc']
        return False

    def _stem(self, x):
        stem = self._old['stem'](x)
        if self.stem is None:
            self.stem = {
                'base': stem['base'].detach().float().cpu(),
                'log_gain': stem['log_gain'].detach().float().cpu(),
                'low': stem['low'].detach().float().cpu(),
            }
        return stem

    def _rc(self, x):
        y = self._old['rc'](x)
        self._rc_tensor = y.detach()
        return y

    def _forward(self, *args, **kwargs):
        if self.i >= len(self.spans):
            raise RuntimeError(
                'tile forward %d exceeds predicted spans %d' % (
                    self.i, len(self.spans)))
        self.active = self.spans[self.i]
        kwargs = dict(kwargs)
        kwargs['collect_residual_decomp'] = True
        out = self._old['forward'](*args, **kwargs)
        pred = out[0].detach().float().cpu()
        decomp = self.model.MainNet.last_residual_decomp or {}
        rec = {
            'span': self.active,
            'pred': pred[0].numpy(),
            'base': None if decomp.get('base') is None else decomp['base'][0].float().cpu().numpy(),
            'residual': None if decomp.get('rgb_residual') is None else decomp['rgb_residual'][0].float().cpu().numpy(),
        }
        if self._rc_tensor is not None:
            rec['rc'] = self._rc_tensor[0].float().cpu().numpy()
            self._rc_tensor = None
        self.pending = rec
        self.i += 1
        if len(self.spans) == 1:
            th = self.active[1] - self.active[0]
            tw = self.active[3] - self.active[2]
            rec['weight'] = np.ones((th, tw), np.float32)
            self.tiles.append(rec)
            self.pending = None
        return out

    def _blend(self, y0, y1, x0, x1, height, width, overlap, device, dtype):
        w = self._old['blend'](y0, y1, x0, x1, height, width, overlap, device, dtype)
        got = (int(y0), int(y1), int(x0), int(x1))
        if self.pending is None or got != self.pending['span']:
            raise RuntimeError('blend span %s does not match the tile just run %s' % (
                got, None if self.pending is None else self.pending['span']))
        self.pending['weight'] = w.detach().float().cpu().numpy()
        self.tiles.append(self.pending)
        self.pending = None
        return w

    def _st(self, lrsr_lv3, refsr_lv3, ref_lv1, ref_lv2, ref_lv3,
            return_diag=False, return_match_candidates=False):
        out = self._old['st'](
            lrsr_lv3, refsr_lv3, ref_lv1, ref_lv2, ref_lv3,
            return_diag=True, return_match_candidates=True)
        S, t3, t2, t1, diag = out
        self._grab(lrsr_lv3, refsr_lv3, ref_lv1, ref_lv2, ref_lv3, S, diag)
        if return_diag:
            slim = {k: diag[k] for k in ('k_eff', 'temperature', 'k_configured') if k in diag}
            return S, t3, t2, t1, slim
        return S, t3, t2, t1

    def _grab(self, q, k, ref_lv1, ref_lv2, ref_lv3, S, diag):
        import torch
        y0, y1, x0, x1 = self.active
        hq, wq = int(q.shape[-2]), int(q.shape[-1])
        hr, wr = int(k.shape[-2]), int(k.shape[-1])
        scores = diag['topk_scores'][0].detach()
        idx = diag['topk_indices'][0].detach()
        weights = diag['topk_weights'][0].detach()
        kk = int(scores.shape[0])
        rec = {'span': self.active, 'S': S.detach().float().cpu()}
        if self.capture_qk and len(self.qk) < self.qk_limit:
            rec['q'] = q.detach().float().cpu()
            rec['k'] = k.detach().float().cpu()
        self.qk.append(rec)
        self.n_st += 1
        scales = (
            ('lv3', ref_lv3, 3, 1, 1),
            ('lv2', ref_lv2, 6, 2, 2),
            ('lv1', ref_lv1, 12, 4, 4),
        )
        for query in self.queries:
            lqy = int(query['qy']) - y0 // 4
            lqx = int(query['qx']) - x0 // 4
            if not (1 <= lqy < hq - 1 and 1 <= lqx < wq - 1):
                continue
            col = lqy * wq + lqx
            sc = scores[:, col]
            ix = idx[:, col]
            w = weights[:, col]
            ww = w.clamp_min(1e-12)
            ent = float((-(ww * ww.log()).sum()))
            pos = []
            for j in range(kk):
                ky = int(ix[j]) // wr
                kx = int(ix[j]) % wr
                pos.append({
                    'ky': ky, 'kx': kx,
                    'gy': int(y0 + 4 * ky + 2),
                    'gx': int(x0 + 4 * kx + 2),
                    'score': float(sc[j]),
                    'weight': float(w[j]),
                })
            dists = []
            for a in range(kk):
                for b in range(a + 1, kk):
                    dists.append(math.hypot(
                        pos[a]['ky'] - pos[b]['ky'], pos[a]['kx'] - pos[b]['kx']))
            cancel = {}
            for name, feat, ker, pad, stride in scales:
                patches = []
                for p in pos:
                    patches.append(L.unfold_patch(
                        feat, p['ky'], p['kx'], ker, pad, stride)[0])
                stats = L.mix_cancellation(torch.stack(patches, 0), w)
                cancel[name] = stats
            margin = None if kk < 2 else float(sc[0] - sc[1])
            self.query_rows.append({
                'roi': query['roi'],
                'query_i': int(query['query_i']),
                'span': list(self.active),
                'qy': int(query['qy']),
                'qx': int(query['qx']),
                'k_eff': kk,
                'entropy': ent,
                'eff_count': float(math.exp(ent)),
                'max_weight': float(w.max()),
                'margin_s1_s2': margin,
                'mean_candidate_distance': None if not dists else float(np.mean(dists)),
                'positions': pos,
                'cancel': cancel,
            })


def u8_from_neg11(chw: np.ndarray) -> np.ndarray:
    import torch
    from utils_metrics_block_amend import to_uint8_png
    t = torch.from_numpy(np.ascontiguousarray(chw, dtype=np.float32)).unsqueeze(0)
    return to_uint8_png(t)


def clipped_metrics(chw, gt_chw):
    import torch
    from utils_metrics_block_amend import metrics_rgb_float_clipped_v1
    sr = torch.from_numpy(np.ascontiguousarray(chw, dtype=np.float32)).unsqueeze(0)
    hr = torch.from_numpy(np.ascontiguousarray(gt_chw, dtype=np.float32)).unsqueeze(0)
    return metrics_rgb_float_clipped_v1(sr, hr)


def chw_to_hwc01_clip(chw):
    return np.clip(L.to01(np.transpose(chw, (1, 2, 0))), 0.0, 1.0)


def hwc_u8(rgb01):
    return np.clip(np.rint(np.asarray(rgb01) * 255.0), 0, 255).astype(np.uint8)


def save_png(path, u8):
    import imageio.v2 as imageio
    os.makedirs(os.path.dirname(path), exist_ok=True)
    imageio.imwrite(path, np.ascontiguousarray(u8))


def png_roundtrip_max(path, u8):
    import imageio.v2 as imageio
    back = imageio.imread(path)
    if back.ndim == 2:
        back = np.stack([back] * 3, axis=-1)
    back = back[..., :3]
    return int(np.max(np.abs(back.astype(np.int16) - u8.astype(np.int16))))


def decode_native(path):
    # imageio.v2 is what `from imageio import imread` does today.
    import imageio.v2 as imageio
    from dataset.block_amend_lolv2 import _to_rgb_uint8
    return _to_rgb_uint8(imageio.imread(path))


def bundle_for(chw, gt_chw):
    pred = chw_to_hwc01_clip(chw)
    gt = chw_to_hwc01_clip(gt_chw)
    b = L.gradient_bundle(pred, gt)
    y = L.y_prime(pred)
    gy = L.y_prime(gt)
    gx, ggy, _ = L.sobel(gy)
    mask = L.valid_mask(gt)
    prof = L.edge_profile(y, gy, gx, ggy, mask)
    # drop the long vectors from the returned profile copy used in CSV;
    # keep them for SVG separately
    series = {
        'gt': prof.pop('gt_profile', None),
        'pred': prof.pop('pred_profile', None),
    }
    b['profile'] = prof
    b['series'] = series
    return b


def roi_slice(chw, box):
    y0, x0, y1, x1 = box
    return chw[:, y0:y1, x0:x1]


def mean_alpha(tile, box, weight_sum):
    y0, y1, x0, x1 = tile['span']
    by0, bx0, by1, bx1 = box
    iy0, ix0 = max(y0, by0), max(x0, bx0)
    iy1, ix1 = min(y1, by1), min(x1, bx1)
    if iy1 <= iy0 or ix1 <= ix0:
        return 0.0
    w = tile['weight'][iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0]
    denom = weight_sum[iy0:iy1, ix0:ix1]
    alpha = np.zeros_like(w, dtype=np.float64)
    np.divide(w, denom, out=alpha, where=denom > 0)
    return float(alpha.mean())


def fully_inside(span, box, margin=8):
    y0, y1, x0, x1 = span
    by0, bx0, by1, bx1 = box
    return by0 >= y0 + margin and bx0 >= x0 + margin and by1 <= y1 - margin and bx1 <= x1 - margin


def analyze_queries(rows, roi_name, dom_span):
    use = [r for r in rows if r['roi'] == roi_name and tuple(r['span']) == tuple(dom_span)]
    if not use:
        use = [r for r in rows if r['roi'] == roi_name]
        # one record per query_i: the first tile only, deterministic
        seen = set()
        picked = []
        for r in use:
            if r['query_i'] in seen:
                continue
            seen.add(r['query_i'])
            picked.append(r)
        use = picked
    if not use:
        return {'n': 0}
    def avg(key, scale=None):
        vals = []
        for r in use:
            if scale is None:
                v = r.get(key)
            else:
                v = r['cancel'][scale][key]
            if v is not None:
                vals.append(v)
        return None if not vals else float(np.mean(vals))
    out = {
        'n': len(use),
        'entropy_mean': avg('entropy'),
        'eff_count_mean': avg('eff_count'),
        'max_weight_mean': avg('max_weight'),
        'margin_mean': avg('margin_s1_s2'),
        'distance_mean': avg('mean_candidate_distance'),
        'queries': use,
    }
    for scale in ('lv1', 'lv2', 'lv3'):
        out['cancel_%s_ratio_mean' % scale] = avg('ratio', scale)
        out['cancel_%s_diff_mean' % scale] = avg('diff', scale)
        out['cancel_%s_low_frac' % scale] = float(np.mean([
            1.0 if r['cancel'][scale]['low_info'] else 0.0 for r in use]))
    return out


def svg_profile(series_gt, series_pred, width_note):
    if not series_gt or not series_pred:
        return ''
    w, h = 320, 120
    pad = 8

    def xy(series, color):
        n = len(series)
        vals = np.asarray(series, dtype=np.float64)
        lo, hi = float(vals.min()), float(vals.max())
        if hi - lo < 1e-6:
            hi = lo + 1
        pts = []
        for i, v in enumerate(vals):
            x = pad + (w - 2 * pad) * (i / max(n - 1, 1))
            y = pad + (h - 2 * pad) * (1 - (v - lo) / (hi - lo))
            pts.append('%.1f,%.1f' % (x, y))
        return '<polyline fill="none" stroke="%s" stroke-width="1.5" points="%s"/>' % (
            color, ' '.join(pts))
    return (
        '<svg viewBox="0 0 %d %d" width="%d" height="%d" role="img">'
        '<rect width="100%%" height="100%%" fill="#111"/>'
        '%s%s</svg><div class="cap">%s 绿=GT 橙=该模式。纵轴按这条剖面自己的最小/最大，只用来看形状。</div>'
        % (w, h, w, h, xy(series_gt, '#7dcea0'), xy(series_pred, '#f5b041'), width_note))


def rel(path, out_dir):
    return os.path.relpath(path, out_dir)


def write_csv(path, rows, fields):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in fields})


def vote(flags):
    flags = [bool(f) for f in flags if f is not None]
    n = len(flags)
    if n < 4:
        return '证据不足', n, sum(flags) if flags else 0
    pos = sum(flags)
    if pos / n >= L.VOTE_FRACTION:
        return '支持', n, pos
    if (n - pos) / n >= L.VOTE_FRACTION:
        return '不支持', n, pos
    return '证据不足', n, pos


def build_report(ctx):
    rows = ctx['images']
    edge_flags_soft = []
    edge_flags_worse = []
    resid_flags = []
    resid_helps = []
    fuse_flags = []
    align_flags = []
    align_ok_zero = []
    resize_drops = []
    rc_abs = []
    details = []
    for im in rows:
        edge = im['rois'].get('edge')
        if edge and edge.get('status') == 'ok' and im['premise']['ok']:
            mag4 = edge['k4']['edge_mag_pred']
            mag1 = edge['k1']['edge_mag_pred']
            ratio = None if not mag4 or not mag1 else mag4 / mag1
            softer = None if ratio is None else bool(ratio < L.SOFT_MAG_RATIO)
            e4, e1 = edge['k4']['grad_err_edge'], edge['k1']['grad_err_edge']
            worse = None
            if e4 is not None and e1 is not None and softer:
                worse = bool(e1 + 1e-6 < e4)
            w4 = edge['k4']['profile'].get('width_10_90')
            w1 = edge['k1']['profile'].get('width_10_90')
            wider = None
            if w4 is not None and w1 is not None:
                wider = bool(w4 > w1 + L.WIDER_PX)
            edge_flags_soft.append(softer if softer is not None else (wider if wider else None))
            if softer:
                edge_flags_worse.append(worse)
            bmag = edge['base']['edge_mag_pred']
            ymag = edge['k4']['edge_mag_pred']
            be = edge['base']['grad_err_edge']
            ye = edge['k4']['grad_err_edge']
            suppress = None
            helps = None
            if ymag is not None and bmag not in (None, 0) and be is not None and ye is not None:
                suppress = bool(ymag < bmag * L.SOFT_MAG_RATIO and ye > be * 1.05)
                helps = bool(ye < be * 0.95)
            resid_flags.append(suppress)
            resid_helps.append(helps)
            if edge.get('overlap_frac', 0) >= 0.5 and edge.get('tile_mags'):
                blend = edge['k4']['edge_mag_pred']
                tm = [t['mag'] for t in edge['tile_mags'] if t['mag'] is not None]
                if blend is not None and tm:
                    fuse_flags.append(bool(blend < min(tm) * L.SOFT_MAG_RATIO
                                           and edge.get('disagree_mean') not in (None,)
                                           and edge.get('disagree_mean', 0) > 1e-5))
            al = edge.get('align_ref_gt') or {}
            if al.get('status') == 'ok':
                shift = math.hypot(al.get('dy') or 0, al.get('dx') or 0)
                align_flags.append(bool(shift >= 2))
                align_ok_zero.append(bool(shift < 1))
            elif al.get('status') == 'inconclusive':
                align_flags.append(None)
        rz = im.get('resize') or {}
        if rz.get('resized') and rz.get('drop') is not None:
            resize_drops.append(rz['drop'])
        elif rz.get('resized') is False:
            resize_drops.append(0.0)
        if im.get('rc_mean_abs') is not None:
            rc_abs.append(im['rc_mean_abs'])
        details.append(im)

    topk_state, topk_n, topk_pos = vote([f for f in edge_flags_soft])
    # vote() drops None. Recompute with Nones excluded already.
    res_state, res_n, res_pos = vote(resid_flags)
    help_state, help_n, help_pos = vote(resid_helps)
    fuse_state, fuse_n, fuse_pos = vote(fuse_flags)
    al_known = [f for f in align_flags if f is not None]
    al_state, al_n, al_pos = vote(al_known)

    n_resize = sum(1 for d in resize_drops if d and d > 0)
    med_drop = None if not resize_drops else float(np.median(resize_drops))
    if n_resize == 0:
        ref_state = '不支持'
        ref_why = '选中的样本里，参考文件和送入模型的尺寸一致，数据集没有做 resize。'
    elif med_drop is not None and med_drop > 0.15:
        ref_state = '确认'
        ref_why = ('有 %d 张发生了线性缩放。按「缩放到模型尺寸再线性放回原尺寸」后，'
                   '梯度均值下降的中位数是 %.3f。这只说明文件高频变少，不自动等于输出发软。'
                   % (n_resize, med_drop))
    else:
        ref_state = '证据不足'
        ref_why = ('有缩放，但往返梯度下降中位数=%s，没有超过预先定的 0.15。'
                   % med_drop)

    med_rc = None if not rc_abs else float(np.median(rc_abs))
    export_state = ctx['export']['state']
    export_why = ctx['export']['why']

    # residual wording: if helping wins and suppress does not, say 不支持
    if res_state != '支持' and help_state == '支持':
        res_line = '不支持'
        res_why = ('在 %d 个有效边缘 ROI 里，有 %d 个是残差让梯度误差更接近 GT。'
                   '预先规则把「变软且误差变大」才算压制正确细节，这一项没有过线。'
                   % (help_n, help_pos))
    else:
        res_line = res_state
        res_why = ('压制正确细节的 ROI %d/%d。残差让误差下降的 ROI %d/%d。'
                   % (res_pos, res_n, help_pos, help_n))

    if not al_known:
        al_line = '证据不足'
        al_why = '边缘 ROI 上的位移相关多数没有形成一个可靠峰，标为 inconclusive，不能当成错位。'
    elif al_state == '支持':
        al_line = '支持'
        al_why = '%d/%d 个可靠峰的位移至少 2 像素。这只是位移线索，没有改配对，也没有重算正式 PSNR。' % (
            al_pos, al_n)
    elif al_state == '不支持':
        al_line = '不支持'
        al_why = '可靠峰里，达到 2 像素位移的只有 %d/%d。' % (al_pos, al_n)
    else:
        al_line = '证据不足'
        al_why = '可靠峰 %d 个，其中位移≥2px 的有 %d 个，没有到 70%%。' % (al_n, al_pos)

    worse_n = sum(1 for f in edge_flags_worse if f)
    worse_d = len(edge_flags_soft and [f for f in edge_flags_worse])
    topk_why = (
        'K4 相对 K1 更软（边缘幅度比 < %.2f，或只有宽度可比时更宽）的边缘 ROI 是 %d/%d。'
        '其中 K1 梯度误差更小、也就是更接近 GT 的有 %d 个。'
        'K1 更锐但误差更大，不算恢复变好。这是固定权重把 k 临时改成 1，不是重新训练的 top-1。'
        % (L.SOFT_MAG_RATIO, topk_pos, topk_n, worse_n))

    fuse_why = (
        '只统计重叠比例≥0.5 的边缘 ROI。融合结果的边缘幅度比「完整盖住该 ROI 的各 tile」最小值'
        '还低 10%% 以上、并且 tile 预测分歧不是数值噪声的，有 %d/%d。'
        'tile 预测不同本身不是融合错误。'
        % (fuse_pos, fuse_n))

    lines = []
    a = lines.append
    a('# 增强输出过度平滑 / 失焦观感：固定权重诊断')
    a('')
    a('这是 `block-amend` @ `%s` 上的固定权重检查。没有训练、没有改 loss、没有改结构、没有扫 k 或 tile。'
      % ctx['head'])
    a('')
    a('用户没有指定某一张样图。`visual_test_selected/` 里的图来自 short_ft 的 Official Test 导出，'
      'checkpoint 写在它自己的 `index.json` 里，**不是**这次诊断的权重，也没有拿来复现。'
      '下面的数字只属于内部验证集上按哈希抽出的固定样本。')
    a('')
    a('| 问题 | 结论状态 | 主要证据 |')
    a('| --- | --- | --- |')
    a('| 导出/显示是否造成平滑 | %s | %s |' % (export_state, export_why))
    a('| Ref预处理是否丢失细节 | %s | %s |' % (ref_state, ref_why))
    a('| Top-k混合是否与变软相关 | %s | %s |' % (topk_state, topk_why))
    a('| 主干残差是否压制正确细节 | %s | %s |' % (res_line, res_why))
    a('| tile融合是否加重平滑 | %s | %s |' % (fuse_state, fuse_why))
    a('| 监督或参考是否存在错位/模糊 | %s | %s |' % (al_line, al_why))
    a('')
    a('RefCorrection 的整图平均绝对差中位数（[-1,1]）是 %s。'
      '接近 0 表示校正头几乎没改参考；它不单独证明输出锐或软。' % (
          'n/a' if med_rc is None else '%.5f' % med_rc))
    a('')
    a('## 样本')
    a('')
    a('选择规则：`SHA256("oversmooth_v1|dataset|sample_id")` 升序取前 N。'
      'Real 12、Huawei 4、Nikon 4。ROI 在任何前向之前由 GT 固定。')
    a('')
    a('| 数据集 | id | K4 PSNR | K1 PSNR | base PSNR | gain-off PSNR | 边缘幅度 K4/K1 | 前提 |')
    a('| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |')
    for im in rows:
        edge = im['rois'].get('edge') or {}
        mag4 = (edge.get('k4') or {}).get('edge_mag_pred')
        mag1 = (edge.get('k1') or {}).get('edge_mag_pred')
        ratio = '' if not mag4 or not mag1 else '%.3f' % (mag4 / mag1)
        a('| %s | %s | %.3f | %.3f | %.3f | %.3f | %s | %s |' % (
            im['dataset'], im['id'], im['psnr_k4'], im['psnr_k1'],
            im['psnr_base'], im['psnr_off'], ratio,
            'ok' if im['premise']['ok'] else 'FAILED'))
    a('')
    a('PSNR/SSIM 用 `rgb_float_clipped_v1`，作用在未量化的浮点预测上。PNG 只用于查看。')
    a('小样本均值不是完整 val 或 Test 成绩。')
    a('')
    a('## 工程核对')
    a('')
    for k, v in ctx['invariance'].items():
        a('- %s: %s' % (k, v))
    a('')
    a('## 分项')
    a('')
    a('### 导出和显示')
    a('')
    a(ctx['export']['body'])
    a('')
    a('### 参考')
    a('')
    a('模型真正读到的参考来自 `BlockAmendEvalSet`：`imageio.imread` → RGB uint8 → 若尺寸和 Low 不同则 `cv2.INTER_LINEAR` 缩到 Low → `/127.5-1`。')
    a('诊断里的 RefCorrection 是 `get_effective_reference` 的整图结果，也就是 `RefCorrectionHead` 的输出。')
    a('匹配时每个 tile 还会对自己的参考 crop 再跑一次 RefCorrection。3×3 局部卷积在 tile 边界和整图校正的 crop 可以差 1 个像素，内部区域的最大差记在每张图的 `rc_interior_max_abs`。')
    a(ref_why)
    a('')
    a('### Top-k')
    a('')
    a('K4 使用 checkpoint 里的 `match_topk`（这三份包都是 4）和 `match_temperature=0.1`，模式 `topk_soft`。')
    a('K1 只把 `SearchTransfer.match_topk` 临时设为 1，仍然走 `k_eff==1` 的 `torch.max` 路径。温度、参考、tile、stem 都不变。')
    a('前提是 base、RefCorrection、Query、Key、S 在容差 %.1e 内一致。不满足的图标了 FAILED，不拿来当「只改了 k」。' % L.PREMISE_TOL)
    a(topk_why)
    a('候选梯度抵消 `E_sep-E_mix` 只说明特征混合里有相互抵消，不能单独说被抵消的是 GT 细节。逐尺度数字在 `feature_mix_cancellation.csv`，没有跨尺度比能量。')
    a('高熵不等于糊，低熵也不等于配准正确。')
    a('')
    a('### base 与残差')
    a('')
    a('在 `use_global_illum=False` 且 `use_ref_illum=False` 时核对 `Y = B + R_stitched`。')
    a('`R` 映射到 [0,1] 用的是 `R/2`，不是 `(R+1)/2`。')
    a('gain-off 先在 raw 域做 `Y+X-B`，再按正式协议 clip。直接 `enable_lightup=False` 只在 Real 前 3 张、Huawei/Nikon 各前 1 张上重跑了 stem。')
    a('这条路径仍会执行增益模块，然后把 base 设成 Low；它不是「模块没运行」，也不是从头训练的无增益模型。')
    a(res_why)
    a('负的高频交叉项只说明残差抵消了 base 的一部分高频。误差下降时，这更像在去掉 base 里不对的纹理，而不是把对的边缘抹掉。')
    a('')
    a('### tile')
    a('')
    a('没有改 tile 或 overlap。分歧 `V_tile` 是各 tile 预测和融合结果的差，不是 GT 误差。')
    a('梯度是在融合后的图上重新算的，没有把 `grad(blend)` 写成权重乘 `grad(tile)`。')
    a(fuse_why)
    a('')
    a('### 监督和参考内容')
    a('')
    a(al_why)
    a('Low 里的噪声没有被当成被抹掉的真实纹理。参考上多出来的锐利纹理也没有被当成 GT。')
    a('自动 10%–90% 边宽只出现在通过单边缘检查的 ROI 上，其余是 N/A。')
    a('')
    a('### v1 历史对照')
    a('')
    a(ctx['v1_note'])
    a('')
    a('## 解释边界')
    a('')
    a('- K1 更锐但 GT 误差更大，不是恢复质量提高。')
    a('- K1 是固定权重干预，不是重新训练的 top-1 消融。')
    a('- gain-off 变差，不证明增益分支重新训练后不可替代。')
    a('- 残差抵消高频，可能是在去噪，要看对 GT 的误差。')
    a('- tile 预测不同，不等于融合写错。')
    a('- 这次不能证明 L1 或 MS-SSIM 导致了平滑。损失没有被打开或替换。')
    a('- 没有强行指定唯一根因。')
    a('')
    a('## 最小下一步')
    a('')
    a(ctx['next_step'])
    a('')
    a('前向次数：%d（上限 %d）。命令：`%s`' % (
        ctx['n_forward'], MAX_FORWARDS, ctx['command']))
    a('')
    return '\n'.join(lines) + '\n'


def next_step_text(ctx_partial):
    # Filled after conclusions are known; the caller passes a short string.
    return ctx_partial


def html_page(ctx, out_dir):
    parts = []
    parts.append('<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8">')
    parts.append('<title>过度平滑诊断</title>')
    parts.append('<style>')
    parts.append('body{font-family:sans-serif;background:#1b1b1b;color:#eee;margin:24px;}')
    parts.append('a{color:#9cf;} img{background:#000;vertical-align:top;}')
    parts.append('.row{display:flex;flex-wrap:wrap;gap:8px;margin:8px 0;}')
    parts.append('.card{background:#262626;padding:6px;} .cap{font-size:12px;color:#bbb;max-width:280px;}')
    parts.append('table{border-collapse:collapse;} td,th{border:1px solid #444;padding:4px 8px;}')
    parts.append('</style></head><body>')
    parts.append('<h1>固定权重诊断：过度平滑 / 失焦观感</h1>')
    parts.append('<p>原生 1:1 用图像自己的像素尺寸显示，<code>image-rendering:pixelated</code>。'
                 '×4 是最近邻放大，不是模型输出。高通和分歧图用固定色阶，不是照片。</p>')
    parts.append('<p>没有指定用户样图。short_ft 的 Test 拼图不在这里复现。</p>')
    parts.append('<h2>结论</h2><pre>%s</pre>' % esc(ctx['summary_table']))
    for im in ctx['images']:
        parts.append('<h2>%s / %s</h2>' % (esc(im['dataset']), esc(im['id'])))
        parts.append('<p>K4 PSNR %.3f，K1 %.3f，base %.3f，gain-off %.3f。前提 %s。</p>' % (
            im['psnr_k4'], im['psnr_k1'], im['psnr_base'], im['psnr_off'],
            '通过' if im['premise']['ok'] else '未通过'))
        parts.append('<div class="row">')
        for key, cap in (
            ('full_low', 'Low'),
            ('full_gt', 'GT'),
            ('full_ref_native', '原 Ref 文件'),
            ('full_ref_dataset', 'Dataset Ref'),
            ('full_ref_corrected', 'RefCorrection'),
            ('full_k4', 'K4'),
            ('full_k1', 'K1'),
            ('full_base', 'base'),
            ('full_off', 'gain-off'),
        ):
            href = im['files'].get(key)
            if not href:
                continue
            parts.append('<div class="card"><img src="%s" style="max-width:280px;height:auto"><div class="cap">%s</div></div>' % (
                esc(href), cap))
        parts.append('</div>')
        for kind in ('edge', 'texture', 'flat'):
            roi = im['rois'].get(kind) or {}
            if roi.get('status') != 'ok':
                parts.append('<h3>%s：%s</h3>' % (kind, esc(roi.get('reason', 'failed'))))
                continue
            parts.append('<h3>%s ROI (%d,%d)–(%d,%d)</h3>' % (
                kind, roi['y0'], roi['x0'], roi['y1'], roi['x1']))
            parts.append('<div class="row">')
            for name in roi.get('panels', []):
                parts.append(
                    '<div class="card"><img src="%s" width="%d" height="%d" '
                    'style="image-rendering:pixelated;width:%dpx;height:%dpx">'
                    '<div class="cap">%s</div></div>' % (
                        esc(name['src']), name['w'], name['h'], name['w'], name['h'], esc(name['cap'])))
            parts.append('</div>')
            if kind == 'edge' and roi.get('svg'):
                parts.append(roi['svg'])
            if kind in ('edge', 'texture') and roi.get('candidates'):
                parts.append('<p>候选位置附近的 RGB 示意。这不是参与加权的 VGG Value。</p><div class="row">')
                for c in roi['candidates']:
                    parts.append('<div class="card"><img src="%s" width="96" height="96" '
                                 'style="image-rendering:pixelated;width:96px;height:96px">'
                                 '<div class="cap">%s</div></div>' % (esc(c['src']), esc(c['cap'])))
                parts.append('</div>')
        if im['files'].get('divergence'):
            parts.append('<h3>tile 分歧（固定色阶，vmax=%s）</h3>' % L.DIV_DISPLAY_VMAX)
            parts.append('<img src="%s">' % esc(im['files']['divergence']))
            parts.append('<p class="cap">覆盖次数</p><img src="%s">' % esc(im['files'].get('coverage', '')))
    parts.append('</body></html>')
    return ''.join(parts)


def esc(s):
    return (str(s).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
            .replace('"', '&quot;'))


def file_record(path):
    return {
        'path': path,
        'exists': os.path.isfile(path),
        'bytes': os.path.getsize(path) if os.path.isfile(path) else None,
        'sha256': L.sha256_file(path) if os.path.isfile(path) else None,
        'magic': L.file_magic(path) if os.path.isfile(path) else None,
        'is_link': os.path.islink(path) if os.path.lexists(path) else False,
        'link_target': os.readlink(path) if os.path.islink(path) else None,
        'suffix': os.path.splitext(path)[1].lower(),
    }


def run(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default=os.path.join(
        ROOT, 'diagnostics', 'oversmoothing_audit_20261202'))
    parser.add_argument('--limit', type=int, default=0,
                        help='If >0, cap every dataset at this many samples.')
    parser.add_argument('--skip-v1', action='store_true')
    parser.add_argument('--rois-only', action='store_true')
    parser.add_argument('--datasets', default='lolv2_real,data1_huawei,data1_nikon')
    args = parser.parse_args(argv)
    out_dir = args.out
    os.makedirs(out_dir, exist_ok=True)
    command = 'python3 diagnostics/run_oversmooth_audit.py ' + ' '.join(argv)
    log('out %s' % out_dir)

    import torch
    torch.backends.cudnn.benchmark = False
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type != 'cuda':
        raise SystemExit('CUDA is required for the real forward. CPU-only was not used as a stand-in.')

    wanted = [d.strip() for d in args.datasets.split(',') if d.strip()]
    # --- manifests before any forward ---
    sample_plan = []
    artifact = {
        'note': (
            'Diagnostic target is each run\'s checkpoint_best_val_psnr.pt, '
            'checked to be the internal-val best (epoch==best_epoch), not short_ft. '
            'visual_test_selected is recorded only as an existing display set and '
            'was not reproduced. No user screenshot was identified.'
        ),
        'user_sample': 'unspecified',
        'checkpoints': {},
        'display_sets': {},
        'files_before': {},
    }
    visual_index = os.path.join(EXP, 'visual_test_selected', 'index.json')
    if os.path.isfile(visual_index):
        idx = json.load(open(visual_index))
        artifact['display_sets']['visual_test_selected'] = {
            'index': visual_index,
            'note': idx.get('note'),
            'checkpoints': {
                name: {
                    'checkpoint': body.get('checkpoint'),
                    'source_images': body.get('source_images'),
                    'n': body.get('n'),
                }
                for name, body in (idx.get('datasets') or {}).items()
            },
            'used_as_diagnostic_target': False,
            'reason': 'index names short_ft official-test exports; this audit does not treat them as the sample',
        }
    for name in wanted:
        spec = DATASETS[name]
        run_dir = os.path.join(EXP, spec['run'])
        ckpt = os.path.join(run_dir, 'checkpoint_best_val_psnr.pt')
        split = os.path.join(run_dir, 'splits', 'split_val.json')
        if not os.path.isfile(ckpt) or not os.path.isfile(split):
            artifact['checkpoints'][name] = {'status': 'unavailable', 'ckpt': ckpt}
            continue
        meta = file_record(ckpt)
        items = json.load(open(split))['items']
        ids = select_ids = L.select_samples(name, [it['id'] for it in items],
                                            args.limit or spec['n'])
        by_id = {it['id']: it for it in items}
        chosen = []
        for sid in ids:
            it = by_id[sid]
            rec = {
                'dataset': name,
                'id': sid,
                'sort_key': L.sample_sort_key(name, sid),
                'low': it['low'],
                'normal': it['normal'],
                'ref': it['ref'],
                'checkpoint': ckpt,
            }
            chosen.append(rec)
        sample_plan.append({'dataset': name, 'spec': spec, 'ckpt': ckpt,
                            'split': split, 'items': chosen, 'meta': meta})
        artifact['checkpoints'][name] = {
            'status': 'selected',
            'path': ckpt,
            'sha256': meta['sha256'],
            'run': spec['run'],
            'split': split,
            'n_val': len(items),
            'n_selected': len(chosen),
        }
        artifact['files_before'][ckpt] = meta['sha256']
        artifact['files_before'][split] = L.sha256_file(split)

    with open(os.path.join(out_dir, 'sample_manifest.json'), 'w') as f:
        json.dump([{
            'dataset': b['dataset'],
            'samples': b['items'],
        } for b in sample_plan], f, indent=2)

    # ROI from GT before the model is built.
    roi_doc = []
    for block in sample_plan:
        for rec in block['items']:
            gt_u8 = decode_native(rec['normal'])
            low_u8 = decode_native(rec['low'])
            ref_u8 = decode_native(rec['ref'])
            info = L.choose_rois(gt_u8)
            for roi in info['rois']:
                if roi.get('status') == 'ok':
                    roi['queries'] = L.query_cells(roi)
            rec['roi'] = info
            rec['native_hw'] = {
                'low': list(low_u8.shape[:2]),
                'gt': list(gt_u8.shape[:2]),
                'ref': list(ref_u8.shape[:2]),
            }
            rec['files'] = {
                'low': file_record(rec['low']),
                'gt': file_record(rec['normal']),
                'ref': file_record(rec['ref']),
            }
            roi_doc.append({
                'dataset': rec['dataset'], 'id': rec['id'],
                'native_hw': rec['native_hw'],
                'file_magic': {k: rec['files'][k]['magic'] for k in rec['files']},
                'is_link': {k: rec['files'][k]['is_link'] for k in rec['files']},
                'rois': info,
            })
            log('roi %s %s edge=%s' % (
                rec['dataset'], rec['id'],
                next((r.get('status') for r in info['rois'] if r['kind'] == 'edge'), None)))
    with open(os.path.join(out_dir, 'sample_roi_manifest.json'), 'w') as f:
        json.dump(roi_doc, f, indent=2)
    log('manifests written before model load')
    if args.rois_only:
        log('rois-only: stopped before any model load or forward')
        return

    # static export notes + a few existing official png sizes
    export = inspect_export(sample_plan)
    n_forward = [0]

    def count_forward():
        n_forward[0] += 1
        if n_forward[0] > MAX_FORWARDS:
            raise RuntimeError('forward budget exceeded (%d)' % MAX_FORWARDS)

    images = []
    invariance = {}
    v1_rows = []
    try:
        for block in sample_plan:
            model, margs, raw = load_pack(block['ckpt'], device)
            fp0 = sha_state(model)
            artifact['checkpoints'][block['dataset']].update({
                'epoch': int(raw['epoch']),
                'best_epoch': int(raw['best_epoch']),
                'best_val_psnr': float(raw['best_val_psnr']),
                'model_variant': raw.get('model_variant'),
                'match_topk': int(margs.match_topk),
                'match_temperature': float(margs.match_temperature),
                'matching_mode': margs.matching_mode,
                'tile_size': int(margs.tile_size),
                'tile_overlap': int(margs.tile_overlap),
                'gain_grid_policy': getattr(margs, 'gain_grid_policy', None),
                'gain_estimator': margs.gain_estimator,
                'enable_lightup': bool(margs.enable_lightup),
                'use_global_illum': bool(margs.use_global_illum),
                'use_ref_illum': bool(margs.use_ref_illum),
                'metric_protocol': raw.get('metric_protocol'),
                'state_sha256_before': fp0,
            })
            if margs.matching_mode != 'topk_soft':
                raise RuntimeError('expected topk_soft, got %s' % margs.matching_mode)
            # hook restore on exception, before any image
            if 'hook_restore' not in invariance:
                tr = Trace(model, [], margs.tile_size, margs.tile_overlap)
                try:
                    with tr:
                        raise RuntimeError('restore-check')
                except RuntimeError as e:
                    if 'restore-check' not in str(e):
                        raise
                ok = (model.forward == tr._old['forward']
                      and model.SearchTransfer.match_topk == int(margs.match_topk))
                invariance['hook_restore_after_exception'] = bool(ok)
                if not ok:
                    raise RuntimeError('hook was not restored')
            direct_ids = [it['id'] for it in block['items'][:block['spec']['direct_off']]]
            first = True
            for rec in block['items']:
                images.append(run_image(
                    model, margs, raw, rec, device, out_dir, count_forward,
                    do_trace_off=first and block['dataset'] == sample_plan[0]['dataset'],
                    do_direct_off=rec['id'] in direct_ids,
                    invariance=invariance))
                first = False
                torch.cuda.empty_cache()
                gc.collect()
            fp1 = sha_state(model)
            invariance['state_sha256_%s' % block['dataset']] = {
                'before': fp0, 'after': fp1, 'same': fp0 == fp1}
            if fp0 != fp1:
                raise RuntimeError('state_dict fingerprint changed for %s' % block['dataset'])
            del model
            torch.cuda.empty_cache()
            if not args.skip_v1:
                v1_rows.extend(run_v1(block, device, out_dir, count_forward))
    except Exception:
        log(traceback.format_exc())
        invariance['aborted'] = traceback.format_exc().splitlines()[-1]
        raise
    finally:
        # hashes of original files after the run
        after = {}
        for path, before in artifact['files_before'].items():
            after[path] = L.sha256_file(path) if os.path.isfile(path) else None
            if after[path] != before:
                invariance['original_modified'] = path
        invariance.setdefault('original_files_unchanged',
                              all(after[p] == artifact['files_before'][p] for p in after))
        artifact['files_after_match'] = invariance.get('original_files_unchanged')
        ctx = {
            'head': open(os.path.join(ROOT, '.git', 'HEAD')).read().strip() if False else git_head(),
            'images': images,
            'invariance': invariance,
            'export': export,
            'n_forward': n_forward[0],
            'command': command,
            'v1_note': v1_note(v1_rows),
            'next_step': '',
            'summary_table': '',
        }
        text = build_report(ctx)
        # next step from the same report's first table is already inside build_report
        # via a generic sentence. Set it by rewriting the placeholder if present.
        ctx['next_step'] = choose_next(text)
        text = build_report(ctx)
        with open(os.path.join(out_dir, 'REPORT.md'), 'w') as f:
            f.write(text)
        ctx['summary_table'] = extract_table(text)
        with open(os.path.join(out_dir, 'index.html'), 'w') as f:
            f.write(html_page(ctx, out_dir))
        with open(os.path.join(out_dir, 'artifact_manifest.json'), 'w') as f:
            json.dump(artifact, f, indent=2)
        with open(os.path.join(out_dir, 'audit_protocol.json'), 'w') as f:
            json.dump(protocol_dict(command, n_forward[0]), f, indent=2)
        with open(os.path.join(out_dir, 'invariance_checks.json'), 'w') as f:
            json.dump(invariance, f, indent=2)
        write_tables(out_dir, images, v1_rows)
        log('wrote report, forwards=%d images=%d' % (n_forward[0], len(images)))


def git_head():
    import subprocess
    try:
        return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    except Exception as e:
        return 'unknown (%s)' % e


def protocol_dict(command, n_forward):
    return {
        'id': L.PROTOCOL_ID,
        'command': command,
        'n_forward': n_forward,
        'max_forwards': MAX_FORWARDS,
        'roi': {
            'window': L.ROI_WIN,
            'stride': L.ROI_STRIDE,
            'edge_cons_min': L.EDGE_CONS_MIN,
            'edge_peak_min': L.EDGE_PEAK_MIN,
            'texture_var_min': L.TEXTURE_VAR_MIN,
            'flat_var_max': L.FLAT_VAR_MAX,
        },
        'display': {
            'zoom': L.ZOOM,
            'zoom_method': 'nearest-neighbor',
            'highpass_limit': L.HP_DISPLAY_LIMIT,
            'divergence_vmax': L.DIV_DISPLAY_VMAX,
            'no_per_panel_stretch': True,
        },
        'y_prime': '0.299R+0.587G+0.114B, not linear radiance',
        'sobel': '3x3 / 8, zero border, metrics drop 3px',
        'highpass': '5x5 binomial, reflect-101',
        'tolerances': {
            'recon': L.RECON_TOL,
            'premise': L.PREMISE_TOL,
            'trace': L.TRACE_TOL,
        },
        'k1': 'topk_soft with match_topk=1, torch.max path, temperature unchanged',
        'not_done': [
            'no training', 'no loss change', 'no k/temperature/tile search',
            'no official test sweep', 'no short_ft weights',
        ],
    }


def inspect_export(sample_plan):
    # Size-check a few already-exported official PNGs against the low file when it can be found.
    checks = []
    for block in sample_plan:
        run_dir = os.path.join(EXP, block['spec']['run'])
        img_dir = os.path.join(run_dir, 'official_test', 'images_official_test')
        log_path = os.path.join(run_dir, 'official_test', 'block_amend.log')
        named = []
        if os.path.isfile(log_path):
            text = open(log_path, errors='replace').read()
        else:
            text = ''
        if os.path.isdir(img_dir):
            names = sorted(os.listdir(img_dir))[:3]
            for fn in names:
                p = os.path.join(img_dir, fn)
                try:
                    from PIL import Image
                    im = Image.open(p)
                    fmt, size = im.format, im.size
                    im.close()
                except Exception as e:
                    fmt, size = 'err', str(e)
                sid = os.path.splitext(fn)[0]
                low_hit = find_low(block, sid)
                low_size = None
                if low_hit:
                    try:
                        from PIL import Image
                        with Image.open(low_hit) as im:
                            low_size = im.size
                    except Exception:
                        low_size = None
                named.append({
                    'png': p, 'format': fmt, 'png_wh': list(size) if isinstance(size, tuple) else size,
                    'low': low_hit, 'low_wh': list(low_size) if low_size else None,
                    'same_size': bool(low_size and tuple(size) == tuple(low_size)),
                })
        checks.append({
            'dataset': block['dataset'],
            'log_mentions_best': 'checkpoint_best_val_psnr.pt' in text,
            'log_mentions_short_ft': 'short_ft' in text,
            'samples': named,
        })
    same = [s['same_size'] for c in checks for s in c['samples'] if s['low']]
    if same and all(same):
        state = '不支持'
        why = ('抽查的已有 Official Test PNG 与对应 Low 同尺寸，格式是 PNG。'
               'evaluate_loader 用 to_uint8_png 后 imageio 存 PNG，这条函数里没有 resize。'
               '浏览器或 PPT 的显示缩放没有在这次打开，标为未核实。')
    elif same and not all(same):
        state = '确认'
        why = '抽查的已有 PNG 和 Low 尺寸不一致，见 artifact_manifest。'
    else:
        state = '证据不足'
        why = '没能把已有 PNG 和 Low 文件对上。新导出的诊断图会单独做 PNG 回读。显示缩放未核实。'
    body = (
        '`block_amend_main.evaluate_loader` 对每张图调用 `tiled_forward`，再 `to_uint8_png`，'
        '再 `imageio.imsave` 写 PNG。这段没有把图缩小再放大，也没有按图各自 resize，没有 JPEG 重压缩，没有自动对比度。'
        '训练日志里的 Official Test 导出指向 `checkpoint_best_val_psnr.pt`。'
        '`visual_test_selected/index.json` 写明那些拷贝来自 short_ft 的 Test 导出，不是这次的诊断对象。'
        '用户若在浏览器或幻灯片里看过缩小的图，那一层没有被复现。\n\n'
        '抽查：`%s`' % json.dumps(checks, ensure_ascii=False)[:2000]
    )
    return {'state': state, 'why': why, 'body': body, 'checks': checks}


def find_low(block, sid):
    # Use the val item if the id is in val; otherwise try the dataset root from the first item.
    for it in block['items']:
        if it['id'] == sid:
            return it['low']
    if not block['items']:
        return None
    root = os.path.dirname(os.path.dirname(os.path.dirname(block['items'][0]['low'])))
    # dataset/.../Train/Low/file -> dataset
    cands = []
    base = os.path.dirname(os.path.dirname(block['items'][0]['low']))
    dataset_root = os.path.dirname(base)
    for rel in (
        os.path.join('Test', 'Low', 'low%s.png' % sid),
        os.path.join('Test', 'Low', '%s.jpg' % sid),
        os.path.join('Test', 'Low', '%s.png' % sid),
        os.path.join('Test', 'Low', 'low%s.jpg' % sid),
    ):
        cands.append(os.path.join(dataset_root, rel))
    for c in cands:
        if os.path.isfile(c):
            return c
    return None


def run_image(model, margs, raw, rec, device, out_dir, count_forward,
              do_trace_off, do_direct_off, invariance):
    import torch
    from dataset.block_amend_lolv2 import BlockAmendEvalSet
    from model.tiled_infer import tiled_forward
    from utils_metrics_block_amend import overrun_stats, sr_to_01_raw
    item = {'id': rec['id'], 'low': rec['low'], 'normal': rec['normal'], 'ref': rec['ref']}
    sample = BlockAmendEvalSet([item])[0]
    lr = sample['LR'].unsqueeze(0).to(device)
    lrsr = sample['LR_sr'].unsqueeze(0).to(device)
    ref = sample['Ref'].unsqueeze(0).to(device)
    refsr = sample['Ref_sr'].unsqueeze(0).to(device)
    gt = sample['HR'].unsqueeze(0)
    gt_chw = gt[0].numpy()
    low_chw = sample['LR'].numpy()
    ref_chw = sample['Ref'].numpy()
    h, w = low_chw.shape[-2:]
    if tuple(sample['LR'].shape[-2:]) != tuple(sample['HR'].shape[-2:]):
        raise RuntimeError('low/gt mismatch %s' % rec['id'])
    if tuple(sample['Ref'].shape[-2:]) != tuple(sample['LR'].shape[-2:]):
        raise RuntimeError('dataset ref was not resized to low: %s' % rec['id'])

    queries = []
    for roi in rec['roi']['rois']:
        if roi.get('status') != 'ok':
            continue
        for q in roi.get('queries') or []:
            queries.append(dict(q, roi=roi['kind']))

    sr_off = None
    if do_trace_off:
        with torch.no_grad():
            count_forward()
            sr_off = tiled_forward(
                model, lr, lrsr, ref, refsr,
                tile_size=margs.tile_size, overlap=margs.tile_overlap,
                apply_illum=True, apply_ref_illum=True).detach().float().cpu()

    with torch.no_grad():
        full_rc = model.get_effective_reference(ref).detach().float().cpu()

    tr = Trace(model, queries, margs.tile_size, margs.tile_overlap, capture_qk=True)
    with tr:
        tr.begin(lr)
        with torch.no_grad():
            count_forward()
            sr = tiled_forward(
                model, lr, lrsr, ref, refsr,
                tile_size=margs.tile_size, overlap=margs.tile_overlap,
                apply_illum=True, apply_ref_illum=True)
        sr_cpu = sr.detach().float().cpu()
        captured = {
            'tiles': tr.tiles,
            'stem': tr.stem,
            'rows': tr.query_rows,
            'qk': tr.qk,
            'padded_hw': tr.padded_hw,
            'n_st': tr.n_st,
            'n_spans': len(tr.spans),
        }
    if do_trace_off:
        gap = float((sr_cpu - sr_off).abs().max())
        invariance['trace_on_off_max_abs'] = {
            'dataset': rec['dataset'], 'id': rec['id'],
            'max_abs': gap, 'dtype': 'float32', 'tol': L.TRACE_TOL,
            'pass': gap <= L.TRACE_TOL,
        }
        if gap > L.TRACE_TOL:
            raise RuntimeError('trace changed the raw output by %s' % gap)
        del sr_off

    # K1
    old_k = model.SearchTransfer.match_topk
    if int(old_k) != int(margs.match_topk):
        raise RuntimeError('match_topk drifted before K1')
    model.SearchTransfer.match_topk = 1
    tr1 = Trace(model, queries, margs.tile_size, margs.tile_overlap, capture_qk=True)
    try:
        with tr1:
            tr1.begin(lr)
            with torch.no_grad():
                count_forward()
                sr1 = tiled_forward(
                    model, lr, lrsr, ref, refsr,
                    tile_size=margs.tile_size, overlap=margs.tile_overlap,
                    apply_illum=True, apply_ref_illum=True)
            sr1_cpu = sr1.detach().float().cpu()
            cap1 = {
                'tiles': tr1.tiles, 'stem': tr1.stem, 'rows': tr1.query_rows, 'qk': tr1.qk,
            }
    finally:
        model.SearchTransfer.match_topk = old_k
    if model.SearchTransfer.match_topk != old_k:
        raise RuntimeError('match_topk not restored')

    premise = compare_premise(captured, cap1, full_rc)
    y = sr_cpu[0].numpy()
    y1 = sr1_cpu[0].numpy()
    stem = captured['stem']
    base = stem['base'][0, :, :h, :w].numpy()
    low_m = low_chw
    off = L.algebraic_gain_off(y, base, low_m)
    direct_gap = None
    if do_direct_off:
        if bool(margs.use_global_illum) or bool(margs.use_ref_illum):
            raise RuntimeError('algebraic off is not valid when a post illum head is on')
        flag = model.MainNet.enable_lightup
        model.MainNet.enable_lightup = False
        try:
            with torch.no_grad():
                count_forward()
                sr_direct = tiled_forward(
                    model, lr, lrsr, ref, refsr,
                    tile_size=margs.tile_size, overlap=margs.tile_overlap,
                    apply_illum=True, apply_ref_illum=True).detach().float().cpu()
        finally:
            model.MainNet.enable_lightup = flag
        direct_gap = float((sr_direct[0] - torch.from_numpy(off)).abs().max())
        key = 'gainoff_direct_max_abs'
        invariance.setdefault(key, [])
        invariance[key].append({
            'dataset': rec['dataset'], 'id': rec['id'], 'max_abs': direct_gap,
            'tol': L.TRACE_TOL, 'pass': direct_gap <= L.TRACE_TOL,
            'note': 'enable_lightup=False still evaluates the gain module, then sets base=low',
        })
        if direct_gap > L.TRACE_TOL:
            raise RuntimeError('algebraic off != direct light-up off (%s)' % direct_gap)

    recon = check_recon(captured, y, h, w)
    recon['rc_interior_max_abs'] = refcorr_interior_gap(
        captured['tiles'], full_rc[0].numpy(), h, w)
    invariance.setdefault('recon', [])
    invariance['recon'].append({
        'dataset': rec['dataset'], 'id': rec['id'],
        'blend_max_abs': recon['blend_max_abs'],
        'add_max_abs': recon['add_max_abs'],
        'full_add_max_abs': recon['full_add_max_abs'],
        'weight_min': recon['weight_min'],
        'n_tiles_captured': recon['n_tiles_captured'],
        'n_spans': recon['n_spans'],
        'rc_interior_max_abs': recon['rc_interior_max_abs'],
    })
    if (recon['blend_max_abs'] > L.RECON_TOL or recon['add_max_abs'] > L.RECON_TOL
            or recon['full_add_max_abs'] > L.RECON_TOL or recon['weight_min'] <= 0):
        raise RuntimeError(
            'reconstruction failed blend=%s add=%s full=%s wmin=%s' % (
                recon['blend_max_abs'], recon['add_max_abs'],
                recon['full_add_max_abs'], recon['weight_min']))

    # metrics
    def met(chw):
        return clipped_metrics(chw, gt_chw)

    mk4, mk1 = met(y), met(y1)
    mb, mo = met(base), met(off)
    img_dir = os.path.join(out_dir, 'images', rec['dataset'], rec['id'])
    os.makedirs(img_dir, exist_ok=True)
    files = {}

    def dump(name, chw):
        u8 = u8_from_neg11(chw)
        path = os.path.join(img_dir, name + '.png')
        save_png(path, u8)
        files[name] = rel(path, out_dir)
        return u8

    u8_k4 = dump('full_k4', y)
    dump('full_k1', y1)
    dump('full_base', base)
    dump('full_off', off)
    dump('full_low', low_chw)
    dump('full_gt', gt_chw)
    dump('full_ref_dataset', ref_chw)
    dump('full_ref_corrected', full_rc[0].numpy())
    native_ref = decode_native(rec['ref'])
    save_png(os.path.join(img_dir, 'full_ref_native.png'), native_ref)
    files['full_ref_native'] = rel(os.path.join(img_dir, 'full_ref_native.png'), out_dir)
    rt = png_roundtrip_max(os.path.join(img_dir, 'full_k4.png'), u8_k4)
    # highpass displays from the raw [-1,1] luminance, fixed scale
    for name, chw in (('hp_base', base), ('hp_residual', recon['residual_chw']),
                      ('hp_y', y), ('hp_gt', gt_chw)):
        if chw is None:
            continue
        yy = L.y_prime(np.transpose(chw, (1, 2, 0)))
        hp = L.highpass(yy)
        u8 = L.diverging_u8(hp, L.HP_DISPLAY_LIMIT)
        path = os.path.join(img_dir, name + '.png')
        save_png(path, u8)
        files[name] = rel(path, out_dir)
    # divergence map on the original canvas
    div = recon['maps']['disagreement'][:h, :w]
    cov = recon['maps']['coverage'][:h, :w]
    save_png(os.path.join(img_dir, 'divergence.png'), L.diverging_u8(div, L.DIV_DISPLAY_VMAX))
    cov_u8 = np.clip(cov * 40, 0, 255).astype(np.uint8)
    save_png(os.path.join(img_dir, 'coverage.png'), np.stack([cov_u8] * 3, -1))
    files['divergence'] = rel(os.path.join(img_dir, 'divergence.png'), out_dir)
    files['coverage'] = rel(os.path.join(img_dir, 'coverage.png'), out_dir)

    resize_info = L.resize_roundtrip_drop(native_ref, (h, w))
    rc = full_rc[0].numpy()
    rc_mean_abs = float(np.mean(np.abs(rc - ref_chw)))
    g_ref = float(L.sobel(L.y_prime(chw_to_hwc01_clip(ref_chw)))[2].mean())
    g_rc = float(L.sobel(L.y_prime(chw_to_hwc01_clip(rc)))[2].mean())
    rc_grad_ratio = None if g_ref < 1e-8 else g_rc / g_ref

    lg = stem['log_gain'].numpy().ravel()
    log_q = [float(np.quantile(lg, q)) for q in (0.01, 0.5, 0.99)]
    clamp_frac = float(np.mean(np.abs(lg) > 1.5))

    modes = {
        'low': low_chw, 'gt': gt_chw, 'ref_dataset': ref_chw,
        'ref_corrected': rc, 'k4': y, 'k1': y1, 'base': base, 'off': off,
    }
    roi_out = {}
    per_roi_series = {}
    for roi in rec['roi']['rois']:
        kind = roi['kind']
        if roi.get('status') != 'ok':
            roi_out[kind] = {'status': 'failed', 'reason': roi.get('reason', '')}
            continue
        box = (roi['y0'], roi['x0'], roi['y1'], roi['x1'])
        panels = []
        bundles = {}
        for name, chw in modes.items():
            crop = roi_slice(chw, box)
            u8 = u8_from_neg11(crop)
            p1 = os.path.join(img_dir, 'roi_%s_%s_x1.png' % (kind, name))
            p4 = os.path.join(img_dir, 'roi_%s_%s_x4.png' % (kind, name))
            save_png(p1, u8)
            z = L.nearest_zoom(u8, L.ZOOM)
            save_png(p4, z)
            panels.append({'src': rel(p1, out_dir), 'w': u8.shape[1], 'h': u8.shape[0],
                           'cap': '%s 1:1' % name})
            panels.append({'src': rel(p4, out_dir), 'w': z.shape[1], 'h': z.shape[0],
                           'cap': '%s ×4 nearest' % name})
            bundles[name] = bundle_for(crop, roi_slice(gt_chw, box))
        # highpass crops
        for name, chw in (('base', base), ('residual', recon['residual_chw']), ('k4', y)):
            if chw is None:
                continue
            yy = L.y_prime(np.transpose(roi_slice(chw, box), (1, 2, 0)))
            u8 = L.diverging_u8(L.highpass(yy), L.HP_DISPLAY_LIMIT)
            path = os.path.join(img_dir, 'roi_%s_hp_%s.png' % (kind, name))
            save_png(path, u8)
            panels.append({'src': rel(path, out_dir), 'w': u8.shape[1], 'h': u8.shape[0],
                           'cap': '高通 %s 色阶±%.2f（不是照片）' % (name, L.HP_DISPLAY_LIMIT)})
        # tiles
        wt = recon['maps']['weight_sum']
        alphas = []
        for i, tile in enumerate(captured['tiles']):
            alphas.append((mean_alpha(tile, box, wt), i))
        alphas.sort(reverse=True)
        dom = alphas[0][1] if alphas else 0
        dom_span = captured['tiles'][dom]['span'] if captured['tiles'] else None
        tile_mags = []
        overlap = recon['maps']['coverage'][box[0]:box[2], box[1]:box[3]]
        overlap_frac = float(np.mean(overlap >= 2)) if overlap.size else 0.0
        disagree = float(recon['maps']['disagreement'][box[0]:box[2], box[1]:box[3]][overlap >= 2].mean()) if np.any(overlap >= 2) else 0.0
        for rank, (alpha, i) in enumerate(alphas[:4]):
            tile = captured['tiles'][i]
            inside = fully_inside(tile['span'], box, margin=8)
            if not inside:
                tile_mags.append({'tile': i, 'mag': None, 'fully_inside': False, 'alpha': alpha})
                continue
            y0, y1, x0, x1 = tile['span']
            pred = tile['pred']
            crop = pred[:, box[0] - y0:box[2] - y0, box[1] - x0:box[3] - x0]
            u8 = u8_from_neg11(crop)
            path = os.path.join(img_dir, 'roi_%s_tile%d_x1.png' % (kind, i))
            save_png(path, u8)
            panels.append({'src': rel(path, out_dir), 'w': u8.shape[1], 'h': u8.shape[0],
                           'cap': 'tile %d 原始预测 alpha=%.3f%s' % (
                               i, alpha, ' 主导' if i == dom else '')})
            btile = bundle_for(crop, roi_slice(gt_chw, box))
            tile_mags.append({
                'tile': i, 'mag': btile['edge_mag_pred'], 'fully_inside': True, 'alpha': alpha,
            })
        qinfo = analyze_queries(captured['rows'], kind, dom_span) if dom_span else {'n': 0}
        qinfo1 = analyze_queries(cap1['rows'], kind, dom_span) if dom_span else {'n': 0}
        cands = []
        if kind in ('edge', 'texture'):
            ref_u8 = u8_from_neg11(rc)
            for q in (qinfo.get('queries') or [])[:8]:
                if not q['positions']:
                    continue
                p0 = q['positions'][0]
                cy, cx = p0['gy'], p0['gx']
                y0c, x0c = max(0, cy - 16), max(0, cx - 16)
                crop = ref_u8[y0c:cy + 16, x0c:cx + 16]
                if crop.size == 0:
                    continue
                path = os.path.join(img_dir, 'cand_%s_%d.png' % (kind, q['query_i']))
                save_png(path, crop)
                cands.append({
                    'src': rel(path, out_dir),
                    'cap': 'q%d w=%.2f ent=%.2f 示意不是 Value' % (
                        q['query_i'], q['max_weight'], q['entropy']),
                })
        # alignment on this roi
        low_y = L.y_prime(chw_to_hwc01_clip(roi_slice(low_chw, box)))
        gt_y = L.y_prime(chw_to_hwc01_clip(roi_slice(gt_chw, box)))
        ref_y = L.y_prime(chw_to_hwc01_clip(roi_slice(rc, box)))
        align = {
            'low_gt': L.shift_search(low_y, gt_y),
            'ref_gt': L.shift_search(ref_y, gt_y),
            'low_ref': L.shift_search(low_y, ref_y),
        }
        svg = ''
        if kind == 'edge' and bundles['k4']['series']['gt']:
            svg = svg_profile(
                bundles['k4']['series']['gt'], bundles['k4']['series']['pred'],
                'K4 宽=%s GT 宽=%s；K1 宽=%s' % (
                    bundles['k4']['profile'].get('width_10_90'),
                    bundles['k4']['profile'].get('width_10_90_gt'),
                    bundles['k1']['profile'].get('width_10_90')))
        slim_bundles = {}
        for name, b in bundles.items():
            slim_bundles[name] = {k: v for k, v in b.items() if k != 'series'}
        roi_out[kind] = {
            'status': 'ok',
            'y0': box[0], 'x0': box[1], 'y1': box[2], 'x1': box[3],
            'panels': panels,
            'candidates': cands,
            'svg': svg,
            'k4': slim_bundles['k4'],
            'k1': slim_bundles['k1'],
            'base': slim_bundles['base'],
            'off': slim_bundles['off'],
            'low': slim_bundles['low'],
            'gt': slim_bundles['gt'],
            'ref': slim_bundles['ref_corrected'],
            'overlap_frac': overlap_frac,
            'disagree_mean': disagree,
            'dominant_tile': int(dom),
            'tile_mags': tile_mags,
            'queries_k4': {k: v for k, v in qinfo.items() if k != 'queries'},
            'queries_k1': {k: v for k, v in qinfo1.items() if k != 'queries'},
            'align_low_gt': align['low_gt'],
            'align_ref_gt': align['ref_gt'],
            'align_low_ref': align['low_ref'],
            'query_rows_k4': qinfo.get('queries') or [],
        }
        per_roi_series[kind] = slim_bundles

    # energy split on the full raw image
    energy = L.highpass_energy_split(
        np.transpose(base, (1, 2, 0)),
        np.transpose(recon['residual_chw'], (1, 2, 0)),
        np.transpose(y, (1, 2, 0)))
    # Unclipped [0, 1]. R01 = R/2. This is not the clipped PSNR path.
    decomp = L.grad_error_decomposition(
        np.transpose(L.to01(base), (1, 2, 0)),
        np.transpose(L.residual_to01(recon['residual_chw']), (1, 2, 0)),
        np.transpose(L.to01(gt_chw), (1, 2, 0)))

    result = {
        'dataset': rec['dataset'],
        'id': rec['id'],
        'hw': [int(h), int(w)],
        'psnr_k4': mk4['psnr_rgb'], 'ssim_k4': mk4['ssim_rgb'],
        'psnr_k1': mk1['psnr_rgb'], 'ssim_k1': mk1['ssim_rgb'],
        'psnr_base': mb['psnr_rgb'], 'ssim_base': mb['ssim_rgb'],
        'psnr_off': mo['psnr_rgb'], 'ssim_off': mo['ssim_rgb'],
        'overrun_k4': {k: mk4[k] for k in ('frac_lt0', 'frac_gt1', 'raw_min', 'raw_max')},
        'png_roundtrip_max': rt,
        'premise': premise,
        'resize': resize_info,
        'rc_mean_abs': rc_mean_abs,
        'rc_grad_ratio': rc_grad_ratio,
        'rc_interior_max_abs': recon.get('rc_interior_max_abs'),
        'recon_blend_max_abs': recon['blend_max_abs'],
        'recon_add_max_abs': recon['add_max_abs'],
        'direct_off_max_abs': direct_gap,
        'n_tiles': len(captured['tiles']),
        'log_gain_q01_q50_q99': log_q,
        'log_gain_clamp_frac': clamp_frac,
        'energy': energy,
        'grad_decomp': decomp,
        'rois': roi_out,
        'files': {k: files[k] for k in files},
        'native_hw': rec['native_hw'],
        'file_magic': {k: rec['files'][k]['magic'] for k in rec['files']},
        'checkpoint_epoch': int(raw['epoch']),
    }
    # free big arrays
    del captured, cap1, sr_cpu, sr1_cpu
    log('done %s %s psnr K4=%.3f K1=%.3f tiles=%d premise=%s' % (
        rec['dataset'], rec['id'], result['psnr_k4'], result['psnr_k1'],
        result['n_tiles'], result['premise']['ok']))
    side = os.path.join(img_dir, 'summary.json')
    with open(side, 'w') as f:
        json.dump(slim_for_disk(result), f, indent=2)
    return result


def slim_for_disk(result):
    out = json.loads(json.dumps(result, default=str))
    for roi in out.get('rois', {}).values():
        if isinstance(roi, dict):
            roi.pop('panels', None)
            roi.pop('svg', None)
            roi.pop('candidates', None)
            roi.pop('query_rows_k4', None)
    out.pop('files', None)
    return out


def refcorr_interior_gap(tiles, full_rc_chw, h, w, inset=2):
    """Max abs between a tile RefCorrection and the same pixels of the full-image one.

    The 3x3 local conv does not commute with cropping, so the comparison
    drops `inset` pixels at the tile border. None if no tile is fully inside.
    """
    gaps = []
    for t in tiles:
        if 'rc' not in t:
            continue
        y0, y1, x0, x1 = t['span']
        if y0 < 0 or x0 < 0 or y1 > h or x1 > w:
            continue
        if (y1 - y0) <= 2 * inset or (x1 - x0) <= 2 * inset:
            continue
        crop = full_rc_chw[:, y0:y1, x0:x1]
        if crop.shape != t['rc'].shape:
            continue
        a = t['rc'][:, inset:-inset, inset:-inset]
        b = crop[:, inset:-inset, inset:-inset]
        gaps.append(float(np.max(np.abs(a - b))))
    if not gaps:
        return None
    return float(max(gaps))


def compare_premise(cap4, cap1, full_rc):
    def mx(a, b):
        return float(np.max(np.abs(np.asarray(a) - np.asarray(b))))
    base = mx(cap4['stem']['base'].numpy(), cap1['stem']['base'].numpy())
    s_gaps, q_gaps, k_gaps, rc_gaps = [], [], [], []
    by1 = {tuple(t['span']): t for t in cap1['qk']}
    for t in cap4['qk']:
        o = by1.get(tuple(t['span']))
        if o is None:
            continue
        s_gaps.append(mx(t['S'].numpy(), o['S'].numpy()))
        if 'q' in t and 'q' in o:
            q_gaps.append(mx(t['q'].numpy(), o['q'].numpy()))
            k_gaps.append(mx(t['k'].numpy(), o['k'].numpy()))
    by1t = {tuple(t['span']): t for t in cap1['tiles']}
    for t in cap4['tiles']:
        o = by1t.get(tuple(t['span']))
        if o and 'rc' in t and 'rc' in o:
            rc_gaps.append(mx(t['rc'], o['rc']))
    def worst(xs):
        return None if not xs else float(max(xs))
    out = {
        'base_max_abs': base,
        'S_max_abs': worst(s_gaps),
        'query_max_abs': worst(q_gaps),
        'key_max_abs': worst(k_gaps),
        'refcorr_tile_max_abs': worst(rc_gaps),
        'n_qk_compared': len(q_gaps),
        'n_S_compared': len(s_gaps),
    }
    nums = [base, out['S_max_abs'], out['query_max_abs'], out['key_max_abs'],
            out['refcorr_tile_max_abs']]
    out['ok'] = all(v is not None and v <= L.PREMISE_TOL for v in nums)
    out['tol'] = L.PREMISE_TOL
    return out


def check_recon(captured, y, h, w):
    tiles = captured['tiles']
    ph, pw = captured['padded_hw']
    maps = L.tile_disagreement(tiles, ph, pw)
    blend = maps['blend'][:, :h, :w]
    blend_gap = float(np.max(np.abs(blend - y)))
    add_gaps = []
    rc_gaps = []
    for t in tiles:
        if t['base'] is None or t['residual'] is None:
            add_gaps.append(1e9)
            continue
        add_gaps.append(float(np.max(np.abs(t['pred'] - (t['base'] + t['residual'])))))
    # stitch residual
    rtiles = []
    for t in tiles:
        rtiles.append({'span': t['span'], 'pred': t['residual'], 'weight': t['weight']})
    rblend, _ = L.stitch_tiles(rtiles, ph, pw, channels=3)
    residual = rblend[:, :h, :w]
    base = captured['stem']['base'][0, :, :h, :w].numpy()
    add_full = float(np.max(np.abs(y - (base + residual))))
    # ref correction interior vs full-image correction, content region only
    # recorded later if rc present; here compare tile rc crop to nothing global
    # (global compare needs the unpadded full rc, done by caller via tiles if shapes match)
    if tiles and 'rc' in tiles[0]:
        # interior of first tile against itself is meaningless; store None here
        pass
    return {
        'blend_max_abs': blend_gap,
        'add_max_abs': float(max(add_gaps) if add_gaps else 1e9),
        'full_add_max_abs': add_full,
        'weight_min': float(maps['weight_sum'][:h, :w].min()),
        'maps': maps,
        'residual_chw': residual,
        'rc_interior_max_abs': None,
        'n_tiles_captured': len(tiles),
        'n_spans': captured['n_spans'],
    }


def run_v1(block, device, out_dir, count_forward):
    import torch
    from dataset.block_amend_lolv2 import BlockAmendEvalSet
    from model.tiled_infer import tiled_forward
    v1_ckpt = os.path.join(EXP, block['spec']['v1_run'], 'checkpoint_best_val_psnr.pt')
    rows = []
    if not os.path.isfile(v1_ckpt):
        rows.append({'dataset': block['dataset'], 'status': 'missing', 'path': v1_ckpt})
        return rows
    try:
        model, margs, raw = load_pack(v1_ckpt, device)
    except Exception as e:
        rows.append({'dataset': block['dataset'], 'status': 'load_failed', 'error': str(e)})
        return rows
    if str(raw.get('model_variant')) != 'csfi_lfca_v1':
        rows.append({'dataset': block['dataset'], 'status': 'unexpected_variant',
                     'variant': raw.get('model_variant')})
        del model
        return rows
    n = min(block['spec']['v1_n'], len(block['items']))
    for rec in block['items'][:n]:
        sample = BlockAmendEvalSet([{
            'id': rec['id'], 'low': rec['low'], 'normal': rec['normal'], 'ref': rec['ref'],
        }])[0]
        lr = sample['LR'].unsqueeze(0).to(device)
        with torch.no_grad():
            count_forward()
            sr = tiled_forward(
                model, lr, sample['LR_sr'].unsqueeze(0).to(device),
                sample['Ref'].unsqueeze(0).to(device),
                sample['Ref_sr'].unsqueeze(0).to(device),
                tile_size=margs.tile_size, overlap=margs.tile_overlap,
                apply_illum=True, apply_ref_illum=True).detach().float().cpu()
        y = sr[0].numpy()
        gt = sample['HR'].numpy()
        m = clipped_metrics(y, gt)
        edge = next((r for r in rec['roi']['rois'] if r['kind'] == 'edge' and r.get('status') == 'ok'), None)
        mag_ratio = None
        if edge:
            box = (edge['y0'], edge['x0'], edge['y1'], edge['x1'])
            b = bundle_for(roi_slice(y, box), roi_slice(gt, box))
            mag_ratio = b['edge_mag_ratio']
            u8 = u8_from_neg11(roi_slice(y, box))
            path = os.path.join(out_dir, 'images', rec['dataset'], rec['id'], 'roi_edge_v1_x1.png')
            save_png(path, u8)
            save_png(os.path.join(out_dir, 'images', rec['dataset'], rec['id'], 'full_v1.png'),
                     u8_from_neg11(y))
        rows.append({
            'dataset': rec['dataset'], 'id': rec['id'], 'status': 'ok',
            'epoch': int(raw['epoch']), 'best_epoch': int(raw['best_epoch']),
            'variant': raw.get('model_variant'),
            'psnr': m['psnr_rgb'], 'ssim': m['ssim_rgb'],
            'edge_mag_ratio_vs_gt': mag_ratio,
            'note': 'v1 gain head and matcher differ from v2; not a top-k attribution',
        })
        log('v1 %s %s psnr=%.3f' % (rec['dataset'], rec['id'], m['psnr_rgb']))
    del model
    torch.cuda.empty_cache()
    return rows


def v1_note(rows):
    if not rows:
        return '没有跑 v1。'
    ok = [r for r in rows if r.get('status') == 'ok']
    bad = [r for r in rows if r.get('status') != 'ok']
    bits = ['v1 用各自内部验证 best，不用 Test 高点，也不把 v1 权重载入 v2。']
    if bad:
        bits.append('未能使用的：%s。' % json.dumps(bad, ensure_ascii=False)[:500])
    if not ok:
        return ' '.join(bits) + ' 没有可用的 v1 输出。'
    bits.append('每个数据集只跑了哈希序的前 2 张。')
    for r in ok:
        bits.append('%s/%s epoch %s PSNR %.3f 边缘幅度/GT=%s。' % (
            r['dataset'], r['id'], r['epoch'], r['psnr'],
            'n/a' if r['edge_mag_ratio_vs_gt'] is None else '%.3f' % r['edge_mag_ratio_vs_gt']))
    bits.append('增益头、匹配方式和训练权重都不同，不能把 v1/v2 的差别单独归因于 Top-k。')
    return ' '.join(bits)


def choose_next(report_text):
    # The report table is the evidence. Keep the next step smaller than a new project.
    if 'Top-k混合是否与变软相关 | 支持' in report_text:
        return ('下一步只需要在同一批固定 ROI 上，把已经导出的 K4/K1 边缘剖面和候选权重对着看，'
                '确认变软的是 GT 上那条边缘，而不是噪声。不要把匹配改成 top-1，也不要加新模块。')
    if '主干残差是否压制正确细节 | 支持' in report_text:
        return ('下一步只核对残差高通在那几个「误差变大」的边缘 ROI 上是否把 base 里与 GT 同向的梯度抵消掉。'
                '不要改 loss，也不要重训。')
    if 'tile融合是否加重平滑 | 支持' in report_text:
        return ('下一步只沿那几条被融合拉宽的边缘，对照每个 tile 自己的剖面。'
                '不要改 tile 或 overlap，那会同时改变匹配范围。')
    if 'Ref预处理是否丢失细节 | 确认' in report_text:
        return ('下一步只把发生缩放的那几张，用同一 ROI 对照原 Ref 和线性缩放后的 Ref。'
                '不要改参考文件。缩放还没有被证明就是输出发软的原因。')
    if '导出/显示是否造成平滑 | 确认' in report_text:
        return ('下一步只修导出路径上被核对出来的那一处尺寸变化，并用同一 raw 预测的 PNG 回读作为验收。'
                '不要重训。')
    return ('这次没有把平滑收成一个机制。已基本排除的是：正式 PNG 导出函数里的缩放、'
            '以及在前提通过时把 K4/K1 的差别说成 stem 或 S 变了。'
            '还缺的是用户那张样图的确定来源；在没有指定文件之前，不要用这批内部验证图代替它。'
            '不要接着训练，也不要扫温度或 k。')


def extract_table(text):
    lines = []
    on = False
    for line in text.splitlines():
        if line.startswith('| 问题'):
            on = True
        if on:
            lines.append(line)
            if line.startswith('| 监督'):
                break
    return '\n'.join(lines)


def write_tables(out_dir, images, v1_rows):
    img_rows = []
    roi_rows = []
    top_rows = []
    mix_rows = []
    base_rows = []
    tile_rows = []
    align_rows = []
    for im in images:
        img_rows.append({
            'dataset': im['dataset'], 'id': im['id'], 'h': im['hw'][0], 'w': im['hw'][1],
            'psnr_k4': im['psnr_k4'], 'ssim_k4': im['ssim_k4'],
            'psnr_k1': im['psnr_k1'], 'ssim_k1': im['ssim_k1'],
            'psnr_base': im['psnr_base'], 'ssim_base': im['ssim_base'],
            'psnr_off': im['psnr_off'], 'ssim_off': im['ssim_off'],
            'frac_gt1': im['overrun_k4']['frac_gt1'],
            'raw_max': im['overrun_k4']['raw_max'],
            'png_roundtrip_max': im['png_roundtrip_max'],
            'premise_ok': im['premise']['ok'],
            'premise_base': im['premise']['base_max_abs'],
            'premise_S': im['premise']['S_max_abs'],
            'premise_query': im['premise']['query_max_abs'],
            'recon_blend': im['recon_blend_max_abs'],
            'recon_add': im['recon_add_max_abs'],
            'direct_off': im['direct_off_max_abs'],
            'ref_resized': im['resize'].get('resized'),
            'ref_drop': im['resize'].get('drop'),
            'rc_mean_abs': im['rc_mean_abs'],
            'rc_grad_ratio': im['rc_grad_ratio'],
            'clamp_frac': im['log_gain_clamp_frac'],
            'n_tiles': im['n_tiles'],
            'file_magic_low': im['file_magic']['low'],
            'file_magic_ref': im['file_magic']['ref'],
        })
        base_rows.append({
            'dataset': im['dataset'], 'id': im['id'],
            'hp_identity_max_abs': im['energy']['identity_max_abs'],
            'hp_cross': im['energy']['cross'],
            'hp_e_base': im['energy']['e_base'],
            'hp_e_resid': im['energy']['e_resid'],
            'grad_delta': im['grad_decomp']['delta'],
            'grad_cross': im['grad_decomp']['cross'],
            'grad_algebra_gap': im['grad_decomp']['algebra_gap'],
            'log_gain_q01': im['log_gain_q01_q50_q99'][0],
            'log_gain_q50': im['log_gain_q01_q50_q99'][1],
            'log_gain_q99': im['log_gain_q01_q50_q99'][2],
            'clamp_frac': im['log_gain_clamp_frac'],
        })
        for kind, roi in im['rois'].items():
            if roi.get('status') != 'ok':
                roi_rows.append({
                    'dataset': im['dataset'], 'id': im['id'], 'roi': kind,
                    'status': 'failed', 'reason': roi.get('reason'),
                })
                continue
            roi_rows.append({
                'dataset': im['dataset'], 'id': im['id'], 'roi': kind, 'status': 'ok',
                'y0': roi['y0'], 'x0': roi['x0'], 'y1': roi['y1'], 'x1': roi['x1'],
                'k4_grad_err': roi['k4']['grad_err_edge'],
                'k1_grad_err': roi['k1']['grad_err_edge'],
                'base_grad_err': roi['base']['grad_err_edge'],
                'off_grad_err': roi['off']['grad_err_edge'],
                'k4_mag_ratio': roi['k4']['edge_mag_ratio'],
                'k1_mag_ratio': roi['k1']['edge_mag_ratio'],
                'base_mag_ratio': roi['base']['edge_mag_ratio'],
                'k4_mag': roi['k4']['edge_mag_pred'],
                'k1_mag': roi['k1']['edge_mag_pred'],
                'base_mag': roi['base']['edge_mag_pred'],
                'gt_mag': roi['k4']['edge_mag_gt'],
                'k4_width': roi['k4']['profile'].get('width_10_90'),
                'k1_width': roi['k1']['profile'].get('width_10_90'),
                'gt_width': roi['k4']['profile'].get('width_10_90_gt'),
                'width_status': roi['k4']['profile'].get('status'),
                'width_reason': roi['k4']['profile'].get('reason'),
                'flat_resid_std_k4': roi['k4']['flat_resid_std'],
                'overlap_frac': roi.get('overlap_frac'),
                'disagree_mean': roi.get('disagree_mean'),
            })
            q = roi.get('queries_k4') or {}
            top_rows.append({
                'dataset': im['dataset'], 'id': im['id'], 'roi': kind,
                'n': q.get('n'), 'entropy': q.get('entropy_mean'),
                'eff_count': q.get('eff_count_mean'),
                'max_weight': q.get('max_weight_mean'),
                'margin': q.get('margin_mean'),
                'distance': q.get('distance_mean'),
                'k1_entropy': (roi.get('queries_k1') or {}).get('entropy_mean'),
            })
            for scale in ('lv1', 'lv2', 'lv3'):
                mix_rows.append({
                    'dataset': im['dataset'], 'id': im['id'], 'roi': kind, 'scale': scale,
                    'ratio_mean': q.get('cancel_%s_ratio_mean' % scale),
                    'diff_mean': q.get('cancel_%s_diff_mean' % scale),
                    'low_info_frac': q.get('cancel_%s_low_frac' % scale),
                })
            for qrow in roi.get('query_rows_k4') or []:
                for scale in ('lv1', 'lv2', 'lv3'):
                    c = qrow['cancel'][scale]
                    mix_rows.append({
                        'dataset': im['dataset'], 'id': im['id'], 'roi': kind,
                        'scale': scale, 'query_i': qrow['query_i'],
                        'ratio': c['ratio'], 'diff': c['diff'], 'low_info': c['low_info'],
                        'entropy': qrow['entropy'], 'max_weight': qrow['max_weight'],
                        'margin': qrow['margin_s1_s2'],
                    })
            tile_rows.append({
                'dataset': im['dataset'], 'id': im['id'], 'roi': kind,
                'overlap_frac': roi.get('overlap_frac'),
                'disagree_mean': roi.get('disagree_mean'),
                'dominant_tile': roi.get('dominant_tile'),
                'tile_mags': json.dumps(roi.get('tile_mags'), ensure_ascii=False),
            })
            for key in ('align_low_gt', 'align_ref_gt', 'align_low_ref'):
                al = roi.get(key) or {}
                align_rows.append({
                    'dataset': im['dataset'], 'id': im['id'], 'roi': kind, 'pair': key,
                    'status': al.get('status'), 'peak': al.get('peak_corr'),
                    'second': al.get('second_corr'), 'margin': al.get('margin'),
                    'dy': al.get('dy'), 'dx': al.get('dx'),
                    'texture_energy': al.get('texture_energy'),
                    'reason': al.get('reason'),
                })
    write_csv(os.path.join(out_dir, 'per_image_metrics.csv'), img_rows, list(img_rows[0].keys()) if img_rows else ['id'])
    fields = ['dataset', 'id', 'roi', 'status', 'reason', 'y0', 'x0', 'y1', 'x1',
              'k4_grad_err', 'k1_grad_err', 'base_grad_err', 'off_grad_err',
              'k4_mag_ratio', 'k1_mag_ratio', 'base_mag_ratio', 'k4_mag', 'k1_mag',
              'base_mag', 'gt_mag', 'k4_width', 'k1_width', 'gt_width',
              'width_status', 'width_reason', 'flat_resid_std_k4', 'overlap_frac', 'disagree_mean']
    write_csv(os.path.join(out_dir, 'per_roi_metrics.csv'), roi_rows, fields)
    write_csv(os.path.join(out_dir, 'topk_candidate_stats.csv'), top_rows,
              ['dataset', 'id', 'roi', 'n', 'entropy', 'eff_count', 'max_weight', 'margin', 'distance', 'k1_entropy'])
    write_csv(os.path.join(out_dir, 'feature_mix_cancellation.csv'), mix_rows,
              ['dataset', 'id', 'roi', 'scale', 'query_i', 'ratio_mean', 'diff_mean',
               'low_info_frac', 'ratio', 'diff', 'low_info', 'entropy', 'max_weight', 'margin'])
    write_csv(os.path.join(out_dir, 'base_residual_stats.csv'), base_rows, list(base_rows[0].keys()) if base_rows else ['id'])
    write_csv(os.path.join(out_dir, 'tile_consistency.csv'), tile_rows,
              ['dataset', 'id', 'roi', 'overlap_frac', 'disagree_mean', 'dominant_tile', 'tile_mags'])
    write_csv(os.path.join(out_dir, 'input_alignment_checks.csv'), align_rows,
              ['dataset', 'id', 'roi', 'pair', 'status', 'peak', 'second', 'margin', 'dy', 'dx', 'texture_energy', 'reason'])
    if v1_rows:
        write_csv(os.path.join(out_dir, 'v1_historical.csv'), v1_rows,
                  sorted({k for r in v1_rows for k in r}))


if __name__ == '__main__':
    run(sys.argv[1:])
