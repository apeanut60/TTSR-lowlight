"""Pure helpers for the fixed-weight oversmoothing audit.

No model import. Image metrics stay in the caller's chosen domain:
raw [-1, 1], clipped [0, 1], and uint8 PNG are never mixed inside one number.
"""
from __future__ import annotations

import hashlib
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

PROTOCOL_ID = 'oversmooth_v1'
ROI_WIN = 64
ROI_STRIDE = 32
ROI_BORDER = 8
GRAD_MARGIN = 3
SAT_LO = 0.02
SAT_HI = 0.98
# Fixed display scales. Not fit per panel.
HP_DISPLAY_LIMIT = 0.20
DIV_DISPLAY_VMAX = 0.01
ZOOM = 4
QUERY_PER_ROI = 8
SHIFT_RADIUS = 4

# ROI acceptance. Chosen from the GT rule, not from a model output.
# Direction gate is strict. Strength uses the mean of the top 10% Sobel
# magnitudes inside the window, because a thin edge is diluted by a 64x64 mean.
EDGE_CONS_MIN = 0.55
EDGE_PEAK_MIN = 0.04
EDGE_VALID_MIN = 0.50
TEXTURE_VAR_MIN = 2.0e-4
TEXTURE_CONS_MAX = 0.70
FLAT_VAR_MAX = 2.0e-4
FLAT_MAG_MAX = 0.015
IOU_EXCLUDE = 0.25

RECON_TOL = 1e-4
PREMISE_TOL = 1e-5
TRACE_TOL = 1e-4
LOW_INFO_ENERGY = 1e-8
# Predeclared votes. A single ROI never decides the table by itself.
VOTE_FRACTION = 0.70
SOFT_MAG_RATIO = 0.90
WIDER_PX = 1.0


def sha256_file(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def file_magic(path: str) -> str:
    with open(path, 'rb') as f:
        b = f.read(16)
    if b.startswith(b'\x89PNG\r\n\x1a\n'):
        return 'png'
    if b.startswith(b'\xff\xd8\xff'):
        return 'jpeg'
    if b.startswith(b'GIF8'):
        return 'gif'
    if b.startswith(b'RIFF') and b[8:12] == b'WEBP':
        return 'webp'
    return 'unknown:' + b[:8].hex()


def sample_sort_key(dataset: str, sample_id: str) -> str:
    text = '%s|%s|%s' % (PROTOCOL_ID, dataset, sample_id)
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def select_samples(dataset: str, ids: Sequence[str], n: int) -> List[str]:
    ranked = sorted(ids, key=lambda s: sample_sort_key(dataset, s))
    return list(ranked[: int(n)])


def y_prime(rgb01: np.ndarray) -> np.ndarray:
    """RGB-weighted description, not linear radiance. rgb01 is HWC in [0, 1]."""
    x = np.asarray(rgb01, dtype=np.float64)
    return 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]


def _sobel_kernels():
    gx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64) / 8.0
    return gx, gx.T.copy()


def sobel(y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sobel / 8 with zero border. Callers drop GRAD_MARGIN pixels."""
    import cv2
    gx_k, gy_k = _sobel_kernels()
    gx = cv2.filter2D(np.asarray(y, dtype=np.float64), -1, gx_k,
                      borderType=cv2.BORDER_CONSTANT)
    gy = cv2.filter2D(np.asarray(y, dtype=np.float64), -1, gy_k,
                      borderType=cv2.BORDER_CONSTANT)
    return gx, gy, np.hypot(gx, gy)


def binomial5() -> np.ndarray:
    k = np.array([1, 4, 6, 4, 1], dtype=np.float64)
    w = np.outer(k, k)
    return w / w.sum()


def blur5(img: np.ndarray) -> np.ndarray:
    """Separable-equivalent 5x5 binomial lowpass. img is HW or HWC."""
    import cv2
    k = binomial5()
    x = np.asarray(img, dtype=np.float64)
    if x.ndim == 2:
        return cv2.filter2D(x, -1, k, borderType=cv2.BORDER_REFLECT_101)
    out = np.empty_like(x)
    for c in range(x.shape[-1]):
        out[..., c] = cv2.filter2D(x[..., c], -1, k, borderType=cv2.BORDER_REFLECT_101)
    return out


def highpass(img: np.ndarray) -> np.ndarray:
    return np.asarray(img, dtype=np.float64) - blur5(img)


def interior(img: np.ndarray, margin: int) -> np.ndarray:
    if margin <= 0:
        return img
    return img[margin:-margin, margin:-margin]


def weighted_consistency(gx: np.ndarray, gy: np.ndarray) -> float:
    mag = np.hypot(gx, gy)
    denom = float(mag.sum())
    if denom <= 1e-12:
        return 0.0
    return float(np.hypot(gx.sum(), gy.sum()) / denom)


def _window_iou(a, b) -> float:
    ay0, ax0, ay1, ax1 = a
    by0, bx0, by1, bx1 = b
    iy0, ix0 = max(ay0, by0), max(ax0, bx0)
    iy1, ix1 = min(ay1, by1), min(ax1, bx1)
    inter = max(0, iy1 - iy0) * max(0, ix1 - ix0)
    area_a = max(0, ay1 - ay0) * max(0, ax1 - ax0)
    area_b = max(0, by1 - bx0) * max(0, by1 - by0)
    # fix area_b
    area_b = max(0, by1 - by0) * max(0, bx1 - bx0)
    union = area_a + area_b - inter
    if union <= 0:
        return 0.0
    return inter / union


def _sat_mask(rgb01: np.ndarray) -> np.ndarray:
    return np.any((rgb01 < SAT_LO) | (rgb01 > SAT_HI), axis=-1)


def choose_rois(gt_uint8: np.ndarray) -> Dict:
    """Fix ROIs from GT only. Does not read a prediction.

    Returns up to three windows: edge, texture, flat. A category that fails
    its predeclared gate is recorded with status 'failed' and is not invented.
    """
    gt = np.asarray(gt_uint8)
    if gt.ndim == 2:
        gt = np.stack([gt] * 3, axis=-1)
    gt = gt[..., :3]
    if gt.dtype != np.uint8:
        raise ValueError('choose_rois expects uint8 GT, got %s' % gt.dtype)
    rgb = gt.astype(np.float64) / 255.0
    y = y_prime(rgb)
    gx, gy, mag = sobel(y)
    sat = _sat_mask(rgb)
    h, w = y.shape
    win = int(ROI_WIN)
    if min(h, w) < win + 2 * ROI_BORDER:
        win = int(min(h, w) - 2 * ROI_BORDER)
        win = max(win, 0)
    rule = (
        'GT Y\' Sobel/8. Edge candidates must have magnitude-weighted direction '
        'consistency>=%.2f and mean of the top 10%% |grad|>=%.3f; among those, '
        'maximize that peak strength times consistency. Texture maximizes '
        'variance * (1-consistency), excluding the edge window. Flat minimizes '
        'variance. Texture var>=%.1e cons<=%.2f; flat var<=%.1e mag<=%.3f. '
        'Window %d stride %d border %d. No model output is an input.'
        % (EDGE_CONS_MIN, EDGE_PEAK_MIN, TEXTURE_VAR_MIN, TEXTURE_CONS_MAX,
           FLAT_VAR_MAX, FLAT_MAG_MAX, win, ROI_STRIDE, ROI_BORDER))
    out = {
        'rule': rule,
        'image_hw': [int(h), int(w)],
        'window': int(win),
        'rois': [],
    }
    if win < 16:
        out['rois'] = [{
            'kind': 'edge', 'status': 'failed',
            'reason': 'image smaller than 16px usable window',
        }]
        return out

    cands = []
    y_starts = list(range(ROI_BORDER, h - win - ROI_BORDER + 1, ROI_STRIDE))
    x_starts = list(range(ROI_BORDER, w - win - ROI_BORDER + 1, ROI_STRIDE))
    if not y_starts:
        y_starts = [max(0, (h - win) // 2)]
    if not x_starts:
        x_starts = [max(0, (w - win) // 2)]
    for y0 in y_starts:
        for x0 in x_starts:
            y1, x1 = y0 + win, x0 + win
            m = ~sat[y0:y1, x0:x1]
            # Drop the derivative frame inside the window.
            m[:GRAD_MARGIN, :] = False
            m[-GRAD_MARGIN:, :] = False
            m[:, :GRAD_MARGIN] = False
            m[:, -GRAD_MARGIN:] = False
            valid = float(m.mean()) if m.size else 0.0
            gxs = gx[y0:y1, x0:x1][m]
            gys = gy[y0:y1, x0:x1][m]
            mags = mag[y0:y1, x0:x1][m]
            if gxs.size < 16:
                cons, mean_mag, peak_mag = 0.0, 0.0, 0.0
            else:
                cons = weighted_consistency(gxs, gys)
                mean_mag = float(mags.mean())
                peak_mag = float(np.mean(np.partition(mags, int(mags.size * 0.9))[int(mags.size * 0.9):]))
            var = float(y[y0:y1, x0:x1].var())
            cands.append({
                'y0': int(y0), 'x0': int(x0), 'y1': int(y1), 'x1': int(x1),
                'valid_frac': valid, 'consistency': cons,
                'mean_mag': mean_mag, 'peak_mag': peak_mag, 'variance': var,
            })

    def box(c):
        return (c['y0'], c['x0'], c['y1'], c['x1'])

    def far(c, chosen):
        return all(_window_iou(box(c), box(p)) < IOU_EXCLUDE for p in chosen)

    chosen = []

    eligible = [c for c in cands if c['valid_frac'] >= EDGE_VALID_MIN]
    passing = [c for c in eligible
               if c['consistency'] >= EDGE_CONS_MIN and c['peak_mag'] >= EDGE_PEAK_MIN]
    passing.sort(key=lambda c: -(c['peak_mag'] * c['consistency']))
    if passing:
        best = passing[0]
        rec = dict(best)
        rec['kind'] = 'edge'
        rec['status'] = 'ok'
        rec['reason'] = ''
        out['rois'].append(rec)
        chosen.append(best)
    else:
        fallback = sorted(eligible, key=lambda c: -(c['peak_mag'] * c['consistency']))
        rec = dict(fallback[0]) if fallback else {'kind': 'edge'}
        rec['kind'] = 'edge'
        rec['status'] = 'failed'
        if not fallback:
            rec['reason'] = 'no window with valid_frac>=%.2f' % EDGE_VALID_MIN
        else:
            rec['reason'] = (
                'no window with cons>=%.2f and peak_mag>=%.3f; '
                'closest cons=%.3f peak=%.4f mean=%.4f' % (
                    EDGE_CONS_MIN, EDGE_PEAK_MIN, fallback[0]['consistency'],
                    fallback[0]['peak_mag'], fallback[0]['mean_mag']))
        out['rois'].append(rec)

    tex_pool = [c for c in cands
                if c['valid_frac'] >= EDGE_VALID_MIN and far(c, chosen)]
    tex_pool.sort(key=lambda c: -(c['variance'] * (1.0 - c['consistency'])))
    if not tex_pool:
        out['rois'].append({
            'kind': 'texture', 'status': 'failed',
            'reason': 'no remaining window',
        })
    else:
        best = tex_pool[0]
        ok = (best['variance'] >= TEXTURE_VAR_MIN
              and best['consistency'] <= TEXTURE_CONS_MAX)
        rec = dict(best)
        rec['kind'] = 'texture'
        rec['status'] = 'ok' if ok else 'failed'
        rec['reason'] = '' if ok else (
            'best window var=%.3e cons=%.3f outside texture gate' % (
                best['variance'], best['consistency']))
        out['rois'].append(rec)
        if ok:
            chosen.append(best)

    flat_pool = [c for c in cands
                 if c['valid_frac'] >= EDGE_VALID_MIN and far(c, chosen)]
    flat_pool.sort(key=lambda c: (c['variance'], c['mean_mag']))
    if not flat_pool:
        out['rois'].append({
            'kind': 'flat', 'status': 'failed',
            'reason': 'no remaining window',
        })
    else:
        best = flat_pool[0]
        ok = best['variance'] <= FLAT_VAR_MAX and best['mean_mag'] <= FLAT_MAG_MAX
        rec = dict(best)
        rec['kind'] = 'flat'
        rec['status'] = 'ok' if ok else 'failed'
        rec['reason'] = '' if ok else (
            'least-varied window var=%.3e mag=%.4f is not flat by the gate' % (
                best['variance'], best['mean_mag']))
        out['rois'].append(rec)
    return out


def query_cells(roi: Dict, per_roi: int = QUERY_PER_ROI) -> List[Dict]:
    """Evenly spaced lv3 cells whose centers lie inside the ROI.

    Global lv3 coordinate (qy, qx) has its 4x4 cell center at (4*qy+2, 4*qx+2).
    Positions are a function of the ROI box only.
    """
    if roi.get('status') != 'ok':
        return []
    y0, x0, y1, x1 = roi['y0'], roi['x0'], roi['y1'], roi['x1']
    cells = []
    qy0 = int(math.ceil((y0 - 2) / 4.0))
    qy1 = int(math.floor((y1 - 1 - 2) / 4.0))
    qx0 = int(math.ceil((x0 - 2) / 4.0))
    qx1 = int(math.floor((x1 - 1 - 2) / 4.0))
    for qy in range(qy0, qy1 + 1):
        for qx in range(qx0, qx1 + 1):
            cy, cx = 4 * qy + 2, 4 * qx + 2
            if y0 <= cy < y1 and x0 <= cx < x1:
                cells.append({'qy': int(qy), 'qx': int(qx),
                              'cy': int(cy), 'cx': int(cx)})
    if not cells:
        return []
    n = min(int(per_roi), len(cells))
    if n == len(cells):
        picked = cells
    else:
        idx = np.linspace(0, len(cells) - 1, n)
        use = sorted(set(int(round(i)) for i in idx))
        picked = [cells[i] for i in use]
    for i, c in enumerate(picked):
        c['query_i'] = int(i)
    return picked


def valid_mask(rgb01: np.ndarray, margin: int = GRAD_MARGIN) -> np.ndarray:
    sat = _sat_mask(np.asarray(rgb01, dtype=np.float64))
    m = ~sat
    if margin > 0 and m.shape[0] > 2 * margin and m.shape[1] > 2 * margin:
        m = m.copy()
        m[:margin, :] = False
        m[-margin:, :] = False
        m[:, :margin] = False
        m[:, -margin:] = False
    return m


def edge_mask_from_gt(gt_rgb01: np.ndarray, percentile: float = 75.0) -> np.ndarray:
    """GT edge pixels inside a crop. Shared by every mode."""
    y = y_prime(gt_rgb01)
    _, _, mag = sobel(y)
    base = valid_mask(gt_rgb01)
    if int(base.sum()) < 16:
        return base & False
    thr = float(np.percentile(mag[base], percentile))
    return base & (mag >= thr)


def flat_mask_from_gt(gt_rgb01: np.ndarray, percentile: float = 25.0) -> np.ndarray:
    y = y_prime(gt_rgb01)
    _, _, mag = sobel(y)
    base = valid_mask(gt_rgb01)
    if int(base.sum()) < 16:
        return base & False
    thr = float(np.percentile(mag[base], percentile))
    return base & (mag <= thr)


def _mean_where(v: np.ndarray, mask: np.ndarray) -> Optional[float]:
    if int(mask.sum()) < 16:
        return None
    return float(v[mask].mean())


def gradient_bundle(pred01: np.ndarray, gt01: np.ndarray) -> Dict:
    """pred01/gt01 are HWC RGB in [0, 1] (already clipped or not, caller's choice).

    The bundle itself does not clip. Pass the domain you mean.
    """
    py, gy = y_prime(pred01), y_prime(gt01)
    pgx, pgy, pmag = sobel(py)
    ggx, ggy, gmag = sobel(gy)
    em = edge_mask_from_gt(gt01)
    fm = flat_mask_from_gt(gt01)
    err = np.hypot(pgx - ggx, pgy - ggy)
    denom = np.hypot(pmag, 0) * 0 + (pmag * gmag)
    # direction cosine where both gradients exist
    dot = pgx * ggx + pgy * ggy
    cos = dot / (pmag * gmag + 1e-12)
    gmag_m = _mean_where(gmag, em)
    pmag_m = _mean_where(pmag, em)
    ratio = None if gmag_m is None or gmag_m < 1e-8 or pmag_m is None else pmag_m / gmag_m
    hp = highpass(py)
    return {
        'grad_err_edge': _mean_where(err, em),
        'dir_cos_edge': _mean_where(cos, em),
        'edge_mag_pred': pmag_m,
        'edge_mag_gt': gmag_m,
        'edge_mag_ratio': None if ratio is None else float(ratio),
        'edge_pixels': int(em.sum()),
        'flat_resid_std': None if int(fm.sum()) < 16 else float((py - gy)[fm].std()),
        'flat_hp_std': None if int(fm.sum()) < 16 else float(hp[fm].std()),
        'flat_pixels': int(fm.sum()),
        'y_std': float(py.std()),
    }


def edge_profile(pred_y: np.ndarray, gt_y: np.ndarray, gx: np.ndarray,
                 gy: np.ndarray, mask: np.ndarray) -> Dict:
    """10-90% width along the dominant GT normal. N/A unless one transition."""
    nan = {
        'status': 'na', 'width_10_90': None, 'peak_offset': None,
        'reason': '', 'angle_deg': None,
    }
    if int(mask.sum()) < 16:
        nan['reason'] = 'too few valid pixels'
        return nan
    cons = weighted_consistency(gx[mask], gy[mask])
    if cons < 0.55:
        nan['reason'] = 'direction consistency %.3f < 0.55' % cons
        nan['angle_deg'] = None
        return nan
    vx = float(gx[mask].sum())
    vy = float(gy[mask].sum())
    norm = math.hypot(vx, vy) + 1e-12
    vx, vy = vx / norm, vy / norm
    h, w = gt_y.shape
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    half = int(min(h, w) // 2 - 1)
    if half < 8:
        nan['reason'] = 'roi too small for a profile'
        return nan
    ts = np.arange(-half, half + 1, dtype=np.float64)
    ys = cy + ts * vy
    xs = cx + ts * vx
    if ys.min() < 0 or xs.min() < 0 or ys.max() > h - 1 or xs.max() > w - 1:
        nan['reason'] = 'profile leaves the roi'
        return nan

    def sample(img):
        # bilinear
        y0 = np.floor(ys).astype(np.int32)
        x0 = np.floor(xs).astype(np.int32)
        y1 = np.clip(y0 + 1, 0, h - 1)
        x1 = np.clip(x0 + 1, 0, w - 1)
        wy = ys - y0
        wx = xs - x0
        v00 = img[y0, x0]
        v01 = img[y0, x1]
        v10 = img[y1, x0]
        v11 = img[y1, x1]
        return ((1 - wy) * (1 - wx) * v00 + (1 - wy) * wx * v01
                + wy * (1 - wx) * v10 + wy * wx * v11)

    gp = sample(gt_y)
    pp = sample(pred_y)
    d = np.diff(gp)
    pos = float(np.clip(d, 0, None).sum())
    neg = float(np.clip(-d, 0, None).sum())
    tot = pos + neg + 1e-12
    if min(pos, neg) / tot > 0.30:
        nan['reason'] = 'profile has two opposing ramps'
        nan['angle_deg'] = float(math.degrees(math.atan2(vy, vx)))
        return nan
    if float(np.max(np.abs(d))) < 2.0 * float(np.median(np.abs(d)) + 1e-12):
        nan['reason'] = 'no dominant single step'
        nan['angle_deg'] = float(math.degrees(math.atan2(vy, vx)))
        return nan

    def width(profile):
        lo, hi = float(np.min(profile)), float(np.max(profile))
        if hi - lo < 0.02:
            return None
        a, b = lo + 0.1 * (hi - lo), lo + 0.9 * (hi - lo)
        if profile[-1] < profile[0]:
            a, b = b, a
        # first crossing of the lower level, then the upper, in profile order
        if profile[-1] >= profile[0]:
            i0 = int(np.argmax(profile >= min(a, b)))
            i1 = int(np.argmax(profile >= max(a, b)))
        else:
            i0 = int(np.argmax(profile <= max(a, b)))
            i1 = int(np.argmax(profile <= min(a, b)))
        if i1 <= i0:
            return None
        return float(i1 - i0)

    peak = int(np.argmax(np.abs(d)))
    return {
        'status': 'ok',
        'width_10_90': width(pp),
        'width_10_90_gt': width(gp),
        'peak_offset': int(peak - half),
        'reason': '',
        'angle_deg': float(math.degrees(math.atan2(vy, vx))),
        'gt_profile': [float(v) for v in gp],
        'pred_profile': [float(v) for v in pp],
    }


def shift_search(src_y: np.ndarray, dst_y: np.ndarray, radius: int = SHIFT_RADIUS) -> Dict:
    """±radius shift of dst against src on normalized Sobel fields.

    A displacement clue only. Low peak margin is inconclusive.
    """
    sgx, sgy, sm = sobel(src_y)
    dgx, dgy, dm = sobel(dst_y)
    h, w = src_y.shape
    m = GRAD_MARGIN
    scores = []
    energy_src = float(sm[m:h - m, m:w - m].mean()) if h > 2 * m and w > 2 * m else 0.0
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            y0s = m + max(dy, 0)
            y1s = h - m + min(dy, 0)
            x0s = m + max(dx, 0)
            x1s = w - m + min(dx, 0)
            y0d, x0d = y0s - dy, x0s - dx
            y1d, x1d = y1s - dy, x1s - dx
            if y1s - y0s < 8 or x1s - x0s < 8:
                continue
            a = np.concatenate([
                sgx[y0s:y1s, x0s:x1s].ravel(),
                sgy[y0s:y1s, x0s:x1s].ravel()])
            b = np.concatenate([
                dgx[y0d:y1d, x0d:x1d].ravel(),
                dgy[y0d:y1d, x0d:x1d].ravel()])
            a = a - a.mean()
            b = b - b.mean()
            na = float(np.linalg.norm(a))
            nb = float(np.linalg.norm(b))
            corr = float(a.dot(b) / (na * nb + 1e-12))
            scores.append((corr, int(dy), int(dx)))
    scores.sort(key=lambda t: -t[0])
    if not scores:
        return {'status': 'inconclusive', 'reason': 'no overlap',
                'texture_energy': energy_src}
    peak, pdy, pdx = scores[0]
    second = scores[1][0] if len(scores) > 1 else -1.0
    margin = peak - second
    status = 'ok'
    reason = ''
    if energy_src < 0.01 or peak < 0.25 or margin < 0.05:
        status = 'inconclusive'
        reason = 'peak=%.3f second=%.3f energy=%.4f' % (peak, second, energy_src)
    return {
        'status': status,
        'reason': reason,
        'peak_corr': peak,
        'second_corr': second,
        'margin': margin,
        'dy': pdy,
        'dx': pdx,
        'texture_energy': energy_src,
    }


def highpass_energy_split(base, resid, out, margin: int = 2) -> Dict:
    """H(Y)=H(B)+H(R) on the same raw domain. Interior only."""
    hb, hr, hy = highpass(base), highpass(resid), highpass(out)
    sl = (slice(margin, -margin), slice(margin, -margin))
    hb, hr, hy = hb[sl], hr[sl], hy[sl]
    ident = float(np.max(np.abs(hy - (hb + hr)))) if hy.size else None
    eb = float(np.sum(hb * hb))
    er = float(np.sum(hr * hr))
    cross = float(np.sum(hb * hr))
    ey = float(np.sum(hy * hy))
    return {
        'identity_max_abs': ident,
        'e_base': eb,
        'e_resid': er,
        'cross': cross,
        'e_out': ey,
        'sum_check': float(eb + er + 2 * cross - ey),
    }


def grad_error_decomposition(base01, resid01, gt01, margin: int = GRAD_MARGIN) -> Dict:
    """||e_B + r||^2 - ||e_B||^2 = 2<e_B, r> + ||r||^2 on Y' Sobel."""
    by, ry, gy = y_prime(base01), y_prime(resid01), y_prime(gt01)
    bgx, bgy, _ = sobel(by)
    rgx, rgy, _ = sobel(ry)
    ggx, ggy, _ = sobel(gy)
    sl = (slice(margin, -margin), slice(margin, -margin))
    ebx, eby = (bgx - ggx)[sl], (bgy - ggy)[sl]
    rx, ryv = rgx[sl], rgy[sl]
    e2 = float(np.sum(ebx * ebx + eby * eby))
    r2 = float(np.sum(rx * rx + ryv * ryv))
    cross = float(np.sum(ebx * rx + eby * ryv))
    after = float(np.sum((ebx + rx) ** 2 + (eby + ryv) ** 2))
    return {
        'e_base2': e2,
        'e_after2': after,
        'delta': after - e2,
        'cross': cross,
        'r2': r2,
        'algebra_gap': float(after - e2 - (2 * cross + r2)),
    }


def resize_roundtrip_drop(native_uint8: np.ndarray, target_hw: Tuple[int, int]) -> Dict:
    """Linear downsample (or upsample) then linear return to the native size.

    drop = 1 - grad(back) / grad(native) on Y'. Same-size inputs have drop 0.
    This measures what the dataset interpolation removes relative to the file,
    not whether the network output is soft.
    """
    import cv2
    native = np.asarray(native_uint8)
    if native.ndim == 2:
        native = np.stack([native] * 3, axis=-1)
    native = native[..., :3]
    th, tw = int(target_hw[0]), int(target_hw[1])
    nh, nw = native.shape[:2]
    if (nh, nw) == (th, tw):
        return {
            'resized': False,
            'native_hw': [nh, nw],
            'target_hw': [th, tw],
            'interpolation': None,
            'grad_native': None,
            'grad_back': None,
            'drop': 0.0,
        }
    small = cv2.resize(native, (tw, th), interpolation=cv2.INTER_LINEAR)
    back = cv2.resize(small, (nw, nh), interpolation=cv2.INTER_LINEAR)
    gn = float(sobel(y_prime(native.astype(np.float64) / 255.0))[2].mean())
    gb = float(sobel(y_prime(back.astype(np.float64) / 255.0))[2].mean())
    drop = None if gn < 1e-8 else float(1.0 - gb / gn)
    return {
        'resized': True,
        'native_hw': [nh, nw],
        'target_hw': [th, tw],
        'interpolation': 'cv2.INTER_LINEAR',
        'direction': 'down' if nh * nw > th * tw else 'up',
        'grad_native': gn,
        'grad_back': gb,
        'drop': drop,
    }


def diverging_u8(values: np.ndarray, limit: float) -> np.ndarray:
    """Fixed symmetric blue-white-red. values is HW."""
    v = np.asarray(values, dtype=np.float64)
    t = np.clip(v / float(limit), -1.0, 1.0)
    rgb = np.ones(t.shape + (3,), dtype=np.float64)
    # negative -> blue, positive -> red
    rgb[..., 0] = np.where(t >= 0, 1.0, 1.0 + t)
    rgb[..., 1] = 1.0 - np.abs(t)
    rgb[..., 2] = np.where(t <= 0, 1.0, 1.0 - t)
    return np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8)


def gray_centered_u8(hwc: np.ndarray, limit: float) -> np.ndarray:
    x = np.asarray(hwc, dtype=np.float64)
    y = np.clip(0.5 + x / (2.0 * float(limit)), 0.0, 1.0)
    return np.clip(np.rint(y * 255.0), 0, 255).astype(np.uint8)


def nearest_zoom(hwc_u8: np.ndarray, factor: int = ZOOM) -> np.ndarray:
    return np.repeat(np.repeat(hwc_u8, factor, axis=0), factor, axis=1)


def crop_hwc(img: np.ndarray, y0, x0, y1, x1) -> np.ndarray:
    return img[int(y0):int(y1), int(x0):int(x1)]


def stitch_tiles(tiles: Sequence[Dict], height: int, width: int,
                 channels: int = 3) -> Tuple[np.ndarray, np.ndarray]:
    """Rebuild sum(weight * pred) / weight_sum on a padded canvas.

    Each tile dict has span (y0,y1,x0,x1), pred CHW float, weight HW float.
    """
    acc = np.zeros((channels, height, width), dtype=np.float64)
    wt = np.zeros((height, width), dtype=np.float64)
    for t in tiles:
        y0, y1, x0, x1 = t['span']
        pred = np.asarray(t['pred'], dtype=np.float64)
        weight = np.asarray(t['weight'], dtype=np.float64)
        acc[:, y0:y1, x0:x1] += pred * weight
        wt[y0:y1, x0:x1] += weight
    out = np.zeros_like(acc)
    ok = wt > 0
    out[:, ok] = acc[:, ok] / wt[ok]
    return out, wt


def tile_disagreement(tiles: Sequence[Dict], height: int, width: int) -> Dict:
    """V(p) = sum_t alpha_t ||Y_t - Y_blend||^2. Prediction disagreement, not GT error."""
    blend, wt = stitch_tiles(tiles, height, width, channels=3)
    num = np.zeros((height, width), dtype=np.float64)
    cover = np.zeros((height, width), dtype=np.int32)
    for t in tiles:
        y0, y1, x0, x1 = t['span']
        pred = np.asarray(t['pred'], dtype=np.float64)
        weight = np.asarray(t['weight'], dtype=np.float64)
        alpha = np.zeros_like(weight)
        region = wt[y0:y1, x0:x1]
        np.divide(weight, region, out=alpha, where=region > 0)
        delta = pred - blend[:, y0:y1, x0:x1]
        num[y0:y1, x0:x1] += alpha * np.sum(delta * delta, axis=0)
        cover[y0:y1, x0:x1] += (weight > 0).astype(np.int32)
    return {'blend': blend, 'weight_sum': wt, 'disagreement': num, 'coverage': cover}


def unfold_patch(feat, y: int, x: int, kernel: int, pad: int, stride: int):
    """Slice one zero-padded unfold patch. feat is NCHW torch tensor."""
    import torch.nn.functional as F
    padded = F.pad(feat, (pad, pad, pad, pad))
    ys = int(stride) * int(y)
    xs = int(stride) * int(x)
    return padded[..., ys:ys + int(kernel), xs:xs + int(kernel)]


def patch_grad_energy(patch) -> float:
    """Spatial forward differences inside one patch. patch is C,H,W or K,C,H,W."""
    dy = patch[..., 1:, :] - patch[..., :-1, :]
    dx = patch[..., :, 1:] - patch[..., :, :-1]
    return dy.pow(2).sum() + dx.pow(2).sum()


def mix_cancellation(patches, weights) -> Dict:
    """patches: K,C,H,W torch. weights: K.

    E_sep - E_mix is gradient cancellation across candidates.
    It does not by itself identify GT detail.
    """
    import torch
    w = torch.as_tensor(weights, device=patches.device, dtype=patches.dtype).reshape(-1)
    w = w / w.sum().clamp_min(1e-12)
    e = []
    for i in range(int(patches.shape[0])):
        e.append(patch_grad_energy(patches[i]))
    e = torch.stack(e)
    mixed = (patches * w.view(-1, 1, 1, 1)).sum(dim=0)
    e_sep = torch.sum(w * e)
    e_mix = patch_grad_energy(mixed)
    diff = e_sep - e_mix
    low = bool(float(e_sep) < LOW_INFO_ENERGY)
    ratio = None if low else float(diff / e_sep)
    return {
        'e_sep': float(e_sep),
        'e_mix': float(e_mix),
        'diff': float(diff),
        'ratio': ratio,
        'low_info': low,
    }


def algebraic_gain_off(y, base, low):
    """Y_off = Y + X - B in the raw model domain. Shapes must already match."""
    return y + low - base


def to01(neg11: np.ndarray) -> np.ndarray:
    return (np.asarray(neg11, dtype=np.float64) + 1.0) * 0.5


def residual_to01(resid_neg_scale: np.ndarray) -> np.ndarray:
    """R is added in [-1, 1] space, so its [0, 1] contribution is R/2. Not (R+1)/2."""
    return np.asarray(resid_neg_scale, dtype=np.float64) * 0.5
