#!/usr/bin/env python3
"""Score nanobanana-refined uint8 PNGs against official-test GT.

The predictions are already quantized PNGs, so this is ``png_uint8_rgb_v1``.
It is not ``rgb_float_clipped_v1`` and must not be reported as that protocol.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from imageio.v2 import imread

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from utils import calc_psnr_rgb, calc_ssim  # noqa: E402

PROTOCOL = 'png_uint8_rgb_v1'
REFINE_ROOT = (
    '/root/data/Loop_refine/block-amend-v3/refine_visual_test_selected')
INDEX_PATH = (
    '/root/data/experiments/TTSR-lowlight-block-amend/'
    'visual_test_selected/index.json')

DATASETS = {
    'lolv2_real': {
        'gt_dir': '/root/data/datasets/lol-v2-real/Test/Normal',
        'gt_name': 'normal{id}.png',
    },
    'data1_huawei': {
        'gt_dir': '/root/data/experiments/TTSR-lowlight-block-amend/views/data1_huawei/Test/Normal',
        'gt_name': '{id}.jpg',
    },
    'data1_nikon': {
        'gt_dir': '/root/data/experiments/TTSR-lowlight-block-amend/views/data1_nikon/Test/Normal',
        'gt_name': '{id}.jpg',
    },
}


def load_rgb_uint8(path: str) -> np.ndarray:
    arr = imread(path)
    if not isinstance(arr, np.ndarray) or arr.dtype != np.uint8:
        raise RuntimeError('expected uint8 RGB image: %s dtype=%s' % (path, getattr(arr, 'dtype', type(arr))))
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise RuntimeError(
            'expected RGB HWC uint8, got shape %s for %s' % (getattr(arr, 'shape', None), path))
    return arr


def score_pair(pred_path: str, gt: np.ndarray) -> dict:
    pred = load_rgb_uint8(pred_path)
    if pred.shape != gt.shape:
        raise RuntimeError(
            'shape mismatch %s %s vs GT %s' % (pred_path, pred.shape, gt.shape))
    return {
        'psnr_rgb': float(calc_psnr_rgb(pred, gt)),
        'ssim_rgb': float(calc_ssim(pred, gt)),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description='Score refined uint8 PNGs')
    parser.add_argument('--dataset', default='lolv2_real', choices=tuple(DATASETS))
    args = parser.parse_args(argv)
    spec = DATASETS[args.dataset]
    with open(INDEX_PATH) as handle:
        index = json.load(handle)['datasets'][args.dataset]
    refine_dir = os.path.join(REFINE_ROOT, args.dataset)
    source_dir = index['source_images']
    ids = [row['id'] for row in index['images']]
    if len(ids) != int(index['n']) or len(set(ids)) != len(ids):
        raise RuntimeError('index ids are not a unique set of size %s' % index['n'])
    refine_files = sorted(
        name for name in os.listdir(refine_dir) if name.endswith('.png'))
    expected = sorted('%s.png' % sample_id for sample_id in ids)
    if refine_files != expected:
        raise RuntimeError(
            'refine dir does not match the selected id list: %d files' % len(refine_files))

    rows = []
    for sample_id in ids:
        gt_path = os.path.join(spec['gt_dir'], spec['gt_name'].format(id=sample_id))
        gt = load_rgb_uint8(gt_path)
        refined = score_pair(os.path.join(refine_dir, '%s.png' % sample_id), gt)
        source = score_pair(os.path.join(source_dir, '%s.png' % sample_id), gt)
        rows.append({
            'id': sample_id,
            'refine_psnr_rgb': refined['psnr_rgb'],
            'refine_ssim_rgb': refined['ssim_rgb'],
            'source_png_psnr_rgb': source['psnr_rgb'],
            'source_png_ssim_rgb': source['ssim_rgb'],
            'delta_psnr_rgb': refined['psnr_rgb'] - source['psnr_rgb'],
            'delta_ssim_rgb': refined['ssim_rgb'] - source['ssim_rgb'],
        })

    def _mean(key):
        return float(np.mean([row[key] for row in rows]))

    out = {
        'protocol': PROTOCOL,
        'dataset': args.dataset,
        'n': len(rows),
        'refine_dir': refine_dir,
        'gt_dir': spec['gt_dir'],
        'gt_pattern': spec['gt_name'],
        'source_png_dir': source_dir,
        'source_checkpoint': index['checkpoint'],
        'float_protocol_reference': {
            'protocol': 'rgb_float_clipped_v1',
            'source_metrics': index['source_metrics'],
            'psnr_rgb_mean': index['psnr_rgb_mean'],
            'ssim_rgb_mean': index['ssim_rgb_mean'],
            'note': (
                'Recorded from the original official-test float evaluation. '
                'Not comparable as the same number as the PNG means below.'
            ),
        },
        'refine_psnr_rgb_mean': _mean('refine_psnr_rgb'),
        'refine_ssim_rgb_mean': _mean('refine_ssim_rgb'),
        'source_png_psnr_rgb_mean': _mean('source_png_psnr_rgb'),
        'source_png_ssim_rgb_mean': _mean('source_png_ssim_rgb'),
        'delta_psnr_rgb_mean': _mean('delta_psnr_rgb'),
        'delta_ssim_rgb_mean': _mean('delta_ssim_rgb'),
        'per_image': rows,
    }
    out_dir = os.path.join(REFINE_ROOT, 'scores')
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, '%s.json' % args.dataset)
    with open(out_path, 'w') as handle:
        json.dump(out, handle, indent=2)
        handle.write('\n')
    print('%s n=%d refine PSNR %.4f SSIM %.4f | source PNG PSNR %.4f SSIM %.4f | delta PSNR %+.4f SSIM %+.4f'
          % (args.dataset, out['n'],
             out['refine_psnr_rgb_mean'], out['refine_ssim_rgb_mean'],
             out['source_png_psnr_rgb_mean'], out['source_png_ssim_rgb_mean'],
             out['delta_psnr_rgb_mean'], out['delta_ssim_rgb_mean']))
    print(out_path)


if __name__ == '__main__':
    main()
