#!/usr/bin/env python
"""Measure crack stroke width on ground-truth masks at eval resolution.

Purpose
-------
Section 7.3 of the paper-2 plan says the light/heavy corruption levels of P2
must be set from the measured crack-width distribution, not guessed, and that
the eval-resolution (256x256 center crop) is the surface the support mask
actually lives on. This script produces those numbers.

For every mask in the given split it reports, over crack pixels only:
  - width_px = 2 * distance-to-background  (a 1-px line has width ~2)
  - per-image median / p75 / p90 width
  - crack coverage (share of the 256x256 crop)
  - surviving crack-pixel share after erosion with a disk of radius 1/2/3

Outputs JSON under paper2/results/p2/ plus a markdown table on stdout.
Read-only with respect to datasets and checkpoints.
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from dataset.fewshot import center_crop_pil  # noqa: E402


def split_ids(root, split):
    p = os.path.join(root, split + '.txt')
    if os.path.exists(p):
        ids = [l.strip() for l in open(p) if l.strip()]
    else:
        ids = sorted(os.path.splitext(os.path.basename(f))[0]
                     for f in os.listdir(os.path.join(root, 'SegmentationClass'))
                     if f.endswith('.png'))
    return ids


def width_stats(mask01):
    """mask01: HxW uint8 in {0,1}. Returns dict or None if empty."""
    n = int(mask01.sum())
    if n == 0:
        return None
    # distance to nearest background pixel, inside the crack
    dist = cv2.distanceTransform(mask01.astype(np.uint8), cv2.DIST_L2, 5)
    w = 2.0 * dist[mask01 > 0]
    surv = {}
    for r in (1, 2, 3):
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        er = cv2.erode(mask01.astype(np.uint8), k)
        surv['r%d' % r] = float(er.sum()) / float(n)
    return {
        'crack_px': n,
        'coverage': n / float(mask01.size),
        'median': float(np.median(w)),
        'p75': float(np.percentile(w, 75)),
        'p90': float(np.percentile(w, 90)),
        'share_w_le_2': float((w <= 2.0).mean()),
        'share_w_le_4': float((w <= 4.0).mean()),
        'survive': surv,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--root', required=True)
    ap.add_argument('--split', default='val')
    ap.add_argument('--eval-resize', type=int, default=256)
    ap.add_argument('--class-id', type=int, default=1,
                    help='foreground value; pass 0 to count any non-zero pixel '
                         '(LCSD has two crack classes, 1 and 2)')
    ap.add_argument('--out-dir', default=os.path.join(ROOT, 'paper2', 'results', 'p2'))
    args = ap.parse_args()

    ids = split_ids(args.root, args.split)
    per_img = []
    for i in ids:
        p = os.path.join(args.root, 'SegmentationClass', i + '.png')
        m = Image.fromarray(np.array(Image.open(p)))
        m = m.convert('L') if m.mode != 'L' else m
        if args.eval_resize:
            _, m = center_crop_pil(Image.new('L', m.size, 0), m, args.eval_resize)
        a = np.array(m)
        a = (a > 0).astype(np.uint8) if args.class_id == 0 else (a == args.class_id).astype(np.uint8)
        s = width_stats(a)
        if s is None:
            continue
        s['id'] = i
        per_img.append(s)

    if not per_img:
        print('no crack pixels found in %s/%s' % (args.dataset, args.split))
        return

    def agg(key):
        v = np.array([r[key] for r in per_img], dtype=float)
        return {'median': float(np.median(v)), 'mean': float(v.mean()),
                'p10': float(np.percentile(v, 10)), 'p90': float(np.percentile(v, 90))}

    out = {
        'dataset': args.dataset,
        'root': args.root,
        'split': args.split,
        'eval_resize': args.eval_resize,
        'n_images': len(per_img),
        'width_px': {k: agg(k) for k in ('median', 'p75', 'p90')},
        'share_w_le': {k: agg(k) for k in ('share_w_le_2', 'share_w_le_4')},
        'surviving_crack_share': {
            r: {'median': float(np.median([x['survive'][r] for x in per_img])),
                'mean': float(np.mean([x['survive'][r] for x in per_img]))}
            for r in ('r1', 'r2', 'r3')},
        'per_image': per_img,
    }
    os.makedirs(args.out_dir, exist_ok=True)
    dst = os.path.join(args.out_dir, 'width_pilot_%s_%s.json' % (args.dataset, args.split))
    with open(dst, 'w') as f:
        json.dump(out, f, indent=1)

    print('%-11s %-4s n=%3d  median-width %5.2f  p75 %5.2f  p90 %5.2f  '
          '<=2px %4.2f  <=4px %4.2f  survive r1/r2/r3 %4.2f/%4.2f/%4.2f' % (
              args.dataset, args.split, len(per_img),
              np.median([x['median'] for x in per_img]),
              np.median([x['p75'] for x in per_img]),
              np.median([x['p90'] for x in per_img]),
              np.mean([x['share_w_le_2'] for x in per_img]),
              np.mean([x['share_w_le_4'] for x in per_img]),
              np.mean([x['survive']['r1'] for x in per_img]),
              np.mean([x['survive']['r2'] for x in per_img]),
              np.mean([x['survive']['r3'] for x in per_img])))
    print('wrote %s' % dst)


if __name__ == '__main__':
    main()
