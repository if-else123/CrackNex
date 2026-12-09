#!/usr/bin/env python
"""Support-mask corruption for the P2 mask-quality axis (addendum G).

Everything here happens *after* the evaluator has built a batch element: the
support masks are already binarized to {0,1} (plus 255 for padding) and already
center-cropped to the eval resolution. The query mask and query image are never
touched, and no weight is modified.

RNG isolation matters more than the corruption itself. The evaluator draws its
support images with the `random` module seeded by set_seed(seed + k). If the
perturbation consumed that stream, a corrupted cell would see a *different*
support set than the clean cell at the same (k, seed) and the paired difference
would be meaningless. So every draw here comes from a private
numpy.random.Generator keyed by (eval seed, support image id, kind, level).
"""
import hashlib
import os

import cv2
import numpy as np

PARAMS = {
    # dataset -> erosion radius per level. Frozen in
    # paper2/manifest/p2_plan_addendum_g.json; see the width pilot there.
    'erode': {'DeepCrack': {'light': 1, 'heavy': 2},
              'LCSD': {'light': 1, 'heavy': 2},
              'CrackForest': {'heavy': 1}},
    'dilate': {'light': 1, 'heavy': 2},
    'jitter': {'light': 1, 'heavy': 2},
    'dropout': {'light': 2, 'heavy': 4},
}
DROP_BLOCK = 32


def _rng(*parts):
    h = hashlib.md5('/'.join(str(p) for p in parts).encode('utf-8')).hexdigest()
    return np.random.default_rng(int(h[:16], 16))


def perturb_mask(mask, kind, level, support_id, dataset):
    """Return a corrupted copy of one support mask.

    mask: HxW uint8 with values in {0, 1, 255}. 255 marks padding and is kept.

    The corruption is a deterministic function of (dataset, kind, level,
    support image id): a given annotation is always corrupted the same way,
    whichever cell it is drawn into. That is deliberate - the corruption is a
    property of the annotation, not of the draw.
    """
    m = np.asarray(mask)
    if kind == 'noop':
        # control cell: identical support masks, same code path. If the numbers
        # differ from the clean baseline at all, the hook is disturbing the
        # evaluator's own RNG stream and every paired delta is invalid.
        return m.astype(np.uint8)
    fg = (m == 1).astype(np.uint8)
    pad = (m == 255)
    rng = _rng(dataset, kind, level, support_id)

    if kind in ('erode', 'dilate'):
        r = PARAMS[kind][dataset][level] if kind == 'erode' else PARAMS[kind][level]
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        out = cv2.erode(fg, kernel) if kind == 'erode' else cv2.dilate(fg, kernel)

    elif kind == 'jitter':
        out = fg.copy()
        sq = np.ones((3, 3), np.uint8)
        for _ in range(PARAMS['jitter'][level]):
            inner = cv2.erode(out, sq)
            outer = cv2.dilate(out, sq)
            boundary = (out == 1) & (inner == 0)
            addable = (outer == 1) & (out == 0)
            drop = boundary & (rng.random(fg.shape) < 0.5)
            add = addable & (rng.random(fg.shape) < 0.5)
            out = ((out == 1) & ~drop) | add
            out = out.astype(np.uint8)

    elif kind == 'dropout':
        out = fg.copy()
        h, w = fg.shape
        bs = min(DROP_BLOCK, h, w)
        for _ in range(PARAMS['dropout'][level]):
            y = int(rng.integers(0, h - bs + 1))
            x = int(rng.integers(0, w - bs + 1))
            out[y:y + bs, x:x + bs] = 0

    else:
        raise ValueError('unknown kind %r' % kind)

    out = out.astype(np.uint8)
    out[pad] = 255
    return out


class _Stats:
    def __init__(self):
        self.n = 0
        self.before = 0
        self.after = 0

    def add(self, b, a):
        self.n += 1
        self.before += b
        self.after += a

    def dump(self, path):
        share = (self.after / float(self.before)) if self.before else float('nan')
        import json
        with open(path, 'w') as f:
            json.dump({'support_masks': self.n,
                       'crack_px_before': int(self.before),
                       'crack_px_after': int(self.after),
                       'surviving_share': share}, f, indent=1)


def install(kind, level, dataset, stats_path=None):
    """Patch FewShot.__getitem__ so support masks come back corrupted."""
    from dataset.fewshot import FewShot

    if getattr(FewShot, '_p2_installed', False):
        raise RuntimeError('P2 hook already installed')
    orig = FewShot.__getitem__
    stats = _Stats()

    def wrapped(self, item):
        out = orig(self, item)
        # test_ablation builds the eval set with mode='val' (see test_ablation.py),
        # so anything that is not the meta-train split is fair game.
        if getattr(self, 'mode', '') != 'train':
            masks = out[2]
            ids = out[7]
            for j, m in enumerate(masks):
                before = int((np.asarray(m) == 1).sum())
                new = perturb_mask(m, kind, level, ids[j], dataset)
                after = int((new == 1).sum())
                stats.add(before, after)
                masks[j] = new
        return out

    FewShot.__getitem__ = wrapped
    FewShot._p2_installed = True

    if stats_path:
        import atexit
        atexit.register(stats.dump, stats_path)
    return stats
