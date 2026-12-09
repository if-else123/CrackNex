#!/usr/bin/env python
"""Trivial-predictor floor under the CI evaluation protocol (no weights, no GPU).

Why: every score in this manuscript is a mean over the classes of a three-class
codebook, so the background class is part of the number. A reader cannot judge
how much of 85.58 is crack signal unless the same pipeline is also scored for a
predictor that carries no signal at all. This script runs the identical loader
(same split, same small-object filter, same 256 resize) and scores two constant
predictions: all-background and all-crack.

It doubles as a control on the filter: the query count must reproduce the scored
validation counts printed in the manuscript (97 / 11 / 40). If it does not, the
loader configuration here differs from the runs and the floor is meaningless.

Usage: python paper2/scripts/p6_floor.py
"""
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
from dataset.fewshot import FewShot  # noqa: E402
from util.utils import set_seed, mIOU  # noqa: E402

N_CLASS = {'LCSD': 2, 'DeepCrack': 1, 'CrackForest': 1}
VAL_EPISODES = {'LCSD': 41, 'DeepCrack': 108, 'CrackForest': 24}
EXPECTED_QUERIES = {'DeepCrack': 97, 'CrackForest': 11, 'LCSD': 40}
CRACK_CLASS = {'DeepCrack': 1, 'CrackForest': 1, 'LCSD': 2}
OUT = os.path.join(ROOT, 'paper2', 'results', 'p6')


def class_iu(hist):
    s = hist.astype(np.float64)
    den = s.sum(axis=1) + s.sum(axis=0) - np.diag(s)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(den > 0, np.diag(s) / den, np.nan)


def run(ds, mode, data_root):
    n_class = N_CLASS[ds]
    cls = CRACK_CLASS[ds]
    set_seed(0)
    testset = FewShot(data_root, None, 'val', 1, VAL_EPISODES[ds],
                      n_class=n_class, eval_resize=256)
    loader = DataLoader(testset, batch_size=1, shuffle=False, num_workers=0)
    h = mIOU(3)
    n = 0
    for batch in loader:
        mask_q = batch[5].numpy().copy()
        mask_q[mask_q == 1] = cls              # the same remap the harness applies
        pred = np.zeros_like(mask_q) if mode == 'background' else np.full_like(mask_q, cls)
        h.add_batch(pred, mask_q)
        n += 1
    iu = class_iu(h.hist)
    return {'dataset': ds, 'mode': mode, 'queries': n,
            'mean_iou_pct': round(float(np.nanmean(iu)) * 100.0, 4),
            'background_iou_pct': round(float(iu[0]) * 100.0, 4),
            'crack_iou_pct': (None if np.isnan(iu[cls]) else round(float(iu[cls]) * 100.0, 4)),
            'expected_queries': EXPECTED_QUERIES[ds],
            'query_count_matches': n == EXPECTED_QUERIES[ds]}


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for ds in ('DeepCrack', 'CrackForest', 'LCSD'):
        for mode in ('background', 'crack'):
            r = run(ds, mode, os.path.join(ROOT, 'Datasets_CrackNex', ds))
            rows.append(r)
            print(json.dumps(r))
    with open(os.path.join(OUT, 'floor_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(rows, f, indent=1)
    print('wrote', os.path.join(OUT, 'floor_summary.json'))
    bad = [r for r in rows if not r['query_count_matches']]
    if bad:
        print('FILTER CONTROL FAILED: query counts differ from the manuscript '
              'counts for %s' % [b['dataset'] for b in bad])
        return 1
    print('filter control OK: 97 / 11 / 40 reproduced')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
