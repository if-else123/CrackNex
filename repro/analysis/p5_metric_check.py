#!/usr/bin/env python
"""Verify the metric definition on the real P5 tiles (not by reading code only).

Claims being checked, one row per selected query:
  1. iou_crack_<rule> in the ledger equals the crack-class IoU recomputed from the
     dumped prediction and ground truth;
  2. iou_mean_<rule> equals the mean over the classes that are present, which
     includes the background class -- the printed "Mean IoU" is therefore not a
     crack-only score;
  3. the per-query mean over a cell differs from the pooled-aggregate the tables
     print (P5_report.md section 2 quantifies the spread).

Usage: python paper2/scripts/p5_metric_check.py
"""
import glob
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def class_iu(hist):
    s = hist.astype(np.float64)
    den = s.sum(axis=1) + s.sum(axis=0) - np.diag(s)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(den > 0, np.diag(s) / den, np.nan)


def hist3(pred, gt):
    p = pred.astype(np.int64).ravel()
    g = gt.astype(np.int64).ravel()
    ok = (g >= 0) & (g < 3)
    return np.bincount(3 * g[ok] + p[ok], minlength=9).reshape(3, 3)


def main():
    bad = 0
    for lp in sorted(glob.glob(os.path.join(ROOT, 'paper2', 'results', 'p5', '*',
                                            '*', 'ledger.json'))):
        led = json.load(open(lp, encoding='utf-8'))
        if not led.get('tiles'):
            continue
        by_q = {q['query']: q for q in led['queries']}
        for tp in led['tiles']:
            fp = tp if os.path.isabs(tp) else os.path.join(ROOT, tp)
            if not os.path.exists(fp) or os.path.basename(fp).startswith('support_'):
                continue
            z = np.load(fp, allow_pickle=False)
            cls = int(z['cls'])
            row = by_q[os.path.basename(fp).split('_k')[0]]
            for r in json.loads(str(z['iou_json'])):
                if row.get('iou_crack_%s' % r) is None or row.get('iou_mean_%s' % r) is None:
                    print('skip %s rule %s: ledger stores no per-query value' % (row['query'], r))
                    continue
                iu = class_iu(hist3(z['pred_' + r], z['gt']))
                crack = float(iu[cls])
                mean = float(np.nanmean(iu))
                bg = float(iu[0])
                d1 = abs(round(crack, 4) - row['iou_crack_%s' % r])
                d2 = abs(round(mean, 4) - row['iou_mean_%s' % r])
                if d1 > 1e-4 or d2 > 1e-4:
                    bad += 1
                    print('MISMATCH %s %s %s: crack %.4f (d=%.5f) mean %.4f (d=%.5f)'
                          % (os.path.basename(fp), r, row['query'], crack, d1, mean, d2))
                else:
                    print('ok %-28s rule %s  crack %.4f  3-class mean %.4f  '
                          'background %.4f' % (row['query'], r, crack, mean, bg))
    print('metric-definition mismatches:', bad)
    return 1 if bad else 0


if __name__ == '__main__':
    raise SystemExit(main())
