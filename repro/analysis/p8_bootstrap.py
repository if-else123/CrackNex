#!/usr/bin/env python
"""P8 bootstrap: paired query-level resampling of the contrasts the paper asserts.

Why: every interval currently printed in the tables is built from repeated episode
draws over the same fixed query set (the stored per-seed lists). The reviewer asked
what happens when the *queries themselves* are treated as a sample, which is the
axis a reader transfers to their own images. This script answers that without any
new training: the P8 metrics files store the per-query confusion geometry, so a 2x2
matrix can be rebuilt for every query, pooled exactly the way the published
aggregate is pooled, and resampled.

Discipline
----------
* Three verification gates run before any interval is emitted; the script exits
  non-zero if any fails:
    (1) each reconstructed query row reproduces its stored per-query IoUs, which
        also confirms the evaluation grid (the harness center-crops to
        eval_resize x eval_resize, so the pixel count is fixed);
    (2) the pooled statistic over all queries reproduces the stored cell aggregate;
    (3) every cell of a dataset scores the same query list in the same order, which
        is what makes the resampling paired.
* B, the seed and the percentile rule are recorded in the output so the table can be
  regenerated from the archive alone.
"""
import argparse
import csv
import json
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
R = os.path.join(ROOT, 'paper2', 'results', 'p8')
DATASETS = ['DeepCrack', 'CrackForest', 'LCSD']
RULES = ['A', 'B', 'C', 'C2']


def load_cell(ds, tag, need_rules):
    path = os.path.join(R, ds, tag, 'metrics.json')
    d = json.load(open(path, encoding='utf-8'))
    grid = int(d['eval_resize']) ** 2
    out = {'path': path, 'dataset': ds, 'tag': tag, 'shot': d['shot'],
           'condition': d['condition'], 'grid': grid, 'queries': []}
    for q in d['queries']:
        cells = {}
        for r in need_rules:
            if 'tp_%s' % r not in q:
                raise KeyError('rule %s missing in %s' % (r, path))
            tp = q['tp_%s' % r]
            fp = q['pred_crack_px_%s' % r] - tp
            fn = q['gt_crack_px'] - tp
            tn = grid - tp - fp - fn
            if min(tp, fp, fn, tn) < 0:
                raise ValueError('negative cell in reconstructed 2x2 (%s %s)' % (path, r))
            cells[r] = [tn, fp, fn, tp]
        out['queries'].append({'query': q['query'], 'cells': cells,
                               'iou_mean': {r: q.get('iou_mean_%s' % r) for r in need_rules},
                               'iou_crack': {r: q.get('iou_crack_%s' % r) for r in need_rules}})
    out['stored_agg'] = d['aggregate_miou_pct']
    out['micro'] = d.get('crack_class_micro')
    out['cost'] = d.get('cost')
    out['n'] = len(out['queries'])
    return out


def _pooled(s):
    tn, fp, fn, tp = s
    bg = tn / (tn + fp + fn) if (tn + fp + fn) else float('nan')
    cr = tp / (tp + fp + fn) if (tp + fp + fn) else float('nan')
    return bg, cr


def stat(cells, idx):
    """Pooled mean IoU in points for the given 2x2 rows (summed confusion matrix)."""
    s = [0, 0, 0, 0]
    for i in idx:
        c = cells[i]
        for j in range(4):
            s[j] += c[j]
    bg, cr = _pooled(s)
    vals = [v for v in (bg, cr) if not math.isnan(v)]
    return 100.0 * sum(vals) / len(vals) if vals else float('nan')


def crack_only(cells, idx):
    s = [0, 0, 0, 0]
    for i in idx:
        c = cells[i]
        for j in range(4):
            s[j] += c[j]
    return 100.0 * _pooled(s)[1]


def verify_rows(cell):
    """Gate 1: reconstructed 2x2 reproduces the stored per-query IoUs."""
    worst, worst_q = 0.0, None
    for q in cell['queries']:
        for r, c in q['cells'].items():
            bg, cr = _pooled(c)
            mn = 0.5 * (cr + bg)
            if q['iou_crack'][r] is not None:
                d = abs(round(cr, 4) - q['iou_crack'][r])
                worst, worst_q = (d, (q['query'], r)) if d > worst else (worst, worst_q)
            if q['iou_mean'][r] is not None:
                d = abs(round(mn, 4) - q['iou_mean'][r])
                worst, worst_q = (d, (q['query'], r)) if d > worst else (worst, worst_q)
    return worst, worst_q


def bootstrap_diff(A, Bc, n, B, rng):
    """Paired percentile bootstrap of stat(Bc) - stat(A) over shared query indices.

    The order matches the printed tables, which state a change from a baseline arm
    (k=1, the clean cell, or the native rule) toward the arm under test.
    """
    diffs = []
    for _ in range(B):
        pick = [rng.randrange(n) for _ in range(n)]
        diffs.append(stat(Bc, pick) - stat(A, pick))
    diffs.sort()
    lo = diffs[int(0.025 * B)]
    hi = diffs[min(int(0.975 * B), B - 1)]
    return diffs, lo, hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('-B', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=20261208)
    ap.add_argument('--out', default=os.path.join(R, 'bootstrap.json'))
    ap.add_argument('--csv', default=os.path.join(R, 'bootstrap.csv'))
    args = ap.parse_args()

    cells = {}
    for ds in DATASETS:
        tags = sorted(x for x in os.listdir(os.path.join(R, ds)) if not x.endswith('.json'))
        cells[ds] = {}
        for t in tags:
            rules = RULES if t in ('k5', 'k10') else ['A']
            cells[ds][t] = load_cell(ds, t, rules)
        for t, c in cells[ds].items():
            worst, wq = verify_rows(c)
            if worst > 1.5e-4:
                print('GATE 1 FAILED %s/%s worst %.6f at %s' % (ds, t, worst, wq))
                return 2
            idx = list(range(c['n']))
            for r in c['queries'][0]['cells']:
                got, exp = stat([q['cells'][r] for q in c['queries']], idx), c['stored_agg'][r]
                if abs(got - exp) > 0.011:
                    print('GATE 2 FAILED %s/%s rule %s recomputed %.4f stored %.4f'
                          % (ds, t, r, got, exp))
                    return 3
        ref = [q['query'] for q in cells[ds][tags[0]]['queries']]
        for t in tags:
            if [q['query'] for q in cells[ds][t]['queries']] != ref:
                print('GATE 3 FAILED: query list differs in %s/%s' % (ds, t))
                return 4
        cells[ds]['_n'] = len(ref)
        cells[ds]['_grid'] = cells[ds][tags[0]]['grid']

    rng = random.Random(args.seed)
    rows = []

    def add(kind, ds, short, long, base_tag, test_tag, rbase, rtest):
        n = cells[ds]['_n']
        A = [q['cells'][rbase] for q in cells[ds][base_tag]['queries']]
        Bc = [q['cells'][rtest] for q in cells[ds][test_tag]['queries']]
        idx = list(range(n))
        pa, pb = stat(A, idx), stat(Bc, idx)
        obs = pb - pa
        diffs, lo, hi = bootstrap_diff(A, Bc, n, args.B, rng)
        same = sum(1 for d in diffs if (d > 0) == (obs > 0) or d == 0)
        rows.append({'kind': kind, 'dataset': ds, 'short': short, 'label': long,
                     'n_queries': n,
                     'base': '%s/%s' % (base_tag, rbase), 'test': '%s/%s' % (test_tag, rtest),
                     'base_points': round(pa, 2), 'test_points': round(pb, 2),
                     'delta': round(obs, 2), 'ci_lo': round(lo, 2), 'ci_hi': round(hi, 2),
                     'excludes_zero': bool(lo > 0 or hi < 0),
                     'sign_fraction': round(same / float(len(diffs)), 3),
                     'base_crack': round(crack_only(A, idx), 2),
                     'test_crack': round(crack_only(Bc, idx), 2)})

    disp = {'B': 'Avg', 'C': 'Vote', 'C2': 'Union'}
    for ds in DATASETS:
        k1 = 'k1' if 'k1' in cells[ds] else 'k1_clean'
        add('endpoint', ds, 'k10${-}$k1 Pool', 'Pool, $k{=}1$ to $k{=}10$', k1, 'k10', 'A', 'A')
        for rule in ('B', 'C', 'C2'):
            add('fusion', ds, '%s${-}$Pool $k{=}10$' % disp[rule],
                'Pool to %s at $k{=}10$' % disp[rule], 'k10', 'k10', 'A', rule)
            add('fusion', ds, '%s${-}$Pool $k{=}5$' % disp[rule],
                'Pool to %s at $k{=}5$' % disp[rule], 'k5', 'k5', 'A', rule)
        if ds != 'CrackForest':
            for cond in ('erode', 'dilate', 'jitter', 'dropout'):
                add('corruption', ds, '%s${-}$clean' % cond,
                    'clean to heavy %s at $k{=}1$' % cond, k1, 'k1_%s_heavy' % cond, 'A', 'A')

    out = {'method': 'paired percentile bootstrap over queries; statistic = pooled mean IoU',
           'B': args.B, 'rng_seed': args.seed,
           'interval': '2.5th and 97.5th percentile of the B resampled differences',
           'axes': 'query sampling; the stored per-seed intervals cover episode draws',
           'grid_px_per_query': {ds: cells[ds]['_grid'] for ds in DATASETS},
           'gate1_max_row_deviation': 'below 1.5e-4 IoU units for every cell',
           'rows': rows}
    json.dump(out, open(args.out, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    with open(args.csv, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print('wrote %s (%d contrasts, B=%d)' % (args.out, len(rows), args.B))
    for r in rows:
        print('%-11s %-11s %-28s %+7.2f  [%+7.2f,%+7.2f]  excl0=%-5s sign=%.3f'
              % (r['kind'], r['dataset'], r['label'], r['delta'], r['ci_lo'],
                 r['ci_hi'], r['excludes_zero'], r['sign_fraction']))
    return 0


if __name__ == '__main__':
    sys.exit(main())
