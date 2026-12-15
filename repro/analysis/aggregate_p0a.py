#!/usr/bin/env python
"""Aggregate P0-A sweep results into a table for the G0 review.

Reads paper2/results/p0/{dataset}/H_shot1/k{k}/summary.json (+ optional
k{k}_support_ids.json) and writes:
    paper2/results/p0/p0a_table.md
    paper2/results/p0/p0a_table.csv

Columns: dataset, k, mean, std, n_seeds, delta_vs_k1, delta_in_std_units,
nesting_fraction_vs_k1 (fraction of queries whose first support equals the
k=1 draw; only meaningful for the "is k=1 nested in k" question).
Rounding matches the paper's reporting (2 decimals for mIoU).
"""
import csv
import json
import os

BASE = os.path.join(os.path.dirname(__file__), '..', 'results', 'p0')
DATASETS = ['DeepCrack', 'CrackForest']
KS = [1, 2, 3, 5, 10]


def load(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def main():
    rows = []
    for ds in DATASETS:
        base = os.path.join(BASE, ds, 'H_shot1')
        ref = load(os.path.join(base, 'k1', 'summary.json'))
        ref_mean = ref['mean_miou'] if ref else None
        for k in KS:
            s = load(os.path.join(base, 'k%d' % k, 'summary.json'))
            ids = load(os.path.join(base, 'k%d_support_ids.json' % k))
            nesting = ids.get('nesting_vs_k1') if ids else None
            rows.append({
                'dataset': ds,
                'k': k,
                'mean': s['mean_miou'] if s else None,
                'std': s['std_miou'] if s else None,
                'n_seeds': len(s['per_seed_miou']) if s else 0,
                'delta_vs_k1': round(s['mean_miou'] - ref_mean, 2) if (s and ref_mean is not None) else None,
                'delta_in_std_units': round((s['mean_miou'] - ref_mean) / s['std_miou'], 2)
                if (s and ref and s['std_miou']) else None,
                'nesting_vs_k1': nesting.get('fraction') if nesting else None,
            })

    os.makedirs(BASE, exist_ok=True)
    csv_path = os.path.join(BASE, 'p0a_table.csv')
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    md = ['# P0-A sweep (H 1-shot 6k weight, zero retraining)', '',
          '| dataset | k | mIoU | std | n | Δ vs k=1 | Δ/std | first-support==k=1 |',
          '|---|---|---|---|---|---|---|---|']
    for r in rows:
        if r['mean'] is None:
            md.append('| %s | %d | missing | - | - | - | - | - |' % (r['dataset'], r['k']))
            continue
        md.append('| %s | %d | %.2f | %.2f | %d | %s | %s | %s |' % (
            r['dataset'], r['k'], r['mean'], r['std'], r['n_seeds'],
            '%+.2f' % r['delta_vs_k1'] if r['delta_vs_k1'] is not None else '-',
            '%.2f' % r['delta_in_std_units'] if r['delta_in_std_units'] is not None else '-',
            '%.2f' % r['nesting_vs_k1'] if r['nesting_vs_k1'] is not None else '-'))
    md_path = os.path.join(BASE, 'p0a_table.md')
    with open(md_path, 'w') as f:
        f.write('\n'.join(md) + '\n')
    print('\n'.join(md))
    print('\nwrote', md_path)
    print('wrote', csv_path)


if __name__ == '__main__':
    main()
