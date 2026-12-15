#!/usr/bin/env python
"""Compare P0-A (H, 1-shot weight) and P0-B (H, 5-shot weight) on the same k grid.

Answers G0-3 of the plan: at test k=5, does the weight that *saw* 5 supports
during training beat the weight that only saw 1, by at least 2x the larger of
the two stds?

Note both weights come from different training runs, so nothing here is paired;
the comparison is mean-vs-mean plus a Welch interval.

Writes paper2/results/p0/p0ab_compare.md and .csv
"""
import csv
import json
import math
import os

BASE = os.path.join(os.path.dirname(__file__), '..', 'results', 'p0')
DS = 'DeepCrack'
KS = [1, 2, 3, 5, 10]
T_CRIT = 2.776  # t(0.975, df=4); conservative, no Welch-Satterthwaite correction


def load(arm, k):
    p = os.path.join(BASE, DS, arm, 'k%d' % k, 'summary.json')
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def main():
    rows = []
    for k in KS:
        a = load('H_shot1', k)
        b = load('H_shot5', k)
        if not (a and b):
            rows.append({'k': k, 'shot1_mean': None})
            continue
        diff = b['mean_miou'] - a['mean_miou']
        se = math.sqrt(a['std_miou'] ** 2 / len(a['per_seed_miou'])
                       + b['std_miou'] ** 2 / len(b['per_seed_miou']))
        rows.append({
            'k': k,
            'shot1_mean': a['mean_miou'], 'shot1_std': a['std_miou'],
            'shot5_mean': b['mean_miou'], 'shot5_std': b['std_miou'],
            'diff_s5_minus_s1': round(diff, 2),
            'two_x_larger_std': round(2 * max(a['std_miou'], b['std_miou']), 2),
            'ci95_low': round(diff - T_CRIT * se, 2),
            'ci95_high': round(diff + T_CRIT * se, 2),
            'g03_pass': diff >= 2 * max(a['std_miou'], b['std_miou']),
        })

    csv_path = os.path.join(BASE, 'p0ab_compare.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    md = ['# P0-A vs P0-B (DeepCrack, H): training shot x test shot', '',
          '| test k | s=1 (mean ± std) | s=5 (mean ± std) | Δ(s5-s1) | 2×max std | 95% CI | G0-3 |',
          '|---|---|---|---|---|---|---|']
    for r in rows:
        if r['shot1_mean'] is None:
            md.append('| %d | missing | missing | - | - | - | - |' % r['k'])
            continue
        md.append('| %d | %.2f ± %.2f | %.2f ± %.2f | %+.2f | %.2f | [%+.2f, %+.2f] | %s |' % (
            r['k'], r['shot1_mean'], r['shot1_std'], r['shot5_mean'], r['shot5_std'],
            r['diff_s5_minus_s1'], r['two_x_larger_std'],
            r['ci95_low'], r['ci95_high'], 'PASS' if r['g03_pass'] else 'fail'))
    md_path = os.path.join(BASE, 'p0ab_compare.md')
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(md) + '\n')
    print('\n'.join(md))
    print('\nwrote', md_path)
    print('wrote', csv_path)


if __name__ == '__main__':
    main()
