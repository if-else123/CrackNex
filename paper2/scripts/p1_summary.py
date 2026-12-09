"""Final P1 summary: 2D grid (train shot x test shot) with intervals.

Statistics used here, and why:
  * Within one checkpoint the 5 eval seeds are 5 independent episodes
    (test_ablation.py: for seed in range(5): set_seed(0+seed); FewShot(...)).
    Episode sampling depends only on (dataset, k, eval seed), not on weights.
  * So two checkpoints evaluated at the same k share the SAME five episodes.
    Comparing arms at a fixed eval seed is a paired comparison and the paired
    difference cancels episode-to-episode noise. Both views are reported:
    sd over eval seeds (the first paper's convention) and the paired CI.
  * Across k the episodes differ, so k-vs-k comparisons are non-paired (Welch).
  * Across training seeds nothing is paired (different weights); with more than
    one training seed per arm the report shows the worst and best pairing.

Writes paper2/results/p1/p1_summary.md and .csv (utf-8).
"""
import csv
import json
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from statutil import paired_ci as _paired_ci, welch as _welch  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
RESULTS = os.path.join(REPO, 'paper2', 'results')
OUT_MD = os.path.join(RESULTS, 'p1', 'p1_summary.md')
OUT_CSV = os.path.join(RESULTS, 'p1', 'p1_summary.csv')
KS = [1, 2, 3, 5, 10]
PUBLISHED = {      # k=1 reference values from paper 1 (6k block)
    ('DeepCrack', 'aspp_ssp'): (84.75, 0.36),
    ('CrackForest', 'aspp_ssp'): (73.42, 0.31),
    ('LCSD', 'aspp_ssp'): (56.40, 0.90),
    ('DeepCrack', 'decomp_aspp_pfm_ssp'): (84.24, 0.24),
    ('DeepCrack', 'ssp'): (81.46, 0.42),
}


def arm_tag(flags):
    parts = []
    if not flags.get('no_decomp'):
        parts.append('decomp')
    if not flags.get('no_aspp'):
        parts.append('aspp')
    if not flags.get('no_pfm'):
        parts.append('pfm')
    if not flags.get('no_ssp'):
        parts.append('ssp')
    return '_'.join(parts) if parts else 'baseline'


def _pref(entry):
    """Rank duplicate cells: the 5-draw grid first, then more draws."""
    n = len(entry['per_seed'])
    return (n == 5, n)


def load():
    runs = {}
    for root, _d, files in os.walk(RESULTS):
        if 'summary.json' not in files:
            continue
        with open(os.path.join(root, 'summary.json'), encoding='utf-8') as f:
            s = json.load(f)
        cfg = s.get('training_config') or {}
        if 'shot' not in cfg:
            continue
        base = os.path.basename(root)
        if not (base.startswith('k') and base[1:].isdigit()):
            continue
        key = (s['dataset'], arm_tag(s.get('flags') or {}),
               int(cfg['shot']), int(cfg['seed']))
        entry = {
            'per_seed': s.get('per_seed_miou') or [],
            'mean': s['mean_miou'], 'std': s['std_miou'],
            'dir': os.path.relpath(os.path.dirname(root), REPO).replace('\\', '/'),
        }
        slot = runs.setdefault(key, {})
        prev = slot.get(int(base[1:]))
        # Several result trees can describe the same (dataset, variant, shot,
        # seed, k): the 5-episode grid and the 20-episode extension. This report
        # is the 5-episode grid, so prefer n=5; a 20-draw cell is shown only
        # when no 5-draw run exists, and always carries its n. The 20-draw LCSD
        # estimates are reported in seed_variance.md and P1_verdict.md.
        if prev is None or _pref(entry) > _pref(prev):
            slot[int(base[1:])] = entry
    return runs


def paired_ci(diffs):
    """(mean, lo, hi) with t(0.975, n-1); 2.776 when n=5, as in paper 1."""
    m, (lo, hi), _df = _paired_ci(diffs)
    return m, lo, hi


def welch_ci(a, b):
    """(mean(b)-mean(a), lo, hi) with Welch df, via statutil.welch."""
    _m, (lo, hi), _df = _welch(b, a)
    return _m, lo, hi


def fmt(x, nd=2):
    return 'n/a' if x is None else ('%.*f' % (nd, x))


def main():
    runs = load()
    groups = sorted({(d, a) for (d, a, _s, _sd) in runs})
    lines = ['# P1 summary: training shot x test shot', '',
             'Cells are mean +/- population sd over the 5 evaluation episodes,',
             'the same convention as the first paper. Delta rows use paired',
             'differences at a fixed evaluation episode, which is valid because',
             'episode sampling depends only on (dataset, k, eval seed); the 95%',
             'interval is t(0.975,4)=2.776 on the 5 paired differences. k-vs-k',
             'comparisons are not paired (different support draws) and use a',
             'sample-SD Welch-Satterthwaite interval. With more than',
             'than one training seed per arm, "pairing range" spans every',
             '(s=1 seed, s=5 seed) pair.', '']
    rows = []
    for ds, arm in groups:
        by = {}
        for (d, a, s, sd) in runs:
            if (d, a) == (ds, arm):
                by.setdefault(s, {})[sd] = runs[(d, a, s, sd)]
        ks_here = sorted({k for s in by for sd in by[s] for k in by[s][sd]})
        lines.append('## %s, variant %s' % (ds, arm))
        lines.append('')
        hdr = ['train arm'] + ['k=%d' % k for k in ks_here]
        lines.append('| ' + ' | '.join(hdr) + ' |')
        lines.append('|' + '---|' * len(hdr))
        for s in sorted(by):
            for sd in sorted(by[s]):
                cells = ['s=%d seed%d' % (s, sd)]
                for k in ks_here:
                    c = by[s][sd].get(k)
                    if not c:
                        cells.append('n/a')
                    elif len(c['per_seed']) != 5:
                        cells.append('%.2f ± %.2f (n=%d)'
                                     % (c['mean'], c['std'], len(c['per_seed'])))
                    else:
                        cells.append('%.2f ± %.2f' % (c['mean'], c['std']))
                lines.append('| ' + ' | '.join(cells) + ' |')
        lines.append('')

        pub = PUBLISHED.get((ds, arm))
        if pub and 1 in by.get(1, {}).get(0, {}):
            c = by[1][0][1]
            ok = abs(c['mean'] - pub[0]) <= 0.05
            lines.append('- k=1 sanity (s=1 seed0): measured %.2f, published %.2f '
                         '-> %s' % (c['mean'], pub[0],
                                    'reproduces' if ok else 'DEVIATES'))
            lines.append('')

        if 1 in by and 5 in by:
            hdr = ['test k', 'Delta(s5-s1), seeds 0/0', 'paired 95% CI',
                   'pairing means', 'sign stable']
            lines.append('| ' + ' | '.join(hdr) + ' |')
            lines.append('|' + '---|' * len(hdr))
            for k in ks_here:
                p1 = [(sd, by[1][sd][k]['per_seed']) for sd in sorted(by[1])
                      if k in by[1][sd]]
                p5 = [(sd, by[5][sd][k]['per_seed']) for sd in sorted(by[5])
                      if k in by[5][sd]]
                if not p1 or not p5:
                    continue
                if len({len(ps) for _s, ps in p1 + p5}) != 1:
                    lines.append('| %d | n/a | n/a | episode counts differ | n/a |' % k)
                    continue
                pair_means = []
                ci_txt = 'n/a'
                for sda, pa in p1:
                    for sdb, pb in p5:
                        m, lo, hi = paired_ci([b - a for a, b in zip(pa, pb)])
                        pair_means.append(m)
                        if sda == 0 and sdb == 0:
                            ci_txt = '[%+.2f, %+.2f]' % (lo, hi)
                stable = 'yes' if (min(pair_means) > 0 or max(pair_means) < 0) else 'no'
                lead = pair_means[0] if len(pair_means) == 1 else None
                head = ('%+.2f' % lead) if lead is not None else \
                       '%+.2f .. %+.2f' % (min(pair_means), max(pair_means))
                lines.append('| %d | %s | %s | %s | %s |'
                             % (k, head, ci_txt,
                                ' '.join('%+.2f' % x for x in pair_means), stable))
                rows.append({'dataset': ds, 'variant': arm, 'test_k': k,
                             'delta_00': ci_txt,
                             'pairing_means': ';'.join('%.4f' % x for x in pair_means),
                             'pairing_min': '%.4f' % min(pair_means),
                             'pairing_max': '%.4f' % max(pair_means),
                             'sign_stable': stable})
            lines.append('')

        for s in sorted(by):
            for sd in sorted(by[s]):
                c1, c10 = by[s][sd].get(1), by[s][sd].get(10)
                if not (c1 and c10):
                    continue
                m, lo, hi = welch_ci(c1['per_seed'], c10['per_seed'])
                lines.append('- endpoint change k=10 minus k=1, s=%d seed%d: %.2f -> %.2f, diff %+.2f, '
                             'non-paired 95%% CI [%+.2f, %+.2f]'
                             % (s, sd, c1['mean'], c10['mean'], m, lo, hi))
        lines.append('')

    lines.append('## Sources')
    lines.append('')
    for key in sorted(runs):
        for k in sorted(runs[key]):
            lines.append('- %s variant=%s s=%d seed=%d k=%d: %s'
                         % (key[0], key[1], key[2], key[3], k, runs[key][k]['dir']))
    lines.append('')

    os.makedirs(os.path.dirname(OUT_MD), exist_ok=True)
    with open(OUT_MD, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    if rows:
        with open(OUT_CSV, 'w', encoding='utf-8', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    print('wrote %s (%d delta rows)' % (OUT_MD, len(rows)))


if __name__ == '__main__':
    main()
