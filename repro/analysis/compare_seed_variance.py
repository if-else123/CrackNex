"""Compare training-shot arms across training seeds and variants.

Reads every summary.json under paper2/results/, groups runs by
(dataset, variant, train_shot, train_seed), and reports per-k values for each
run, arm means over training seeds, and the seed-pairing interval of the
training-shot effect Delta(s=5 - s=1).

The variant is recovered from the recorded ablation flags, because two
variants on the same dataset share the same (shot, seed) key.

Delta is computed for every (s=1 seed, s=5 seed) pairing; no pairing is
assumed to be matched, so the report shows min and max over pairings
instead of a single number.

Writes paper2/results/p1/seed_variance.md and .csv (utf-8).
"""
import json
import os
from itertools import product

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
RESULTS = os.path.join(REPO, 'paper2', 'results')
OUT_MD = os.path.join(RESULTS, 'p1', 'seed_variance.md')
OUT_CSV = os.path.join(RESULTS, 'p1', 'seed_variance.csv')
KS = [1, 2, 3, 5, 10]


def arm_tag(flags):
    """Variant label from the ablation flags, same rule as train_ablation.py."""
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


def load_runs():
    runs = {}
    for root, _dirs, files in os.walk(RESULTS):
        if 'summary.json' not in files:
            continue
        path = os.path.join(root, 'summary.json')
        with open(path, 'r', encoding='utf-8') as f:
            s = json.load(f)
        cfg = s.get('training_config') or {}
        if 'shot' not in cfg:
            continue
        kdir = os.path.basename(root)
        if not (kdir.startswith('k') and kdir[1:].isdigit()):
            continue
        k = int(kdir[1:])
        arm = arm_tag(s.get('flags') or {})
        # The draw count belongs in the key: the LCSD 20-draw extension reruns
        # the same (dataset, variant, shot, seed) cells at k=1/5/10, and without
        # n in the key those means silently overwrite the 5-draw ones inside a
        # single row.
        n = len(s.get('per_seed_miou') or [])
        key = (s['dataset'], arm, int(cfg['shot']), int(cfg['seed']), n)
        run_dir = os.path.relpath(os.path.dirname(root), REPO).replace('\\', '/')
        runs.setdefault(key, {})[k] = {
            'mean': s['mean_miou'],
            'std': s['std_miou'],
            'n': len(s.get('per_seed_miou') or []),
            'dir': run_dir,
        }
    return runs


def fmt(x, nd=2):
    return 'n/a' if x is None else ('%.*f' % (nd, x))


def pop_std(vals):
    if len(vals) < 2:
        return None
    m = sum(vals) / len(vals)
    return (sum((v - m) ** 2 for v in vals) / len(vals)) ** 0.5


def main():
    runs = load_runs()
    groups = sorted({(d, a, n) for (d, a, _s, _sd, n) in runs})
    lines = ['# Seed-variance comparison: training shot s x test shot k', '',
             'Delta = s=5 minus s=1 at the same test k. Columns s1/s5 list the',
             'individual training seeds. Delta range = min..max over all',
             '(s=1 seed, s=5 seed) pairings; no pairing is treated as matched.',
             'Sections are split by variant because two variants of the same',
             'dataset share the same (shot, seed) key, and by draw count because',
             'the LCSD 20-draw extension re-measures some cells of the 5-draw',
             'grid.', '']
    rows = []
    for ds, arm, n in groups:
        s1 = {sd: runs[(d, a, 1, sd, n)] for (d, a, s, sd, n2) in runs
              if (d, a, n2) == (ds, arm, n) and s == 1}
        s5 = {sd: runs[(d, a, 5, sd, n)] for (d, a, s, sd, n2) in runs
              if (d, a, n2) == (ds, arm, n) and s == 5}
        if not s1 or not s5:
            continue
        seeds1 = sorted(s1)
        seeds5 = sorted(s5)
        lines.append('## %s, variant %s, %d support draws' % (ds, arm, n))
        lines.append('')
        hdr = ['k'] + ['s1.seed%d' % x for x in seeds1] + ['s5.seed%d' % x for x in seeds5]
        hdr += ['s1 mean', 's1 sd', 's5 mean', 's5 sd', 'Delta(mean)', 'Delta range']
        lines.append('| ' + ' | '.join(hdr) + ' |')
        lines.append('|' + '---|' * len(hdr))
        for k in KS:
            v1 = [s1[x].get(k, {}).get('mean') for x in seeds1]
            v5 = [s5[x].get(k, {}).get('mean') for x in seeds5]
            if all(v is None for v in v1) or all(v is None for v in v5):
                continue
            g1 = [v for v in v1 if v is not None]
            g5 = [v for v in v5 if v is not None]
            m1 = sum(g1) / len(g1)
            m5 = sum(g5) / len(g5)
            diffs = [b - a for a, b in product(g1, g5)]
            cells = [str(k)] + [fmt(v) for v in v1] + [fmt(v) for v in v5]
            cells += [fmt(m1), fmt(pop_std(g1), 3), fmt(m5), fmt(pop_std(g5), 3),
                      '%+.2f' % (m5 - m1), '%+.2f .. %+.2f' % (min(diffs), max(diffs))]
            lines.append('| ' + ' | '.join(cells) + ' |')
            rows.append({
                'dataset': ds, 'variant': arm, 'test_k': k,
                's1_seeds': ';'.join(str(x) for x in seeds1),
                's1_values': ';'.join(fmt(v) for v in v1),
                's5_seeds': ';'.join(str(x) for x in seeds5),
                's5_values': ';'.join(fmt(v) for v in v5),
                's1_mean': fmt(m1), 's1_sd': fmt(pop_std(g1), 3),
                's5_mean': fmt(m5), 's5_sd': fmt(pop_std(g5), 3),
                'delta_mean': '%+.2f' % (m5 - m1),
                'delta_min': '%+.2f' % min(diffs),
                'delta_max': '%+.2f' % max(diffs),
                'sign_stable': 'yes' if (min(diffs) > 0 or max(diffs) < 0) else 'no',
            })
        lines.append('')
    lines.append('Sources:')
    lines.append('')
    for key in sorted(runs):
        for k in sorted(runs[key]):
            lines.append('- %s variant=%s s=%d seed=%d draws=%d k=%d: %s'
                         % (key[0], key[1], key[2], key[3], key[4], k, runs[key][k]['dir']))
    lines.append('')

    os.makedirs(os.path.dirname(OUT_MD), exist_ok=True)
    with open(OUT_MD, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    cols = ['dataset', 'variant', 'test_k', 's1_seeds', 's1_values', 's5_seeds',
            's5_values', 's1_mean', 's1_sd', 's5_mean', 's5_sd', 'delta_mean',
            'delta_min', 'delta_max', 'sign_stable']
    with open(OUT_CSV, 'w', encoding='utf-8') as f:
        f.write(','.join(cols) + '\n')
        for r in rows:
            f.write(','.join(str(r[c]) for c in cols) + '\n')
    print('wrote %s' % OUT_MD)
    print('wrote %s' % OUT_CSV)


if __name__ == '__main__':
    main()
