#!/usr/bin/env python
"""P4 aggregate: read every P0/P1/P2/P3 (+ addendum-F official anchor) result
JSON on disk and emit tidy CSVs into paper2/tables/. No number is hand-typed:
everything here comes from the per-seed summary.json the evaluation runs wrote.

Outputs
  p4_cells.csv    one row per atomic reading (phase,cell,rule,eval_seed)
  p4_summary.csv  one row per cell (mean, pop-std, t-CI of the mean, n)
  p4_paired.csv   same-k cross-condition / cross-rule / cross-arm paired deltas
  p4_slopes.csv   k=10 minus k=1 endpoint change per weight/rule (Welch)
  p4_multiplicity.csv  explicit Holm families and seed-matched sensitivity

Interval convention is the single one in statutil.py: paired same-episode
comparisons use t(0.975, n-1); cross-k / cross-sample-size comparisons use
Welch-Satterthwaite. This mirrors p2_report.py and p3_report.py so the values
generated here must equal those reports.
"""
import csv
import glob
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from statutil import paired_ci, welch, tq, p_from_ci, holm  # noqa: E402

RES = os.path.join(ROOT, 'paper2', 'results')
OFFICIAL_ROOT = os.path.join(ROOT, 'results_official')
OUT = os.path.join(ROOT, 'paper2', 'tables')
DATASETS = ['DeepCrack', 'CrackForest', 'LCSD']
RULES = ['A', 'B', 'C', 'C2']
# Display names for the four fusion rules. The archived cells key them A/B/C/C2,
# but those letters collide with the configuration letters of the recipe ladder,
# where A is a leaner CrackNex variant -- the naming conflict the 2026-12-08
# review flagged. The manuscript therefore prints what each rule does. Lookup
# keys are untouched, so no cell, interval or p-value can move with this map.
RULE_DISPLAY = {'A': 'Pool', 'B': 'Avg', 'C': 'Vote', 'C2': 'Union'}
RULE_NAMES_TXT = ('Pool is the native prototype pooling, Avg averages the per-support '
                  'softmax maps, Vote takes a per-pixel majority vote that ties to '
                  'background at even k, and Union the mask union, retained as a '
                  'sanity check on Vote.')
KGRID = [1, 2, 3, 5, 10]


def jload(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def parse_arm(text):
    m = re.search(r'_([AHDSB])_s\d', text)
    if m:
        return m.group(1)
    if text.startswith('H_shot'):
        return 'H'
    return '?'


def train_from_cfg(d, default_shot=None, default_seed=0):
    tc = d.get('training_config') or {}
    shot = tc.get('shot', default_shot)
    seed = tc.get('seed', default_seed)
    ep = tc.get('episode')
    return shot, seed, ep


def git_of(d):
    return d.get('git', '?')


# ---------------------------------------------------------------------------
# cell discovery
# ---------------------------------------------------------------------------
def cells_scalar():
    """Yield dict rows for P0/P1/P2 and official-anchor cells (scalar per_seed)."""
    out = []

    # P0: p0/<ds>/H_shot<train>/k<eval>
    for ds in DATASETS:
        for d in glob.glob(os.path.join(RES, 'p0', ds, 'H_shot*', 'k*')):
            summ = os.path.join(d, 'summary.json')
            if not os.path.exists(summ):
                continue
            train_shot = int(re.search(r'H_shot(\d+)', d).group(1))
            eval_k = int(re.search(r'k(\d+)$', d).group(1))
            s = jload(summ)
            out.append({
                'phase': 'p0', 'dataset': ds, 'arm': 'H',
                'train_shot': train_shot, 'train_seed': s.get('training_config', {}).get('seed', 0),
                'eval_k': eval_k, 'condition': 'clean', 'rule': 'native',
                'per_seed': s['per_seed_miou'], 'seeds': s.get('seeds'),
                'weight': s.get('weight'), 'git': git_of(s),
                'ep': s.get('training_config', {}).get('episode'),
                'src': os.path.relpath(summ, ROOT).replace('\\', '/'),
            })

    # P1: p1/<cellname>/k<eval>  (skip the nested ep20 s5/s10/s15 blocks; the
    #     parent k<eval>/summary.json already carries all 20 reads)
    for cd in sorted(glob.glob(os.path.join(RES, 'p1', '*/k*'))):
        summ = os.path.join(cd, 'summary.json')
        if not os.path.exists(summ):
            continue
        rel = os.path.relpath(cd, ROOT).replace('\\', '/')
        cell = os.path.basename(os.path.dirname(cd))
        m = re.search(r'k(\d+)$', cd)
        if not m:
            continue
        eval_k = int(m.group(1))
        dm = re.search(r'(DeepCrack|CrackForest|LCSD)', cell)
        ds = dm.group(1)
        s = jload(summ)
        tshot, tseed, ep = train_from_cfg(s)
        out.append({
            'phase': 'p1', 'dataset': ds, 'arm': parse_arm(cell),
            'train_shot': tshot, 'train_seed': tseed,
            'eval_k': eval_k, 'condition': 'clean', 'rule': 'native',
            'per_seed': s['per_seed_miou'], 'seeds': s.get('seeds'),
            'weight': s.get('weight'), 'git': git_of(s), 'ep': ep,
            'ep20': cell.endswith('_ep20'),
            'cell': cell,
            'src': rel,
        })

    # P2: p2/<ds>/<cond>/k<eval>   (skip _control_noop; it is the clean identity)
    for ds in DATASETS:
        for cond in sorted(os.listdir(os.path.join(RES, 'p2', ds))):
            if cond.startswith('_'):
                continue
            for d in glob.glob(os.path.join(RES, 'p2', ds, cond, 'k*')):
                summ = os.path.join(d, 'summary.json')
                if not os.path.exists(summ):
                    continue
                eval_k = int(re.search(r'k(\d+)$', d).group(1))
                s = jload(summ)
                surv = None
                sp = os.path.join(d, 'survival.json')
                if os.path.exists(sp):
                    surv = jload(sp).get('surviving_share')
                tshot, tseed, ep = train_from_cfg(s)
                kind, _, level = cond.partition('_')
                out.append({
                    'phase': 'p2', 'dataset': ds, 'arm': 'H',
                    'train_shot': tshot, 'train_seed': tseed,
                    'eval_k': eval_k, 'condition': cond, 'rule': 'native',
                    'kind': kind, 'level': level, 'surviving_share': surv,
                    'per_seed': s['per_seed_miou'], 'seeds': s.get('seeds'),
                    'weight': s.get('weight'), 'git': git_of(s), 'ep': ep,
                    'src': os.path.relpath(summ, ROOT).replace('\\', '/'),
                })

    # official anchor (addendum F): results_official/LCSD/<weight>_k<eval> or base
    idxp = os.path.join(RES, 'p1', 'official_anchor_index.json')
    if os.path.exists(idxp):
        idx = jload(idxp)
        for c in idx['cells']:
            summ = os.path.join(OFFICIAL_ROOT, c['dir'], 'summary.json')
            if not os.path.exists(summ):
                continue
            s = jload(summ)
            wshot = 1 if '_1shot_' in c['weight'] else 5
            out.append({
                'phase': 'official', 'dataset': 'LCSD', 'arm': 'official',
                'train_shot': wshot, 'train_seed': 'official',
                'eval_k': c['test_shot'], 'condition': 'clean', 'rule': 'native',
                'per_seed': s['per_seed_miou'], 'seeds': s.get('seeds'),
                'weight': s.get('weight'), 'git': git_of(s),
                'ep': s.get('note', ''), 'official_weight': c['weight'],
                'src': os.path.relpath(summ, ROOT).replace('\\', '/'),
            })
    return out


def cells_p3():
    """P3: p3/<ds>/k<eval>/<cond> -> per_seed_miou is a dict keyed A/B/C/C2."""
    out = []
    for ds in DATASETS:
        for d in glob.glob(os.path.join(RES, 'p3', ds, 'k*', '*')):
            summ = os.path.join(d, 'summary.json')
            if not os.path.exists(summ):
                continue
            cond = os.path.basename(d)
            eval_k = int(re.search(r'k(\d+)$', os.path.dirname(d)).group(1))
            s = jload(summ)
            wpath = s.get('weight', '')
            wm = re.search(r'(\d+)shot', wpath)
            sm = re.search(r'seed(\d+)', wpath)
            # P3 always runs the published H s=1 seed0 weight; summary['shot'] is
            # the number of TEST supports (eval_k), not the training shot.
            train_shot = int(wm.group(1)) if wm else 1
            train_seed = sm.group(1) if sm else '0'
            for rule in RULES:
                out.append({
                    'phase': 'p3', 'dataset': ds, 'arm': 'H',
                    'train_shot': train_shot, 'train_seed': train_seed,
                    'eval_k': eval_k, 'condition': cond, 'rule': rule,
                    'per_seed': s['per_seed_miou'][rule], 'seeds': s.get('seeds'),
                    'weight': s.get('weight'), 'git': git_of(s),
                    'mean': s['mean_miou'][rule], 'std': s['std_miou'][rule],
                    'src': os.path.relpath(summ, ROOT).replace('\\', '/'),
                })
    return out


# ---------------------------------------------------------------------------
# clean baseline per dataset for same-k paired deltas (P2)
# ---------------------------------------------------------------------------
def clean_baseline():
    """{dataset: {k: [per-seed clean vector]}} from the native H s=1 seed0 cells."""
    bl = {ds: {} for ds in DATASETS}
    for ds, src in [
        ('DeepCrack', 'p0/DeepCrack/H_shot1/k%d/summary.json'),
        ('CrackForest', 'p0/CrackForest/H_shot1/k%d/summary.json'),
        ('LCSD', 'p1/EVAL_LCSD_H_s1/k%d/summary.json'),
    ]:
        for k in KGRID:
            p = os.path.join(RES, src % k)
            if os.path.exists(p):
                bl[ds][k] = jload(p)['per_seed_miou']
    return bl


# ---------------------------------------------------------------------------
# write the tidy long table
# ---------------------------------------------------------------------------
def write_cells(rows):
    path = os.path.join(OUT, 'p4_cells.csv')
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['phase', 'dataset', 'arm', 'train_shot', 'train_seed',
                    'eval_k', 'condition', 'rule', 'eval_seed', 'miou',
                    'surviving_share', 'kind', 'level', 'git', 'weight', 'source'])
        n = 0
        for r in rows:
            seeds = r.get('seeds') or list(range(len(r['per_seed'])))
            for sd, miou in zip(seeds, r['per_seed']):
                w.writerow([r['phase'], r['dataset'], r['arm'], r['train_shot'],
                            r['train_seed'], r['eval_k'], r['condition'], r['rule'],
                            sd, round(miou, 4),
                            r.get('surviving_share'), r.get('kind', ''), r.get('level', ''),
                            r.get('git', ''), r.get('weight', ''), r['src']])
                n += 1
    return path, n


def write_summary(rows):
    path = os.path.join(OUT, 'p4_summary.csv')
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['phase', 'dataset', 'arm', 'train_shot', 'train_seed',
                    'eval_k', 'condition', 'rule', 'n', 'mean', 'std',
                    'ci95_low', 'ci95_high', 'surviving_share', 'source'])
        for r in rows:
            xs = r['per_seed']
            n = len(xs)
            mean = sum(xs) / n
            sd = (sum((x - mean) ** 2 for x in xs) / (n - 1)) ** 0.5 if n > 1 else 0.0
            t = tq(n - 1) if n > 1 else float('nan')
            half = t * sd / (n ** 0.5) if n > 1 else 0.0
            w.writerow([r['phase'], r['dataset'], r['arm'], r['train_shot'],
                        r['train_seed'], r['eval_k'], r['condition'], r['rule'],
                        n, round(mean, 4), round(sd, 4),
                        round(mean - half, 4), round(mean + half, 4),
                        r.get('surviving_share'), r['src']])
    return path


def write_paired(rows):
    """Cross-arm / cross-condition deltas at the SAME (dataset, eval_k, seed set)."""
    bl = clean_baseline()
    path = os.path.join(OUT, 'p4_paired.csv')
    rowsout = []
    # P2 corruption vs its own clean baseline at same k (paired)
    for r in rows:
        if r['phase'] != 'p2':
            continue
        base = bl[r['dataset']].get(r['eval_k'])
        if not base or len(base) != len(r['per_seed']):
            continue
        diffs = [a - b for a, b in zip(r['per_seed'], base)]
        m, ci, _ = paired_ci(diffs)
        rowsout.append(['p2_vs_clean', r['dataset'], 'native', r['condition'],
                        r['eval_k'], '', m, ci[0], ci[1], len(diffs),
                        r.get('surviving_share'), 'paired', r['src']])
    # P3 rule vs rule A at same (dataset, eval_k, condition) (paired)
    p3 = {(r['dataset'], r['eval_k'], r['condition']): r for r in rows if r['phase'] == 'p3'}
    for (ds, k, cond), base in list(p3.items()):
        if cond != 'clean' or base['rule'] != 'A':
            continue
    # collect per (dataset,k,cond) rule vectors
    bycell = {}
    for r in rows:
        if r['phase'] == 'p3':
            bycell.setdefault((r['dataset'], r['eval_k'], r['condition']), {})[r['rule']] = r
    for (ds, k, cond), rules in bycell.items():
        if 'A' not in rules:
            continue
        a = rules['A']['per_seed']
        for rl in ('B', 'C', 'C2'):
            if rl not in rules:
                continue
            v = rules[rl]['per_seed']
            if len(v) != len(a):
                continue
            diffs = [x - y for x, y in zip(v, a)]
            m, ci, _ = paired_ci(diffs)
            rowsout.append(['p3_rule_vs_A', ds, rl, cond, k, '', m, ci[0], ci[1],
                            len(diffs), '', 'paired', rules[rl]['src']])
    # P1 addendum F official native vs our H native at LCSD same k (paired) is a
    # cross-recipe comparison, kept as p1_arm_vs_arm below (same seeds).
    # P0/P1 same-k cross-arm deltas (H s5 vs H s1 etc.) at same dataset/eval_k
    byarm = {}
    for r in rows:
        if r['phase'] in ('p0', 'p1') and r['condition'] == 'clean' and len(r['per_seed']) == 5:
            byarm.setdefault((r['dataset'], r['eval_k']), []).append(r)
    for (ds, k), grp in byarm.items():
        ref = next((g for g in grp if g['arm'] == 'H' and g['train_shot'] == 1
                    and g['train_seed'] == 0 and g['phase'] == 'p0'
                    and not g.get('ep20')), None)
        if ref is None:
            ref = next((g for g in grp if g['arm'] == 'H' and g['train_shot'] == 1
                        and g['train_seed'] == 0), None)
        if ref is None:
            continue
        for g in grp:
            if g is ref or (g['arm'], g['train_shot'], g['train_seed']) == (ref['arm'], ref['train_shot'], ref['train_seed']):
                continue
            if g.get('ep20') or ref.get('ep20'):
                continue
            v = g['per_seed']
            a = ref['per_seed']
            if len(v) != len(a):
                continue
            diffs = [x - y for x, y in zip(v, a)]
            m, ci, _ = paired_ci(diffs)
            label = '%s_s%d_seed%s' % (g['arm'], g['train_shot'], g['train_seed'])
            rowsout.append(['p1_arm_vs_H_s1s0', ds, label, 'clean', k, '',
                            m, ci[0], ci[1], len(diffs), '', 'paired', g['src']])

    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['family', 'dataset', 'treatment', 'condition', 'eval_k',
                    'rule', 'delta_mean', 'ci95_low', 'ci95_high', 'n',
                    'surviving_share', 'method', 'source'])
        for row in rowsout:
            w.writerow([row[0], row[1], row[2], row[3], row[4], row[5],
                        round(row[6], 4), round(row[7], 4), round(row[8], 4),
                        row[9], row[10], row[11], row[12]])
    return path, len(rowsout)


def write_slopes(rows):
    """Endpoint changes k=10 minus k=1, with sample-SD Welch inference.

    The same evaluation-seed schedule is also analysed as a seed-matched
    sensitivity contrast. Episodes at k=1 are not nested inside k=10, so this is
    not presented as the primary paired analysis. Holm families are explicit:
    native_H has 18 tests, p3_rule has 12, official_anchor has 2, and p2_heavy
    has 12. No family is silently pooled with another.
    """
    path = os.path.join(OUT, 'p4_slopes.csv')
    out = []

    def put(family, kind, ds, weight_label, rule, cond, k1, k10):
        if not k1 or not k10 or len(k1) < 2 or len(k10) < 2:
            return
        g, ci, df = welch(k10, k1)
        paired, pci, pdf = paired_ci([b - a for a, b in zip(k1, k10)]) \
            if len(k1) == len(k10) else (None, (None, None), None)
        out.append({
            'family': family, 'kind': kind, 'dataset': ds,
            'weight': weight_label, 'rule': rule, 'condition': cond,
            'k1': 1, 'k10': 10, 'endpoint_change': g,
            'ci95_low': ci[0], 'ci95_high': ci[1],
            'n_k1': len(k1), 'n_k10': len(k10), 'welch_df': df,
            'method': 'welch_sample_sd', 'p_raw': p_from_ci(g, ci, df),
            'paired_change': paired, 'paired_low': pci[0], 'paired_high': pci[1],
            'paired_df': pdf,
            'paired_p': p_from_ci(paired, pci, pdf) if paired is not None else None,
        })

    # All 18 native-H training arms, not only the two seed-0 rows in the old table.
    native = {}
    for r in rows:
        if (r['phase'] in ('p0', 'p1') and r['arm'] == 'H'
                and r['condition'] == 'clean' and not r.get('ep20')
                and r['train_shot'] in (1, 5) and len(r['per_seed']) == 5):
            native.setdefault((r['dataset'], int(r['train_shot']), str(r['train_seed'])), {})[
                r['eval_k']] = r['per_seed']
    for (ds, shot, seed), ks in sorted(native.items()):
        put('native_H', 'native_H', ds, 'H_s%d_seed%s' % (shot, seed),
            'native', 'clean', ks.get(1), ks.get(10))

    # P3 always uses H 1-shot seed0; state that in the weight label itself.
    for ds in DATASETS:
        for rule in RULES:
            p1 = os.path.join(RES, 'p3', ds, 'k1', 'clean', 'summary.json')
            p10 = os.path.join(RES, 'p3', ds, 'k10', 'clean', 'summary.json')
            k1 = jload(p1)['per_seed_miou'][rule] if os.path.exists(p1) else None
            k10 = jload(p10)['per_seed_miou'][rule] if os.path.exists(p10) else None
            put('p3_rule', 'p3_rule', ds, 'H_s1_seed0', rule, 'clean', k1, k10)

    # Official anchor is a separate two-test family, never pooled with H.
    idxp = os.path.join(RES, 'p1', 'official_anchor_index.json')
    if os.path.exists(idxp):
        byw = {}
        for c in jload(idxp)['cells']:
            summ = os.path.join(OFFICIAL_ROOT, c['dir'], 'summary.json')
            if os.path.exists(summ):
                byw.setdefault(c['weight'], {})[c['test_shot']] = jload(summ)['per_seed_miou']
        for w, ks in sorted(byw.items()):
            put('official_anchor', 'official_native', 'LCSD', w, 'native', 'clean',
                ks.get(1), ks.get(10))

    # Holm correction is applied within each named family only.
    for family in sorted({r['family'] for r in out}):
        group = [r for r in out if r['family'] == family]
        for key, padj in zip(group, holm([r['p_raw'] for r in group])):
            key['p_holm'] = padj
            key['survives_holm'] = padj < 0.05
        group = [r for r in group if r['paired_p'] is not None]
        for key, padj in zip(group, holm([r['paired_p'] for r in group])):
            key['paired_p_holm'] = padj
            key['paired_survives_holm'] = padj < 0.05

    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        fields = ['family', 'kind', 'dataset', 'weight', 'rule', 'condition',
                  'k1', 'k10', 'endpoint_change', 'ci95_low', 'ci95_high',
                  'n_k1', 'n_k10', 'welch_df', 'method', 'p_raw', 'p_holm',
                  'survives_holm', 'paired_change', 'paired_low', 'paired_high',
                  'paired_df', 'paired_p', 'paired_p_holm', 'paired_survives_holm']
        w.writerow(fields)
        for r in out:
            w.writerow([r.get(k) for k in fields])

    # A compact, human-readable multiplicity ledger used by the manuscript.
    mpath = os.path.join(OUT, 'p4_multiplicity.csv')
    with open(mpath, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['family', 'dataset', 'weight', 'rule', 'method', 'effect',
                    'ci95_low', 'ci95_high', 'p_raw', 'p_holm', 'survives_holm'])
        for r in out:
            for method, pkey, hkey, skey in (
                    ('welch_sample_sd', 'p_raw', 'p_holm', 'survives_holm'),
                    ('seed_matched_sensitivity', 'paired_p', 'paired_p_holm',
                     'paired_survives_holm')):
                if r.get(pkey) is None:
                    continue
                w.writerow([r['family'], r['dataset'], r['weight'], r['rule'], method,
                            r['endpoint_change'] if method == 'welch_sample_sd' else r['paired_change'],
                            r['ci95_low'] if method == 'welch_sample_sd' else r['paired_low'],
                            r['ci95_high'] if method == 'welch_sample_sd' else r['paired_high'],
                            r[pkey], r[hkey], r[skey]])
    return path, len(out)


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = cells_scalar() + cells_p3()
    p1, nc = write_cells(rows)
    p2 = write_summary(rows)
    p3, npair = write_paired(rows)
    p4, nslope = write_slopes(rows)
    print('discovered %d cells, %d atomic readings' % (len(rows), nc))
    print('wrote:')
    for p in (p1, p2, p3, p4):
        print('  ', p)
    print('paired deltas: %d ; slopes: %d' % (npair, nslope))


if __name__ == '__main__':
    main()
