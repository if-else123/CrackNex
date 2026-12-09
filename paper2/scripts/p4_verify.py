#!/usr/bin/env python
"""P4 verify: parse the already-published P2_report.md and P3_report.md result
tables and assert they equal the values in the generated paper2/tables CSVs.

This is the control that lets "the generated tables are correct" be a measured
claim rather than an eyeball check. It is intentionally a *reimplementation* of
the comparison path: it re-reads the per-seed JSONs through p4_aggregate's own
loader and then reconciles against BOTH the report text and the CSV.

A negative here means either the report moved (regenerate) or the aggregator
disagrees with the report path (a real bug) - in both cases stop and investigate
before the values reach any table or figure.
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import csv  # noqa: E402
from p4_aggregate import cells_scalar, cells_p3, clean_baseline  # noqa: E402
from statutil import paired_ci, welch, mean_sd  # noqa: E402

RESULTS = os.path.join(ROOT, 'paper2', 'results')
TABLES = os.path.join(ROOT, 'paper2', 'tables')
TOL = 0.011  # the reports round to 2dp; allow half a cent + slack

fails = []


def check(name, got, want, tol=TOL):
    ok = abs(got - want) <= tol
    if not ok:
        fails.append('%s: got %.4f want %.4f' % (name, got, want))
    return ok


def parse_ci(text):
    m = re.search(r'\[([+-]?\d+\.\d+),\s*([+-]?\d+\.\d+)\]', text)
    return (float(m.group(1)), float(m.group(2))) if m else (None, None)


def rows_of(md_path, section_marker):
    with open(md_path, encoding='utf-8') as f:
        txt = f.read()
    blk = re.search(re.escape(section_marker) + r'.*?(?=\n## |\Z)', txt, re.S)
    if not blk:
        return []
    out = []
    for line in blk.group(0).splitlines():
        line = line.strip()
        if line.startswith('|') and not set(line) <= set('|-: '):
            cells = [c.strip() for c in line.strip('|').split('|')]
            if cells and cells[0] not in ('dataset',) and '---' not in cells[0]:
                out.append(cells)
    return out


def load_csv(name):
    with open(os.path.join(TABLES, name), encoding='utf-8') as f:
        return list(csv.DictReader(f))


def load_result_csv(rel):
    with open(os.path.join(RESULTS, rel), encoding='utf-8') as f:
        return list(csv.DictReader(f))


def reconcile_p0(ix):
    """test_budget H s=1 seed0 means vs the canonical p0a_table.csv."""
    n = 0
    for r in load_result_csv('p0/p0a_table.csv'):
        ds, k = r['dataset'], int(r['k'])
        if ds not in ('DeepCrack', 'CrackForest'):
            continue
        v = cell_or_none(ix, 'p0', ds, 'H', 1, '0', k, 'clean', 'native')
        if v is None:
            fails.append('p0a %s k=%d not in ix' % (ds, k))
            continue
        check('p0a %s k=%d mean' % (ds, k), mean_sd(v)[0], float(r['mean']), tol=0.006)
        n += 1
    return n


def reconcile_seed_variance(ix):
    """tbl_seed_variance triples vs the canonical seed_variance.csv (k=5)."""
    n = 0
    for r in load_result_csv('p1/seed_variance.csv'):
        if int(r['test_k']) != 5 or r['variant'] != 'aspp_ssp':
            continue
        ds = r['dataset']
        if len(r['s1_seeds'].split(';')) < 2:
            continue  # single-seed rows are not in the 3-seed table
        for arm, col in (('1', 's1_values'), ('5', 's5_values')):
            want = [float(x) for x in r[col].split(';')]
            got = []
            for tseed in range(len(want)):
                v = None
                for phase in ('p0', 'p1'):
                    cand = cell_or_none(ix, phase, ds, 'H', int(arm), str(tseed),
                                        5, 'clean', 'native')
                    if cand is not None and len(cand) == 5:
                        v = cand
                        break
                if v is None:
                    fails.append('seed_variance %s s=%s seed%d missing' % (ds, arm, tseed))
                    got = None
                    break
                got.append(round(mean_sd(v)[0], 2))
            if got is None:
                continue
            for i, (g, w) in enumerate(zip(got, want)):
                check('seed_var %s s=%s seed%d' % (ds, arm, i), g, w, tol=0.006)
            n += 1
    return n


def cell_or_none(ix, *key):
    return ix.get(tuple(key))


def main():
    from p4_tables import index_scalar  # same keying the tables use
    rows = cells_scalar() + cells_p3()
    ix = index_scalar(rows)
    bl = clean_baseline()

    # ---- index the generated paired / slope rows --------------------------
    paired = load_csv('p4_paired.csv')
    slopes = load_csv('p4_slopes.csv')

    p2_map = {}
    for r in paired:
        if r['family'] == 'p2_vs_clean':
            cond = r['condition']
            p2_map[(r['dataset'], cond, int(r['eval_k']))] = (
                float(r['delta_mean']), (float(r['ci95_low']), float(r['ci95_high'])))
    slope_map = {}
    for r in slopes:
        if r['family'] == 'p3_rule':
            slope_map[(r['dataset'], r['rule'])] = (
                float(r['endpoint_change']), (float(r['ci95_low']), float(r['ci95_high'])))

    # ---- P2 report, section 1 --------------------------------------------
    p2md = os.path.join(RESULTS, 'p2', 'P2_report.md')
    n2 = 0
    for c in rows_of(p2md, '## 1. Paired effect of corrupting the support mask'):
        ds, corruption, k = c[0], c[1], int(c[2])
        delta = float(re.search(r'([+-]?\d+\.\d+)', c[5]).group(1))
        ci = parse_ci(c[5])
        key = (ds, corruption.replace('/', '_'), k)
        if key not in p2_map:
            fails.append('P2 cell missing from CSV: %s' % (key,))
            continue
        g = p2_map[key]
        check('P2 %s delta' % (key,), g[0], delta)
        if ci[0] is not None:
            check('P2 %s ci_low' % (key,), g[1][0], ci[0])
            check('P2 %s ci_high' % (key,), g[1][1], ci[1])
        n2 += 1

    # ---- P3 report, section 3 (slopes) -----------------------------------
    p3md = os.path.join(RESULTS, 'p3', 'P3_report.md')
    n3 = 0
    for c in rows_of(p3md, '## 3. the same grid, read as a test-side endpoint change'):
        # This section also contains the Holm table. Only the endpoint table has
        # an interval in its final column.
        if len(c) < 5 or c[1] not in ('A', 'B', 'C', 'C2') or '[' not in c[4]:
            continue
        ds, rule = c[0], c[1]
        change = float(re.search(r'([+-]?\d+\.\d+)', c[4]).group(1))
        ci = parse_ci(c[4])
        key = (ds, rule)
        if key not in slope_map:
            fails.append('P3 endpoint change missing from CSV: %s' % (key,))
            continue
        g = slope_map[key]
        check('P3 %s endpoint change' % (key,), g[0], change)
        if ci[0] is not None:
            check('P3 %s ci_low' % (key,), g[1][0], ci[0])
            check('P3 %s ci_high' % (key,), g[1][1], ci[1])
        n3 += 1
    if n3 != 12:
        fails.append('P3 endpoint rows reconciled: %d, expected 12' % n3)

    # ---- canonical CSV artifacts (P0 test_budget + P1 seed_variance) ------
    n0 = reconcile_p0(ix)
    nsv = reconcile_seed_variance(ix)

    native_n = sum(1 for r in slopes if r['family'] == 'native_H')
    p3_n = sum(1 for r in slopes if r['family'] == 'p3_rule')
    if native_n != 18:
        fails.append('native_H family has %d tests, expected 18' % native_n)
    if p3_n != 12:
        fails.append('p3_rule family has %d tests, expected 12' % p3_n)
    for r in slopes:
        for key in ('p_holm', 'paired_p_holm'):
            if r.get(key) not in (None, '') and not (0.0 <= float(r[key]) <= 1.0):
                fails.append('invalid adjusted p-value in %s' % key)

    print('P2 report rows reconciled:      %d' % n2)
    print('P3 endpoint rows reconciled:     %d' % n3)
    print('P0 test_budget cells vs p0a:    %d' % n0)
    print('P1 seed_variance triples checked: %d' % nsv)
    if fails:
        print('\nFAIL (%d):' % len(fails))
        for f in fails:
            print('  -', f)
        sys.exit(1)
    print('\nOK: generated tables reproduce P2_report.md, P3_report.md, '
          'p0a_table.csv and seed_variance.csv within %.3f on every '
          'reconciled cell.' % TOL)


if __name__ == '__main__':
    main()
