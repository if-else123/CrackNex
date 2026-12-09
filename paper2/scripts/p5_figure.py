#!/usr/bin/env python
"""P5 figures: compose the journal figures from the raw tiles p5_vis.py dumped.

Why this exists: the stored per-panel PNGs are diagnostic stacks (two tiles per
row, PIL-drawn labels), not a page. A submission figure has to be one generated
artifact, laid out at column width, with labels that come from the ledger rather
than from a person reading scores off a picture. This script therefore

  * reads only ``paper2/results/p5/**/ledger.json`` and its ``tiles/*.npz``,
  * refuses any cell whose positive control did not pass (a picture is only
    usable if it reproduces the stored cell),
  * selects rows by the rule recorded in the ledger (worst / median / best by
    rule-A crack IoU, plus the largest |rule-minus-A| gap), never by eye,
  * writes vector PDF plus a 200-dpi PNG preview into paper2/figures/.

Two figures:
  fig_fusion_qual      same weight, four fusion rules, per-query maps
  fig_support_corrupt  the same support annotation under each frozen P2 operator
"""
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from p5_vis import colorize, overlay  # noqa: E402
from p4_aggregate import RULE_DISPLAY  # noqa: E402

P5 = os.path.join(ROOT, 'paper2', 'results', 'p5')
OUT = os.path.join(ROOT, 'paper2', 'figures')
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica'],
    'font.size': 6.5,
    'axes.linewidth': 0.5,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.02,
})

CORRUPT = ['erode_heavy', 'dilate_heavy', 'jitter_heavy', 'dropout_heavy']


def load_cell(dataset, subdir):
    """Return (ledger, tiles) for one P5 cell, refusing an uncontrolled cell."""
    d = os.path.join(P5, dataset, subdir)
    lp = os.path.join(d, 'ledger.json')
    if not os.path.exists(lp):
        raise SystemExit('missing ledger: %s' % lp)
    led = json.load(open(lp, encoding='utf-8'))
    ct = led.get('control', {})
    if not ct.get('pass'):
        raise SystemExit('control not passed for %s/%s (%s) - refusing to draw'
                         % (dataset, subdir, ct))
    tiles = {}
    for tp in led.get('tiles', []):
        fp = tp if os.path.isabs(tp) else os.path.join(ROOT, tp)
        if not os.path.exists(fp):
            raise SystemExit('ledger lists a tile that is absent: %s' % tp)
        z = np.load(fp, allow_pickle=False)
        tiles[os.path.basename(fp)[:-4]] = {k: z[k] for k in z.files}
    if not tiles:
        raise SystemExit('no tiles recorded for %s/%s (re-run p5_vis.py)'
                         % (dataset, subdir))
    return led, tiles


def tile(fig_axes, arr, title):
    fig_axes.imshow(arr)
    fig_axes.set_xticks([])
    fig_axes.set_yticks([])
    fig_axes.set_title(title, pad=1.5)
    for s in fig_axes.spines.values():
        s.set_visible(True)
        s.set_linewidth(0.4)
        s.set_color('#888888')


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + '.pdf'))
    fig.savefig(os.path.join(OUT, name + '.png'), dpi=200)
    plt.close(fig)
    print('wrote', os.path.join(OUT, name + '.pdf'))


# ---------------------------------------------------------------------------
ROLE_LABEL = {'median': 'median', 'best': 'best', 'worst': 'worst',
              'max_rule_gap_C2_vs_A': 'largest rule gap'}


def fig_fusion_qual(datasets=('DeepCrack', 'LCSD'), subdir='k10'):
    """Two ledger-recorded rows per dataset: the median query, then the
    largest rule-versus-native gap query where the cell recorded one and the
    best-ranked query otherwise.

    Both rows are taken from the ledger's ``selected`` map by their recorded
    role, so the choice is written in the artifact and does not depend on how
    the pictures look. The role actually used is returned and lands in
    figure_provenance.json, which is what the caption may claim.
    """
    rows = []
    rules = None
    for ds in datasets:
        led, tiles = load_cell(ds, subdir)
        if rules is None:
            rules = led['rules']
        elif rules != led['rules']:
            raise SystemExit('rule sets differ across cells: %s vs %s' % (rules, led['rules']))
        sel = led['selected']
        keys = list(sel)
        by_role = {sel[q]['role']: q for q in keys}
        if 'median' not in by_role:
            raise SystemExit('%s/%s: ledger records no median row' % (ds, subdir))
        pick = [by_role['median']]
        gap = [r for r in keys if sel[r]['role'].startswith('max_rule_gap')]
        if gap:
            pick.append(gap[0])
        elif 'best' in by_role:
            pick.append(by_role['best'])
        if len(pick) < 2:
            raise SystemExit('%s/%s: ledger has neither a max-gap nor a best row'
                             % (ds, subdir))
        for q in pick:
            rows.append((ds, q, led['selected'][q]['role'], tiles[q + '_k%d_%s' % (led['shot'], led['condition'])]))
    ncol = 2 + len(rules)
    fig, axes = plt.subplots(len(rows), ncol, figsize=(6.9, 1.62 * len(rows)),
                             squeeze=False)
    for i, (ds, q, role, t) in enumerate(rows):
        cls = int(t['cls'])
        iou = json.loads(str(t['iou_json']))
        tile(axes[i][0], t['rgb'], '%s\ninput' % ds)
        tile(axes[i][1], colorize(t['gt'], cls), 'ground truth')
        for j, r in enumerate(rules):
            lab = '%s\nIoU %s' % (RULE_DISPLAY.get(r, r), iou.get(r))
            tile(axes[i][2 + j], overlay(t['rgb'], t['pred_' + r], cls), lab)
        axes[i][0].set_ylabel('%s\n(%s)' % (q, ROLE_LABEL.get(role, role)), fontsize=6)
    fig.subplots_adjust(hspace=0.65, wspace=0.08)
    save(fig, 'fig_fusion_qual')
    return [(r[0], r[1], r[2], json.loads(str(r[3]['iou_json']))) for r in rows]


# ---------------------------------------------------------------------------
def fig_support_corrupt(datasets=('DeepCrack', 'LCSD')):
    """One support image per dataset, shown clean and under each frozen operator.

    Two things are checked rather than assumed. (1) The support identity must be
    the same in all five conditions, else the grid would compare different
    pictures; the P5 harness captures the pre-corruption draw, so this is
    verifiable. (2) The displayed row is the FIRST query in deterministic
    traversal order whose support is actually changed by all four operators
    (erode shrinks, dilate grows, jitter and dropout move pixels). The first
    query of the traversal leaves the dropout column untouched, which would make
    the figure read as "dropout does nothing to this mask" instead of "this
    particular block missed this crack"; the search rule is recorded in
    figure_provenance.json.
    """
    ncol = 2 + len(CORRUPT)          # input, clean, then one column per operator
    fig, axes = plt.subplots(len(datasets), ncol, figsize=(6.9, 1.9 * len(datasets)),
                             squeeze=False)
    report = []
    for i, ds in enumerate(datasets):
        led0, tiles0 = load_cell(ds, 'k1_clean')
        stok = [t.split('/')[-1][:-4] for t in led0['tiles']
                if os.path.basename(t).startswith('support_')]
        if not stok:
            raise SystemExit('no support tiles in %s/k1_clean' % ds)
        others = {}
        for cond in CORRUPT:
            led, tiles = load_cell(ds, 'k1_' + cond)
            others[cond] = tiles
        picked = None
        for cand in stok:
            qid = cand[len('support_'):-len('_k1_clean')]
            t0 = tiles0[cand]
            ids0 = json.loads(str(t0['ids_json']))
            j = 0                                   # first support of the draw
            n_clean = int((t0['clean'][j] == 1).sum())
            if n_clean == 0:
                continue
            counts, ok = {}, True
            for cond in CORRUPT:
                key = 'support_%s_k1_%s' % (qid, cond)
                if key not in others[cond]:
                    ok = False
                    break
                t = others[cond][key]
                if json.loads(str(t['ids_json'])) != ids0:
                    raise SystemExit('support identity differs in %s/%s' % (ds, cond))
                counts[cond] = int((t['corrupted'][j] == 1).sum())
            if not ok:
                continue
            if (counts['erode_heavy'] < n_clean and counts['dilate_heavy'] > n_clean
                    and counts['jitter_heavy'] != n_clean
                    and counts['dropout_heavy'] != n_clean):
                picked = (cand, qid, ids0, j, n_clean, counts)
                break
        if picked is None:
            raise SystemExit('%s: no recorded support is changed by all four '
                             'operators; refusing to draw a misleading row' % ds)
        cand, qid, ids0, j, n_clean, counts = picked
        t0 = tiles0[cand]
        tile(axes[i][0], t0['rgb'][j], '%s\nsupport %s' % (ds, ids0[j]))
        tile(axes[i][1], colorize(t0['clean'][j].astype(np.uint8), 1),
             'clean\n%d px' % n_clean)
        row = {'dataset': ds, 'support_id': ids0[j], 'query_row': cand,
               'selection_rule': 'first query in traversal order whose support is '
                                 'changed by all four heavy operators',
               'clean_px': n_clean, 'operators': {}}
        for k, cond in enumerate(CORRUPT):
            n = counts[cond]
            tile(axes[i][2 + k],
                 colorize(others[cond][cand.replace('_k1_clean', '_k1_' + cond)]['corrupted'][j]
                          .astype(np.uint8), 1),
                 '%s\n%d px\n%.0f%% of clean'
                 % (cond.replace('_heavy', ''), n, 100.0 * n / max(n_clean, 1)))
            row['operators'][cond] = {'crack_px': n,
                                      'share_of_clean': round(n / max(n_clean, 1), 4)}
        report.append(row)
    fig.subplots_adjust(hspace=0.5, wspace=0.08)
    save(fig, 'fig_support_corrupt')
    return report


# ---------------------------------------------------------------------------
def main():
    rows = fig_fusion_qual()
    sup = fig_support_corrupt()
    mp = os.path.join(P5, 'figure_provenance.json')
    with open(mp, 'w', encoding='utf-8') as f:
        json.dump({'fig_fusion_qual': [
                       {'dataset': d, 'query': q, 'role': r, 'iou_crack': i}
                       for d, q, r, i in rows],
                   'fig_support_corrupt': sup,
                   'note': 'labels are per-query crack-class IoU; the tables print '
                           'pooled-aggregate mIoU. See P5_report.md section 2.'},
                  f, indent=1)
    print('wrote', mp)
    for d, q, r, i in rows:
        print('fusion row: %s %s (%s) %s' % (d, q, r, i))
    for s in sup:
        print('support row: %s %s clean=%d %s' % (
            s['dataset'], s['support_id'], s['clean_px'],
            {k: v['crack_px'] for k, v in s['operators'].items()}))


if __name__ == '__main__':
    main()
