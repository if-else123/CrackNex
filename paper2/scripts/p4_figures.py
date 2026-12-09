#!/usr/bin/env python
"""P4 figures: vector figures for the CI submission from the same per-seed JSONs
the tables use (p4_aggregate discovery). No hand-typed numbers.

Style rules carried over from the SIVP figure gate and CI author guidelines:
sans-serif, no in-figure title (the caption lives in LaTeX), tight axes, saved
as PDF (vector) plus a PNG preview. Outputs land in paper2/figures/.

Four figures, one per Results claim:
  fig_budget_changes   seed-0 test-side k=10 minus k=1 endpoint changes
  fig_seed_variance    the shot effect sits inside the training-seed spread
  fig_fusion_change    LCSD endpoint change with the fusion rule
  fig_mask_dose       P2 paired delta vs surviving crack pixel share
"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from p4_aggregate import cells_scalar, cells_p3, clean_baseline, DATASETS, RULES, RULE_DISPLAY  # noqa: E402
from p4_tables import index_scalar  # noqa: E402
from statutil import paired_ci, welch, mean_sd  # noqa: E402

OUT = os.path.join(ROOT, 'paper2', 'figures')
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica'],
    'font.size': 8,
    'axes.linewidth': 0.8,
    'xtick.major.width': 0.8,
    'ytick.major.width': 0.8,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.02,
})
COL = {'1-shot': '#1f77b4', '5-shot': '#d62728'}


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + '.pdf'))
    fig.savefig(os.path.join(OUT, name + '.png'), dpi=200)
    plt.close(fig)
    print('wrote', os.path.join(OUT, name + '.pdf'))


# ---------------------------------------------------------------------------
def fig_budget_changes(ix):
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    x = []
    y = []
    lo = []
    hi = []
    col = []
    pos = []
    width = 0.38
    for i, ds in enumerate(DATASETS):
        for j, (lbl, tshot) in enumerate([('1-shot', 1), ('5-shot', 5)]):
            p01 = 'p0' if (tshot == 1 and ds != 'LCSD') else 'p1'
            if tshot == 5 and ds == 'DeepCrack':
                p01 = 'p0'
            v1 = index_cell(ix, p01, ds, 'H', tshot, '0', 1)
            v10 = index_cell(ix, p01, ds, 'H', tshot, '0', 10)
            if not v1 or not v10:
                continue
            g, ci, _ = welch(v10, v1)
            x.append(i + (j - 0.5) * width)
            y.append(g)
            lo.append(g - ci[0])
            hi.append(ci[1] - g)
            col.append(COL[lbl])
            pos.append(lbl)
    ax.errorbar(x, y, yerr=[lo, hi], fmt='o', ms=4, lw=0.9, capsize=2,
                ecolor='0.35', mfc='none', mec='none')
    ax.bar(x, y, width=width, color=col, alpha=0.85, edgecolor='none')
    ax.axhline(0, color='k', lw=0.7)
    ax.set_xticks(range(len(DATASETS)))
    ax.set_xticklabels(DATASETS)
    ax.set_ylabel('IoU endpoint change, $k=10$ minus $k=1$')
    handles = [plt.Rectangle((0, 0), 1, 1, color=COL[k]) for k in COL]
    ax.legend(handles, ['trained 1-shot', 'trained 5-shot'],
              fontsize=7, frameon=False, loc='lower left')
    save(fig, 'fig_budget_changes')


# ---------------------------------------------------------------------------
def fig_seed_variance(ix):
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    seen = []
    for ds in DATASETS:
        for j, tshot in enumerate([1, 5]):
            pts = []
            for tseed in (0, 1, 2):
                v = find_seed_cell(ix, ds, tshot, str(tseed), 5)
                if v is not None:
                    pts.append(mean_sd(v)[0])
            if len(pts) < 2:
                continue
            xi = len(seen)
            xs = [xi + (k - (len(pts) - 1) / 2) * 0.12 for k in range(len(pts))]
            ax.scatter(xs, pts, s=18, color=COL['%d-shot' % tshot], zorder=3)
            ax.plot([xi, xi], [min(pts), max(pts)], color='0.5', lw=0.8, zorder=2)
            seen.append((ds, tshot, xi, max(pts) - min(pts)))
    # annotate the LCSD 1-shot spread (the headline 2.91)
    for ds, tshot, xi, spread in seen:
        if ds == 'LCSD' and tshot == 1:
            v0 = find_seed_cell(ix, ds, tshot, '0', 5)
            v2 = find_seed_cell(ix, ds, tshot, '2', 5)
            top = max(mean_sd(v0)[0], mean_sd(v2)[0])
            ax.annotate('spread %.2f' % spread, xy=(xi, top), xytext=(xi + 0.25, top + 0.4),
                        fontsize=7, arrowprops=dict(arrowstyle='-', lw=0.6, color='0.4'))
    short = {'DeepCrack': 'DC', 'CrackForest': 'CF', 'LCSD': 'LCSD'}
    ax.set_xticks([e[2] for e in seen])
    ax.set_xticklabels([('%s\n%d' % (short[ds], t)) for ds, t, xi, sp in seen], fontsize=7)
    ax.set_ylabel('mean IoU at $k{=}5$')
    ax.set_xlim(-0.6, len(seen) - 0.4)
    save(fig, 'fig_seed_variance')


# ---------------------------------------------------------------------------
def fig_fusion_change(ix):
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    for i, ds in enumerate(DATASETS):
        for j, rule in enumerate(RULES):
            v1 = cell(ix, 'p3', ds, 'H', 1, '0', 1, 'clean', rule)
            v10 = cell(ix, 'p3', ds, 'H', 1, '0', 10, 'clean', rule)
            if not v1 or not v10:
                continue
            g, ci, _ = welch(v10, v1)
            xi = i + (j - 1.5) * 0.2
            ax.bar(xi, g, width=0.18, color=COL.get(rule, plt.cm.tab10(j / 3.0)))
            ax.plot([xi, xi], [ci[0], ci[1]], color='k', lw=0.8)
    ax.axhline(0, color='k', lw=0.7)
    ax.set_xticks(range(len(DATASETS)))
    ax.set_xticklabels(DATASETS)
    ax.set_ylabel('endpoint change, $k=10$ minus $k=1$')
    # rule legend by hue
    handles = [plt.Rectangle((0, 0), 1, 1, color=COL.get(r, plt.cm.tab10(j / 3.0)))
               for j, r in enumerate(RULES)]
    ax.legend(handles, [RULE_DISPLAY[r] for r in RULES], title='rule', fontsize=7, frameon=False,
              title_fontsize=7, ncol=4, loc='lower left')
    save(fig, 'fig_fusion_change')


# ---------------------------------------------------------------------------
def fig_mask_dose(ix, bl):
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    style = {'erode': ('o', '#2ca02c'), 'dilate': ('s', '#e377c2'),
             'jitter': ('^', '#ff7f0e'), 'dropout': ('x', '#7f7f7f')}
    rows = [r for r in ix_meta['scalar'] if r['phase'] == 'p2'
            and r['condition'] != 'clean']
    for r in rows:
        base = bl[r['dataset']].get(r['eval_k'])
        if not base or len(base) != len(r['per_seed']):
            continue
        surv = r.get('surviving_share')
        if surv is None:
            continue
        d = [a - b for a, b in zip(r['per_seed'], base)]
        m, ci, _ = paired_ci(d)
        mk, cc = style[r['kind']]
        ax.scatter(surv, m, marker=mk, s=22, color=cc,
                   label=r['kind'] if r['dataset'] == 'DeepCrack' and r['level'] == 'heavy' and r['eval_k'] == 5 else None)
        ax.plot([surv, surv], [ci[0], ci[1]], color=cc, lw=0.6, alpha=0.7)
    ax.axhline(0, color='k', lw=0.7)
    ax.axvline(1.0, color='0.6', lw=0.6, ls=':')
    ax.set_xlabel('surviving crack-pixel share of the support masks')
    ax.set_ylabel('$\\Delta$ IoU vs clean (paired)')
    ax.legend(fontsize=7, frameon=False, loc='lower right', title='corruption',
              title_fontsize=7)
    save(fig, 'fig_mask_dose')


# ---------------------------------------------------------------------------
def cell(ix, *key):
    return ix.get(tuple(key))


def index_cell(ix, phase, ds, arm, tshot, tseed, eval_k):
    return ix.get((phase, ds, arm, tshot, tseed, eval_k, 'clean', 'native'))


def find_seed_cell(ix, ds, tshot, tseed, eval_k):
    for phase in ('p0', 'p1'):
        c = ix.get((phase, ds, 'H', tshot, tseed, eval_k, 'clean', 'native'))
        if c is not None and len(c) == 5:
            return c
    return None


# P2 figure needs the full row dicts (with survival + condition), which the
# ix (means only) does not carry; stash them at import time.
ix_meta = {'scalar': None}


def main():
    rows = cells_scalar()
    ix_meta['scalar'] = rows
    ix = index_scalar(rows + cells_p3())
    bl = clean_baseline()
    fig_budget_changes(ix)
    fig_seed_variance(ix)
    fig_fusion_change(ix)
    fig_mask_dose(ix, bl)


if __name__ == '__main__':
    main()
