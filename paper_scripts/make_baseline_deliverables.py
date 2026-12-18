#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build the baseline table + bar figure from on-disk run JSONs.

Reads (all written by the training/eval scripts, never hand-edited):
  results_baselines/<DS>/<model>/seed0/
      eval_5seed.json      group S (fully supervised)
      seed{0..4}.json      per-episode evaluation draws
      train_config.json    the protocol sidecar
  results_baselines/<DS>/oslsm_<head>/seed0/eval_oslsm.json   group F
  results_baselines/_floor_<DS>.json          trivial-predictor reference floor
  results_baselines/_pfenet_gate1.json        the Gate-1 memory probe (recorded,
                                              not part of any table)
  data/results/6k/<DS>/<variant>/seed0/summary.json   the "ours" rows

Writes, under this directory:
  tables/baseline_table.tex / .md
  figures/FigS2.eps / baseline_bars_6k.pdf / baseline_bars_6k.png

Rules (CLAUDE.md): numbers come ONLY from these JSONs. A missing run is rendered
as `—`, never filled in. Group S is deterministic, so it gets no +/- std and no
significance test; group F keeps the 5-seed pairing because its output depends
on support-set sampling.
"""
import glob
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams['font.family'] = 'sans-serif'
# Springer requires a sans-serif figure face; SimSun is a serif CJK face and led
# the previous list.
rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
rcParams['pdf.fonttype'] = 42
rcParams['ps.fonttype'] = 42
rcParams['axes.unicode_minus'] = False

HERE = os.path.dirname(os.path.abspath(__file__))
# In the author's working copy these two lines reached across the disk into the
# experiment repository (REPO = .../01-毕设原始材料/项目代码-CrackNex,
# BASE = REPO/outdir/baselines) because outdir/ is the directory the training
# scripts write to. In this published repository outdir/ is deliberately not
# committed (14.7 GB of weights), and the baseline evaluation JSONs it produced
# are committed at the top level as results_baselines/ instead. Same files,
# byte-for-byte, one directory up. Nothing else in this file is layout-aware.
REPO = os.path.dirname(HERE)
BASE = os.path.join(REPO, 'results_baselines')
TABLES = os.path.join(HERE, 'tables')
FIGURES = os.path.join(HERE, 'figures')
for d in (TABLES, FIGURES):
    os.makedirs(d, exist_ok=True)

DATASETS = ['DeepCrack', 'CrackForest']
OURS = ['ours_H', 'ours_D']
GROUP_S = ['unet', 'fcn_resnet50', 'deeplabv3_resnet50']
GROUP_F = ['oslsm_hash', 'oslsm_ridge']
LABEL = {
    'ours_H': 'H (lean variant)',
    'ours_D': 'D (full architecture)',
    'unet': 'U-Net',
    'fcn_resnet50': 'FCN-ResNet50',
    'deeplabv3_resnet50': 'DeepLabV3-ResNet50',
    'oslsm_hash': 'OSLSM (our PyTorch impl., hashing head)',
    'oslsm_ridge': 'OSLSM (our PyTorch impl., ridge head)',
    'floor': 'Trivial all-background predictor',
}
# One protocol string per row, printed in its own column: the whole point of the
# table is that these rows are NOT the same protocol as the 1-shot grid.
PROTOCOL = {
    'ours_H': '1-shot, ResNet-50, 6000 steps',
    'ours_D': '1-shot, ResNet-50, 6000 steps',
    'unet': 'fully supervised, from scratch, 6000 steps',
    'fcn_resnet50': 'fully supervised, ImageNet backbone, 6000 steps',
    'deeplabv3_resnet50': 'fully supervised, ImageNet backbone, 6000 steps',
    'oslsm_hash': '1-shot, frozen VGG16, no fine-tuning',
    'oslsm_ridge': '1-shot, frozen VGG16, no fine-tuning',
    'floor': 'no training (constant prediction)',
}
ROWS = OURS + GROUP_S + GROUP_F + ['floor']
BLOCKS = [('Ours, from the 1-shot grid (Table~\\ref{tab:ablation})', OURS),
          ('Fully supervised (deterministic: no $\\pm$, no paired test)', GROUP_S),
          ('Few-shot re-implementation', GROUP_F),
          ('Reference floor', ['floor'])]
# The OSLSM rows stay out of the LaTeX table and the figure. Diagnostics added
# 2026-10-12 show its generated head predicts crack on 40-59% of pixels against
# a 3-5% prior, and its crack IoU is 0.74-1.03x what an uncorrelated random
# labeller at the same positive rate achieves -- i.e. the re-implementation
# carries no crack signal, so tabulating its mIoU would present a broken
# instrument as a comparison. It stays in this .md audit and in the JSONs.
TEX_BLOCKS = [BLOCKS[0], BLOCKS[1], BLOCKS[3]]


def load(ds, name):
    """Return dict(mean, std, scores, protocol, status) for one baseline slot."""
    if name.startswith('oslsm_'):
        path = os.path.join(BASE, ds, name, 'seed0', 'eval_oslsm.json')
    else:
        path = os.path.join(BASE, ds, name, 'seed0', 'eval_5seed.json')
    if not os.path.exists(path):
        return {'status': 'pending', 'mean': None, 'std': None, 'scores': [], 'src': path}
    with open(path, encoding='utf-8') as f:
        j = json.load(f)
    if name.startswith('oslsm_'):
        return {'status': 'ok', 'mean': j['mean'], 'std': j['std'],
                'scores': j['scores'], 'src': path, 'raw': j}
    std = (sum((s - j['mean']) ** 2 for s in j['scores']) / len(j['scores'])) ** 0.5
    # deterministic model: the 5 seeds are the same number, so +/- 0.00 would be a
    # measurement of nothing. Report a plain point estimate instead.
    if len(set(j['scores'])) == 1:
        std = None
    return {'status': 'ok', 'mean': j['mean'], 'std': std,
            'scores': j['scores'], 'src': path, 'raw': j}


def load_floor(ds):
    path = os.path.join(BASE, '_floor_%s.json' % ds)
    if not os.path.exists(path):
        return {'status': 'pending', 'mean': None, 'std': None, 'scores': [], 'src': path}
    with open(path, encoding='utf-8') as f:
        j = json.load(f)
    return {'status': 'ok', 'mean': j['all_background_miou_pooled'], 'std': None,
            'scores': [], 'src': path, 'raw': j}


def load_ours(ds, variant):
    """Our own 6k grid numbers, read from the archived summary JSON.

    Repeated in the reference table so the comparison is readable without
    cross-referencing Table~\\ref{tab:ablation}; the two must agree, so this
    reads the same per-run summaries the ablation table pools over, not a
    seed-0 copy. A variant with several training seeds (DeepCrack A, A', D, H)
    pools all their evaluation draws, exactly as Table~\\ref{tab:ablation} does.
    """
    base = os.path.join(HERE, 'data', 'results', '6k', ds, variant)
    seed_dirs = sorted(glob.glob(os.path.join(base, 'seed*')))
    all_scores = []
    raw = None
    for sd in seed_dirs:
        path = os.path.join(sd, 'summary.json')
        if not os.path.exists(path):
            continue
        with open(path, encoding='utf-8') as f:
            j = json.load(f)
        if raw is None:
            raw = j
        all_scores.extend(j.get('per_seed_miou') or [])
    if not all_scores:
        return {'status': 'pending', 'mean': None, 'std': None, 'scores': [],
                'src': base}
    # Recompute the std from the pooled per-seed scores instead of reading
    # `std_miou`: that field is stored rounded to 3 decimals, which would make
    # this table disagree with Table~\ref{tab:ablation} about our own row.
    mean = sum(all_scores) / len(all_scores)
    std = (sum((x - mean) ** 2 for x in all_scores) / len(all_scores)) ** 0.5
    return {'status': 'ok', 'mean': mean, 'std': std,
            'scores': all_scores, 'src': base, 'raw': raw}


def null_crack_iou(diag):
    """Crack IoU expected from a labeller that is *uncorrelated* with the truth
    but predicts the positive class at the same rate the model actually used.

    TP = p*g, IoU = TP / (p + g - TP). Anything at or below this value means the
    head carries no information about crack location, which is a different and
    much more damaging finding than 'the baseline is weak'.
    """
    p = diag['pred_crack_ratio'] / 100.0
    g = diag['gt_crack_ratio'] / 100.0
    tp = p * g
    return tp / (p + g - tp) * 100.0


def fmt(cell, digits=2):
    if cell['status'] != 'ok':
        return '—'
    if cell['std'] is None:
        return '%.*f' % (digits, cell['mean'])
    return '%.*f ± %.2f' % (digits, cell['mean'], cell['std'])


def protocol_note():
    lines = []
    for ds in DATASETS:
        for name in GROUP_S:
            cfg = os.path.join(BASE, ds, name, 'seed0', 'train_config.json')
            if os.path.exists(cfg):
                with open(cfg, encoding='utf-8') as f:
                    c = json.load(f)
                lines.append('%s/%s: crop %s, %s updates, batch %s, lr %s, git %s'
                             % (ds, name, c['crop'], c['episode'], c['batch_size'],
                                c['lr'], c['git']))
    return lines


def main():
    table = {ds: {name: load(ds, name) for name in GROUP_S + GROUP_F} for ds in DATASETS}
    for ds in DATASETS:
        table[ds]['floor'] = load_floor(ds)
        for v in ('H', 'D'):
            table[ds]['ours_' + v] = load_ours(ds, v)

    # ---------- markdown ----------
    md = ['# Baseline reference table (separate from the 1-shot ablation grid)', '',
          'Fully-supervised models are deterministic: the 5 eval seeds give identical',
          'scores, so no +/- std and no paired significance test is reported for them.',
          '', '| Method | Protocol | ' + ' | '.join(DATASETS) + ' |',
          '|---|---|' + '---|' * len(DATASETS)]
    for title, members in BLOCKS:
        md.append('| *%s* | | | |' % title)
        for name in members:
            md.append('| %s | %s | %s |' % (LABEL[name], PROTOCOL[name],
                                            ' | '.join(fmt(table[ds][name])
                                                       for ds in DATASETS)))
    md += ['', '## Protocol notes', '']
    md += ['- Baselines train on the FULL training split; the few-shot grid applies '
           'the PFENet small-object filter (`FewShot._filter_ids`), which removes '
           'DeepCrack 429->368 and CrackForest 94->46 training images. The reference '
           'models therefore see more labelled images than the 1-shot model does.']
    md += ['- Evaluation sets are identical by construction (verified: DeepCrack 97/97, '
           'CrackForest 11/11, same ids as `FewShot(mode="val")` after filtering).']
    md += ['- Group S is deterministic: 5 eval seeds give the same score, so std is 0 '
           'and no paired significance test is defined for these rows.']
    md += ['- The update budget (6000) is matched to our own grid, not to the original '
           'papers, which train far longer (OSLSM: 60k iterations at lr 1e-10; PFENet: '
           '200 epochs at 473px). These rows are therefore same-budget references, not '
           'upper bounds on what full supervision can reach.']
    floors = {ds: table[ds]['floor'] for ds in DATASETS}
    if all(f['status'] == 'ok' for f in floors.values()):
        md += ['- Chance floor (predict "no crack" everywhere), measured on the same '
               'val ids with the same pooled mIOU(3) path: %s. Source: '
               '`trivial_predictor_floor.py`.'
               % ', '.join('%s %.2f' % (ds, floors[ds]['mean']) for ds in DATASETS)]
        below = all(table[ds][n]['status'] == 'ok' and table[ds][n]['mean'] < floors[ds]['mean']
                    for ds in DATASETS for n in GROUP_F)
        if below:
            md += ['- **Both OSLSM heads fall below the chance floor on both datasets.** '
                   'They are therefore excluded from the LaTeX table and the figure and '
                   'kept only here: a row that a reader would compare against is not '
                   'what this is.']
        # the mechanism: is it a weak baseline, or an instrument that carries no signal?
        diag_rows = []
        for ds in DATASETS:
            for n in GROUP_F:
                d = table[ds][n].get('raw', {}).get('diagnostics', {}) \
                    .get('pooled_over_5_seeds')
                if not d:
                    continue
                null = null_crack_iou(d)
                diag_rows.append((ds, n, d, null))
        if diag_rows:
            md += ['', '### Why the OSLSM numbers cannot be read as a baseline', '',
                   'Pooled over the five evaluation seeds, from the `diagnostics` block '
                   'each `eval_oslsm.json`:', '',
                   '| dataset | head | crack IoU | predicted-crack share | true crack '
                   'share | IoU of an uncorrelated labeller at that share | ratio |',
                   '|---|---|---|---|---|---|---|']
            for ds, n, d, null in diag_rows:
                md.append('| %s | %s | %.2f | %.2f%% | %.2f%% | %.2f | %.2f |'
                          % (ds, n.replace('oslsm_', ''), d['crack_iou'],
                             d['pred_crack_ratio'], d['gt_crack_ratio'], null,
                             d['crack_iou'] / null))
            md += ['', 'The head marks 40--59% of pixels as crack against a 3--5% prior, '
                   'and its crack IoU sits at 0.74--1.03x what a labeller *uncorrelated '
                   'with the ground truth* would get at the same positive rate. So the '
                   're-implementation carries no information about crack location at '
                   'all; its mIoU is a class-prior artefact, not a measurement of '
                   'OSLSM. That is why it is documented rather than tabulated.']
    md += ['', '## Provenance', '']
    md += ['- `%s`' % l for l in protocol_note()] or ['- no train_config.json found yet']
    for ds in DATASETS:
        for name in ROWS:
            c = table[ds][name]
            if c['status'] == 'ok':
                # Archive-root-relative, so the footer of a shipped copy does
                # not carry whoever's checkout the table was built in.
                md.append('- %s/%s source: `%s`'
                          % (ds, name, os.path.relpath(c['src'], REPO)
                             .replace(os.sep, '/')))
    with open(os.path.join(TABLES, 'baseline_table.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(md) + '\n')

    # ---------- latex ----------
    tex = [r'\begin{table}[!ht]', r'\centering', r'\footnotesize',
           r'\caption{External reference models, scored on the same validation sets',
           r'and by the same pooled mIoU as the 1-shot grid',
           r'(Table~\ref{tab:ablation}); the first block repeats our two headline',
           r'variants so the comparison reads in one place. These are reference',
           r'points, not competitors: supervised rows with complete masks and a',
           r'larger training pool, at an update budget matched to ours. The one',
           r'few-shot method we re-implemented is deliberately',
           r'not tabulated; the text reports why.',
           r'}',
           r'\label{tab:baselines}',
           r'\begin{tabular}{ll' + 'c' * len(DATASETS) + r'}',
           r'\toprule',
           'Method & Protocol & ' + ' & '.join(DATASETS) + r' \\', r'\midrule']
    for i, (title, members) in enumerate(TEX_BLOCKS):
        if i:
            tex.append(r'\addlinespace')
        tex.append(r'\multicolumn{%d}{l}{\emph{%s}} \\' % (2 + len(DATASETS), title))
        for name in members:
            cells = []
            for ds in DATASETS:
                c = table[ds][name]
                cells.append('---' if c['status'] != 'ok'
                             else ('%.2f' % c['mean'] if c['std'] is None
                                   else '%.2f $\\pm$ %.2f' % (c['mean'], c['std'])))
            tex.append('%s & %s & %s \\\\' % (LABEL[name], PROTOCOL[name],
                                              ' & '.join(cells)))
    tex += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    with open(os.path.join(TABLES, 'baseline_table.tex'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(tex) + '\n')

    # ---------- figure ----------
    # One panel per dataset: the previous single-axis layout put six methods x two
    # datasets on one x-axis, which made the labels collide and hid the only
    # comparison that matters (our 1-shot rows against the supervised block).
    SHORT = {'ours_H': 'H (ours)', 'ours_D': 'D (ours)', 'unet': 'U-Net',
             'fcn_resnet50': 'FCN-R50', 'deeplabv3_resnet50': 'DLV3-R50'}
    COLOR = {'ours': '#4C72B0', 'sup': '#55A868'}
    GROUP_OF = {'ours_H': 'ours', 'ours_D': 'ours',
                'unet': 'sup', 'fcn_resnet50': 'sup', 'deeplabv3_resnet50': 'sup'}
    # Same exclusion as the LaTeX table: the OSLSM re-implementation is not a
    # comparison, so it gets no bar next to models that are.
    bar_rows = OURS + GROUP_S

    # 6.7in wide: the two-column text block is 174mm, so the canvas is included
    # at essentially 1:1 and the 7.5pt labels below are 7.5pt on the page. The
    # 2.7in height is the page-cost lever -- every mm here costs two columns.
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(6.7, 2.7),
                             sharey=True)
    axes = list(axes) if len(DATASETS) > 1 else [axes]
    for ax, ds in zip(axes, DATASETS):
        xs = range(len(bar_rows))
        ax.bar(list(xs), [table[ds][r]['mean'] if table[ds][r]['status'] == 'ok' else 0
                          for r in bar_rows],
               color=[COLOR[GROUP_OF[r]] for r in bar_rows],
               yerr=[table[ds][r]['std'] if (table[ds][r]['status'] == 'ok'
                                             and table[ds][r]['std'] is not None) else 0
                     for r in bar_rows],
               capsize=3)
        if table[ds]['floor']['status'] == 'ok':
            # No in-axes label: at x near the left edge it lands on top of the
            # first bar. The dashed line carries its own legend entry instead.
            ax.axhline(table[ds]['floor']['mean'], ls='--', lw=1.2, color='#404040')
        ax.set_xticks(list(xs))
        ax.set_xticklabels([SHORT[r] for r in bar_rows], rotation=30, ha='right',
                           fontsize=7.5)
        ax.set_title('(%s)' % 'ab'[DATASETS.index(ds)], fontsize=10, loc='left')
        ax.set_ylim(0, 95)
        ax.grid(axis='y', lw=0.4, alpha=0.4)
    axes[0].set_ylabel('mIoU (%)', fontsize=9)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLOR[k]) for k in ('ours', 'sup')]
    handles.append(plt.Line2D([0], [0], ls='--', lw=1.2, color='#404040'))
    # The floor values stay out of the legend: the longest label runs past the
    # figure edge. They are in the table and the caption.
    fig.legend(handles, ['ours (1-shot grid)', 'fully supervised',
                         'constant-background floor'],
               fontsize=7.5, loc='lower center', ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 0.005))
    # No figure title: the shared 6000-step budget is a caption statement.
    fig.tight_layout(rect=(0, 0.16, 1, 1))
    fig.savefig(os.path.join(FIGURES, 'FigS2.eps'))
    fig.savefig(os.path.join(FIGURES, 'baseline_bars_6k.pdf'))
    fig.savefig(os.path.join(FIGURES, 'baseline_bars_6k.png'), dpi=200)

    print('wrote baseline_table.{md,tex} and baseline_bars_6k.{pdf,png} + FigS2.eps '
          '(supplement Figure S2; the body keeps only Fig1, the ablation bars)')
    tabulated = {n for _, members in TEX_BLOCKS for n in members}
    for ds in DATASETS:
        for name in ROWS:
            print('%-12s %-22s %-16s %s' % (ds, name, fmt(table[ds][name]),
                                            '' if name in tabulated else '(audit only)'))


if __name__ == '__main__':
    main()
