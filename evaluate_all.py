#!/usr/bin/env python
"""Batch-evaluate all ablation weights with 5-seed mIoU, write JSON + table.

Usage:
    python evaluate_all.py                                # glob both layouts
    python evaluate_all.py --glob outdir/ablation/DeepCrack/**/*.pth
    python evaluate_all.py --tag C                        # only variant C

Layout (path is the auto-name — no extra naming rule needed):
    results/
      <dataset>/<tag>/
        seed{0..4}.json        # per-seed mIoU + weight path
        summary.json           # mean/std + git hash + command
        predictions/*.png      # sample predictions (seed0 only, from test.py)
      ablation_table.md        # aggregated markdown table

Variant → flag mapping (A=ssp, B=decomp_ssp, C=decomp_pfm_ssp, D=full, E=decomp_aspp_pfm).
Wilcoxon signed-rank needs paired per-seed data, so each seed is stored separately.
"""
import argparse
import glob
import json
import os
import subprocess
import sys
from collections import defaultdict

import numpy as np

DEFAULT_DATA_ROOTS = {
    'DeepCrack': './Datasets_CrackNex/DeepCrack',
    'CrackForest': './Datasets_CrackNex/CrackForest',
    'LCSD': './Datasets_CrackNex/LCSD',
}

# Tag → (which modules are ON). Maps to train_ablation flags.
TAG_TO_MODULES = {
    'A': {'decomp': False, 'aspp': False, 'pfm': False, 'ssp': True},
    'B': {'decomp': True,  'aspp': False, 'pfm': False, 'ssp': True},
    'C': {'decomp': True,  'aspp': False, 'pfm': True,  'ssp': True},
    'D': {'decomp': True,  'aspp': True,  'pfm': True,  'ssp': True},
    'E': {'decomp': True,  'aspp': True,  'pfm': True,  'ssp': False},
    # Old-layout canonical tags (outdir/ablation/<DS>/<tag>/...)
    'ssp':               {'decomp': False, 'aspp': False, 'pfm': False, 'ssp': True},
    'decomp_ssp':        {'decomp': True,  'aspp': False, 'pfm': False, 'ssp': True},
    'decomp_pfm_ssp':    {'decomp': True,  'aspp': False, 'pfm': True,  'ssp': True},
    'decomp_aspp_pfm_ssp': {'decomp': True, 'aspp': True,  'pfm': True,  'ssp': True},
    'decomp_aspp_pfm':   {'decomp': True,  'aspp': True,  'pfm': True,  'ssp': False},
    # 6k-only variants. As these are missing, parse_weight_path silently
    # returns None and the weight is skipped without error — this is why
    # H was hand-evaluated via test_ablation.py on Day 5.
    'aspp_ssp':                {'decomp': False, 'aspp': True,  'pfm': False, 'ssp': True},
    'decomp_aspp_pfm_ssp_ia':  {'decomp': True,  'aspp': True,  'pfm': True,  'ssp': True},
    'baseline':                {'decomp': False, 'aspp': False, 'pfm': False, 'ssp': False},
    # A' uses dir name 'A_prime' (see run_a_prime_6k.sh). Same module set
    # as 'baseline' — the two names refer to the same architecture, just
    # two conventions: 'baseline' is what train_ablation.py:145 auto-
    # generates when all four --no-* flags are set, 'A_prime' is the
    # paper's spelling and is what --out-dir overrides the auto name to.
    'A_prime':                 {'decomp': False, 'aspp': False, 'pfm': False, 'ssp': False},
}


def git_hash():
    try:
        return subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return 'unknown'


def parse_weight_path(p):
    """Return (dataset, tag, seed_dir_or_None, layout) or Nones."""
    parts = p.replace('\\', '/').split('/')
    if 'outdir' not in parts:
        return None, None, None, None
    i = parts.index('outdir')
    if len(parts) < 5 or parts[i + 1] not in ('ablation_repro', 'ablation', 'ablation_6k'):
        return None, None, None, None
    layout = parts[i + 1]
    dataset = parts[i + 2]
    # ablation_repro and ablation_6k share the same seed-layout: <tag>/seed<N>/
    if layout in ('ablation_repro', 'ablation_6k') and parts[i + 3] in TAG_TO_MODULES:
        tag = parts[i + 3]
        seed_dir = parts[i + 4]
    elif layout == 'ablation' and parts[i + 3] in TAG_TO_MODULES:
        tag = parts[i + 3]
        seed_dir = None
    else:
        return None, None, None, None
    return dataset, tag, seed_dir, layout


def flag_args_for_tag(tag):
    mods = TAG_TO_MODULES.get(tag)
    if mods is None:
        return None
    out = []
    for k, on in mods.items():
        if not on:
            out.append('--no-%s' % k)
    return out


def eval_one(weight_path, args):
    dataset, tag, seed_dir, layout = parse_weight_path(weight_path)
    if dataset is None:
        print('SKIP (unrecognized path): %s' % weight_path)
        return None
    root = DEFAULT_DATA_ROOTS.get(dataset)
    if root is None or not os.path.isdir(root):
        print('SKIP (no data root for %s): %s' % (dataset, weight_path))
        return None
    flags = flag_args_for_tag(tag)
    if flags is None:
        print('SKIP (unknown tag %r): %s' % (tag, weight_path))
        return None

    out_root = os.path.join('results', dataset, tag)
    if layout == 'ablation_6k':
        # B-run 6000ep crop 256 lands in results_b6k/ to avoid overwriting
        # results/DeepCrack/{A..E}/seed0/ which holds the 600ep repro numbers.
        # Do NOT use out_root.replace('results/', 'results_b6k/') — os.path.join
        # on Windows yields 'results\\<DS>\\<tag>', which has no forward slash
        # for .replace to match, so it silently fails. Verified 2026-09-30:
        # LCSD 6k eval landed in results/LCSD/ instead of results_b6k/LCSD/.
        out_root = os.path.join('results_b6k', dataset, tag)
    seed_name = seed_dir if seed_dir else 'seed%s' % args.base_seed
    out_dir = os.path.join(out_root, seed_name)
    os.makedirs(out_dir, exist_ok=True)

    cmd = [
        sys.executable, '-W', 'ignore', 'test_ablation.py',
        '--data-root', root,
        '--dataset', dataset,
        '--backbone', args.backbone,
        '--shot', str(args.shot),
        '--path', weight_path,
        '--savepath', out_dir,
        '--seed', str(args.base_seed),
        # num_workers=0 is REQUIRED for reproducibility: with workers > 0,
        # the val branch of fewshot.py calls random.choice in worker
        # processes, and set_seed() in the main process cannot seed them.
        # The "5 seeds" in test_ablation.py would then be RNG noise, not
        # 5 controlled support-set configurations. Trade-off: ~2-3x slower
        # but numbers are stable across pipeline reruns.
        '--num-workers', '0',
    ] + flags
    print('\n=== %s ===' % weight_path)
    print(' '.join(cmd))
    try:
        r = subprocess.run(cmd, check=False, capture_output=True, text=True,
                           timeout=args.timeout)
    except subprocess.TimeoutExpired:
        print('TIMEOUT after %ds' % args.timeout)
        return None
    if r.returncode != 0:
        print('FAIL rc=%d\n%s' % (r.returncode, (r.stderr or r.stdout)[-2000:]))
        return None
    return out_dir


def build_table(summary_dirs):
    rows = defaultdict(dict)
    for d in summary_dirs:
        sp = os.path.join(d, 'summary.json')
        if not os.path.exists(sp):
            continue
        with open(sp) as f:
            s = json.load(f)
        # results/<DS>/<TAG>/<seed_name>/summary.json → key (DS, TAG)
        parts = d.replace('\\', '/').split('/')
        ds = parts[parts.index('results') + 1]
        tag = parts[parts.index('results') + 2]
        wname = os.path.basename(s.get('weight', '?'))
        mean = s.get('mean_miou', 0.0)
        std = s.get('std_miou', 0.0)
        rows[(ds, tag)][wname] = (mean, std)

    lines = ['# CrackNex ablation results', '',
             '- git: %s' % git_hash(),
             '- %d weights evaluated' % len(summary_dirs), '',
             '| Dataset | Tag | Weight | mIoU (mean ± std) |',
             '|---|---|---|---|']
    for (ds, tag), weights in sorted(rows.items()):
        for wname, (mean, std) in sorted(weights.items()):
            lines.append('| %s | %s | %s | %.2f ± %.2f |' % (ds, tag, wname, mean, std))
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--glob', nargs='+',
                    default=['outdir/ablation_repro/**/*.pth',
                             'outdir/ablation/**/*.pth'])
    ap.add_argument('--tag', default=None,
                    help='only evaluate this tag (A/B/C/D/E or canonical name)')
    ap.add_argument('--backbone', default='resnet50')
    ap.add_argument('--shot', type=int, default=1)
    ap.add_argument('--n-class', type=int, default=None)
    ap.add_argument('--base-seed', type=int, default=0)
    ap.add_argument('--timeout', type=int, default=600)
    ap.add_argument('--table-out', default='results/ablation_table.md')
    args = ap.parse_args()

    weights = sorted(set(sum((glob.glob(p, recursive=True) for p in args.glob), [])))
    weights = [w.replace('\\', '/') for w in weights]
    if args.tag:
        weights = [w for w in weights
                   if parse_weight_path(w)[1] == args.tag]
    print('Found %d weight files' % len(weights))

    summary_dirs = []
    for w in weights:
        out = eval_one(w, args)
        if out:
            summary_dirs.append(out)

    os.makedirs(os.path.dirname(args.table_out) or '.', exist_ok=True)
    with open(args.table_out, 'w') as f:
        f.write(build_table(summary_dirs) + '\n')
    print('\nWrote %s' % args.table_out)


if __name__ == '__main__':
    main()
