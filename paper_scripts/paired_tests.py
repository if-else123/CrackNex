#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Paired evaluation-seed tests for the paper's in-domain and LCSD blocks.

Every t-value written into the paper comes out of this file. Reads

    data/results/6k/<DS>/<tag>/seed0/summary.json          (1-shot, n=5)
    data/results/6k/<DS>/<tag>/seed1/summary.json          (A / A' DeepCrack: 2nd training seed, n=5)
    data/results/official/LCSD/<tag>/seed0/summary.json    (LCSD_resnet50_*_63.85 / _65.17: n=5)

For each pair, computes
    d_i = mIoU(X, eval seed i) - mIoU(Y, eval seed i)
    mean, std (ddof=1), t = mean / (std / sqrt(n))

The five eval seeds are aligned across variants: same test images, same
support-set draw schedule, only the model differs. That is the tightest
read available and it is what the paper reports as the primary evidence.

DeepCrack A and A' were each trained with two seeds (seed0, seed1);
Table 1 pools all ten eval draws. This script reports seed0-only
comparisons for pairing clarity. The annotation block below the DeepCrack
header lists which variants have a seed1 file so a reviewer can see which
Table 1 means are pooled and which are single-seed.

Usage:
    python paired_tests.py             # all pairs, all datasets
    python paired_tests.py LCSD        # LCSD 6k only
    python paired_tests.py --check     # anti-regression: paper t-values must be a subset of computed
"""
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_6K = os.path.join(ROOT, 'data', 'results', '6k')
DATA_OFFICIAL = os.path.join(ROOT, 'data', 'results', 'official', 'LCSD')
# The LaTeX cross-check below greps the manuscript sources for the t-values this
# script prints, so a mismatch between paper and arithmetic is caught. The
# manuscript is not part of this repository, so that directory only exists where
# the author works; set PAPER_LATEX to its location to enable the check, and
# leave it unset to run the statistics alone (grep_paper_t() then finds no .tex
# file and the coverage check is skipped rather than failed).
LATEX = os.environ.get('PAPER_LATEX') or os.path.join(ROOT, 'latex')

# 6k tag -> variant letter. Handles both the old "decomp_ssp" style and the
# letter tags that make_deliverables now writes.
TAG_TO_LETTER = {
    'ssp': 'A', 'decomp_ssp': 'B', 'decomp_pfm_ssp': 'C',
    'decomp_aspp_pfm_ssp': 'D', 'decomp_aspp_pfm': 'E',
    'decomp_aspp_pfm_ssp_ia': 'G', 'aspp_ssp': 'H',
    'A_prime': "A'", 'baseline': "A'",
    'A': 'A', 'B': 'B', 'C': 'C', 'D': 'D', 'E': 'E', 'G': 'G', 'H': 'H',
}

# Official LCSD checkpoint tag -> display letter.
OFFICIAL_LETTERS = {
    'LCSD_resnet50_1shot_63.85': 'off1',
    'LCSD_resnet50_5shot_65.17': 'off5',
}

# Pairs reported in the paper, in the order the paper uses them.
PAIRS = [
    ('A', "A'",   "A - A'"),     # isolated SSP
    ('D', 'E',    'D - E'),      # SSP in the full architecture
    ('H', 'A',    'H - A'),      # ASPP with Decomp off (the clean cut)
    ('H', 'D',    'H - D'),      # lean vs full
    ('A', 'D',    'A - D'),      # leanest-SSP vs full
    ('D', 'G',    'D - G'),      # IA-PFM vs full (negative result)
]

# Official-checkpoint pairs. Pairs are cross-loaded between 6k LCSD and
# the official LCSD checkpoint directory.
OFFICIAL_PAIRS = [
    ('D', 'off1', 'D - off1'),
    ('A', 'off1', 'A - off1'),
    ('A', 'off5', 'A - off5'),
]

CRIT = 2.776  # two-sided alpha=0.05, df = 5 - 1 = 4

# t-values this script produces that the paper prose does not cite. These
# are legitimate comparisons (extra seed0 pairings) that just were not
# written into the paper. Kept here so --check stays quiet on a clean
# tree; a genuinely new extra value will still surface as a WARN.
KNOWN_EXTRA = {'+16.82', '+25.79', '+40.83', '-12.90', '-17.75', '-28.95'}


def load_tag(d, tag):
    p = os.path.join(d, tag, 'seed0', 'summary.json')
    if not os.path.isfile(p):
        return None
    with open(p, encoding='utf-8') as f:
        return json.load(f)['per_seed_miou']


def load_6k(ds):
    out = {}
    d = os.path.join(DATA_6K, ds)
    if not os.path.isdir(d):
        return out
    for tag in sorted(os.listdir(d)):
        letter = TAG_TO_LETTER.get(tag)
        if letter is None:
            continue
        v = load_tag(d, tag)
        if v is not None:
            out[letter] = v
    return out


def load_official():
    out = {}
    for tag, letter in OFFICIAL_LETTERS.items():
        v = load_tag(DATA_OFFICIAL, tag)
        if v is not None:
            out[letter] = v
    return out


def pooled_seeds_present(ds):
    """Return {letter: True} for 6k variants that have a seed1 file."""
    d = os.path.join(DATA_6K, ds)
    if not os.path.isdir(d):
        return {}
    out = {}
    for tag in sorted(os.listdir(d)):
        letter = TAG_TO_LETTER.get(tag)
        if letter is None:
            continue
        if os.path.isfile(os.path.join(d, tag, 'seed1', 'summary.json')):
            out[letter] = True
    return out


def paired(xs, ys):
    if len(xs) != len(ys):
        raise ValueError('seed counts differ: %d vs %d' % (len(xs), len(ys)))
    d = [a - b for a, b in zip(xs, ys)]
    n = len(d)
    mean = sum(d) / n
    if n < 2:
        return mean, 0.0, 0.0, d
    var = sum((v - mean) ** 2 for v in d) / (n - 1)
    std = var ** 0.5
    t = mean / (std / (n ** 0.5)) if std > 0 else float('inf')
    return mean, std, t, d


def grep_paper_t():
    """Grep paper sources for `t = <num>` or `t=<num>` references."""
    refs = set()
    pattern = re.compile(r't\s*=\s*([+\-]\d+\.\d+)')
    sections = os.path.join(LATEX, 'sections')
    tables = os.path.join(LATEX, 'tables', 'latex')
    for base in (sections, tables):
        if not os.path.isdir(base):
            continue
        for name in sorted(os.listdir(base)):
            if not name.endswith('.tex'):
                continue
            with open(os.path.join(base, name), encoding='utf-8') as f:
                for m in pattern.finditer(f.read()):
                    refs.add(m.group(1))
    return refs


def check_paper_coverage(computed):
    """Paper refs must all be reproduced by this script, else fail."""
    refs = grep_paper_t()
    missing = refs - computed
    if missing:
        print('  CHECK FAIL: paper t-refs not reproduced: %s'
              % ', '.join(sorted(missing)))
        return False
    extra = computed - refs - KNOWN_EXTRA
    if extra:
        print('  CHECK WARN: new computed t-values not in paper and '
              'not in KNOWN_EXTRA: %s'
              % ', '.join(sorted(extra)))
    return True


def run_pair(label, x, y, data, results, counter):
    if x not in data or y not in data:
        print('  %-9s MISSING (%s or %s)' % (label, x, y))
        return None
    mean, std, t, diffs = paired(data[x], data[y])
    verdict = 'sig' if abs(t) > CRIT else 'n.s.'
    print('  %-9s %+7.3f  std=%5.3f  t=%+8.2f  %-4s  %s'
          % (label, mean, std, t, verdict,
             ','.join('%.3f' % v for v in diffs)))
    results.add('%+.2f' % t)
    counter['n'] += 1
    return t


def main():
    check_mode = '--check' in sys.argv
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    only = args[0] if args else None
    datasets = [only] if only else ['DeepCrack', 'CrackForest', 'LCSD']

    print('paired evaluation-seed test, n=5, df=4, two-sided critical |t| = %.3f'
          % CRIT)
    print()
    results = set()
    counter = {'n': 0}
    for ds in datasets:
        data = load_6k(ds)
        print('=== %s 6k ===' % ds)
        if not data:
            print('  (no data)')
            print()
            continue
        print('  means: ' + '  '.join('%s=%.2f' % (k, sum(v) / len(v))
                                      for k, v in sorted(data.items())))
        pool = pooled_seeds_present(ds)
        if pool:
            keys = ', '.join(sorted(pool))
            print('  note: variants with a second training seed in this dataset: '
                  '%s' % keys)
            print('        Table 1 shows pooled 10-draw means for those; '
                  'the t-values above use seed0 only for pairing clarity.')
        for x, y, label in PAIRS:
            run_pair(label, x, y, data, results, counter)
        print()

    print('=== LCSD official-checkpoint comparisons ===')
    data = dict(load_6k('LCSD'))
    data.update(load_official())
    if 'off1' not in data and 'off5' not in data:
        print('  (no official data)')
        print()
    else:
        print('  means: ' + '  '.join('%s=%.2f' % (k, sum(v) / len(v))
                                      for k, v in sorted(data.items())))
        for x, y, label in OFFICIAL_PAIRS:
            run_pair(label, x, y, data, results, counter)
        print()

    if check_mode:
        refs = grep_paper_t()
        ok = check_paper_coverage(results)
        print()
        print('paper t-ref coverage: %s (%d pair-comparisons cover all '
              '%d unique paper t-values)'
              % ('OK' if ok else 'FAIL', counter['n'], len(refs)))
        if not ok:
            sys.exit(1)


if __name__ == '__main__':
    main()
