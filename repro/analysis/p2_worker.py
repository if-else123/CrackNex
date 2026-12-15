#!/usr/bin/env python
"""Run the P2 corruption hook around the unmodified test_ablation.py.

test_ablation.py is executed byte-for-byte (runpy, not a copy) so the eval
protocol cannot drift from P1. The only difference is that dataset.fewshot's
FewShot.__getitem__ is patched before the script runs.

env: P2_KIND, P2_LEVEL, P2_DATASET, P2_STATS (optional path for the survival
counter). All remaining argv are forwarded to test_ablation.py.
"""
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from p2_hook import install  # noqa: E402


def main():
    kind = os.environ['P2_KIND']
    level = os.environ['P2_LEVEL']
    dataset = os.environ['P2_DATASET']
    stats_path = os.environ.get('P2_STATS') or None

    install(kind, level, dataset, stats_path)
    print('[p2] hook installed: %s/%s on %s' % (kind, level, dataset))
    print('[p2] stats -> %s' % stats_path)

    target = os.path.join(ROOT, 'test_ablation.py')
    sys.argv = [target] + sys.argv[1:]
    runpy.run_path(target, run_name='__main__')


if __name__ == '__main__':
    main()
