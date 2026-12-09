#!/usr/bin/env python
"""Drive the P3 fusion-rule cells registered in p2_plan_addendum_h.json.

Each cell is one (dataset, shot, condition) pass of p3_fusion_eval.py, which
produces rules A/B/C/C2 from the same supports and the same queries. Cells
whose summary.json already exists are skipped, so the run is resumable.

Usage:
  python paper2/scripts/p3_eval3.py --dry
  python paper2/scripts/p3_eval3.py --only DeepCrack --limit 1   # smoke
  python paper2/scripts/p3_eval3.py                              # all cells
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
PLAN = os.path.join(ROOT, 'paper2', 'manifest', 'p2_plan_addendum_h.json')

CKPT = 'outdir/ablation_6k/{ds}/aspp_ssp/seed0/resnet50_1shot_aspp_ssp_final.pth'


def cell_of(c):
    return {'dataset': c['dataset'], 'shot': int(c['shot']),
            'condition': c['condition']}


def cell_dir(dataset, shot, condition, **kw):
    return os.path.join(ROOT, 'paper2', 'results', 'p3', dataset,
                        'k%d' % int(shot), condition)


def log_path(dataset, shot, condition, **kw):
    return os.path.join(ROOT, 'paper2', 'logs', 'p3',
                        '%s_k%d_%s.log' % (dataset, int(shot), condition))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plan', default=PLAN)
    ap.add_argument('--only', default=None, help='restrict to one dataset')
    ap.add_argument('--limit', type=int, default=0, help='run at most N cells')
    ap.add_argument('--timeout', type=int, default=3600)
    ap.add_argument('--dry', action='store_true')
    args = ap.parse_args()

    plan = json.load(open(args.plan))
    cells = [cell_of(c) for c in plan['cells']]
    if args.only:
        cells = [c for c in cells if c['dataset'] == args.only]
    if args.limit:
        cells = cells[:args.limit]

    todo = [c for c in cells if not os.path.exists(
        os.path.join(cell_dir(**c), 'summary.json'))]
    print('%d cells selected, %d to run' % (len(cells), len(todo)))
    if args.dry:
        for c in todo:
            print('  would run', c, '->', os.path.relpath(cell_dir(**c), ROOT))
        return

    t0 = time.time()
    done = 0
    for c in todo:
        out = cell_dir(**c)
        log = log_path(**c)
        os.makedirs(out, exist_ok=True)
        os.makedirs(os.path.dirname(log), exist_ok=True)
        cmd = [sys.executable, '-W', 'ignore',
               os.path.join(ROOT, 'paper2', 'scripts', 'p3_fusion_eval.py'),
               '--data-root', './Datasets_CrackNex/%s' % c['dataset'],
               '--dataset', c['dataset'],
               '--backbone', 'resnet50',
               '--shot', str(c['shot']),
               '--seed', '0',
               '--condition', c['condition'],
               '--path', CKPT.format(ds=c['dataset']),
               '--savepath', os.path.relpath(out, ROOT),
               '--eval-resize', '256',
               '--num-workers', '0']
        print('\n[cell] %s k=%d %s' % (c['dataset'], c['shot'], c['condition']))
        with open(log, 'w') as lf:
            lf.write(' '.join(cmd) + '\n')
            lf.flush()
            try:
                r = subprocess.run(cmd, cwd=ROOT, stdout=lf,
                                   stderr=subprocess.STDOUT, timeout=args.timeout)
                rc = r.returncode
            except subprocess.TimeoutExpired:
                rc = -9
        if rc != 0:
            print('[FAIL] rc=%d, see %s' % (rc, os.path.relpath(log, ROOT)))
            continue
        done += 1
        print('[ ok ] %d/%d done, %.1f min elapsed'
              % (done, len(todo), (time.time() - t0) / 60.0))

    print('\nfinished: %d cells, %.1f min' % (done, (time.time() - t0) / 60.0))


if __name__ == '__main__':
    main()
