#!/usr/bin/env python
"""Drive the P2 mask-quality cells registered in p2_plan_addendum_g.json.

Each cell is one (dataset, kind, level, k) run of test_ablation.py through
p2_worker.py: 5 eval seeds, eval-resize 256, our H 1-shot seed0 6k weight.
Cells whose summary.json already exists are skipped, so the run is resumable.

Usage:
  python paper2/scripts/p2_eval.py --dry
  python paper2/scripts/p2_eval.py --only DeepCrack --limit 1     # smoke
  python paper2/scripts/p2_eval.py                                # all cells
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
PLAN = os.path.join(ROOT, 'paper2', 'manifest', 'p2_plan_addendum_g.json')

CKPT = 'outdir/ablation_6k/{ds}/aspp_ssp/seed0/resnet50_1shot_aspp_ssp_final.pth'
N_CLASS = {'LCSD': 2, 'DeepCrack': 1, 'CrackForest': 1}


def cell_dir(dataset=None, kind=None, level=None, k=None, ds=None, **kw):
    ds = dataset or ds
    return os.path.join(ROOT, 'paper2', 'results', 'p2', ds, '%s_%s' % (kind, level), 'k%d' % k)


def log_path(dataset=None, kind=None, level=None, k=None, ds=None, **kw):
    ds = dataset or ds
    return os.path.join(ROOT, 'paper2', 'logs', 'p2', '%s_%s_%s_k%d.log' % (ds, kind, level, k))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plan', default=PLAN)
    ap.add_argument('--only', default=None, help='restrict to one dataset')
    ap.add_argument('--limit', type=int, default=0, help='run at most N cells')
    ap.add_argument('--timeout', type=int, default=3600)
    ap.add_argument('--dry', action='store_true')
    args = ap.parse_args()

    plan = json.load(open(args.plan))
    cells = plan['cells']
    if args.only:
        cells = [c for c in cells if c['dataset'] == args.only]
    if args.limit:
        cells = cells[:args.limit]

    todo = [c for c in cells if not os.path.exists(os.path.join(cell_dir(**c), 'summary.json'))]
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
        stats = os.path.join(out, 'survival.json')
        env = dict(os.environ,
                   P2_KIND=c['kind'], P2_LEVEL=c['level'],
                   P2_DATASET=c['dataset'], P2_STATS=stats)
        cmd = [sys.executable, '-W', 'ignore',
               os.path.join(ROOT, 'paper2', 'scripts', 'p2_worker.py'),
               '--data-root', './Datasets_CrackNex/%s' % c['dataset'],
               '--dataset', c['dataset'],
               '--backbone', 'resnet50',
               '--shot', str(c['k']),
               '--seed', '0',
               '--n-class', str(N_CLASS[c['dataset']]),
               '--no-decomp', '--no-pfm',
               '--path', CKPT.format(ds=c['dataset']),
               '--savepath', os.path.relpath(out, ROOT),
               '--eval-resize', '256',
               '--num-workers', '0']
        print('\n[cell] %s %s/%s k=%d' % (c['dataset'], c['kind'], c['level'], c['k']))
        with open(log, 'w') as lf:
            lf.write(' '.join(cmd) + '\n')
            lf.flush()
            try:
                r = subprocess.run(cmd, cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT,
                                   timeout=args.timeout)
                rc = r.returncode
            except subprocess.TimeoutExpired:
                rc = -9
        if rc != 0:
            print('[FAIL] rc=%d, see %s' % (rc, os.path.relpath(log, ROOT)))
            continue
        done += 1
        dt = (time.time() - t0) / 60.0
        print('[ ok ] %d/%d done, %.1f min elapsed' % (done, len(todo), dt))

    print('\nfinished: %d cells, %.1f min' % (done, (time.time() - t0) / 60.0))


if __name__ == '__main__':
    main()
