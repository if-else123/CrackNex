#!/usr/bin/env python
"""Evaluate an official CrackNex pretrained weight under our 6k eval protocol.

This is a THIN WRAPPER. It calls _official_eval_worker.py as a subprocess so
the main repo's `model` package is never imported in the worker process —
the worker puts `_official/` on sys.path and imports the official model
directly. This avoids the sys.modules collision trap where the main repo's
`model/CrackNex_matching.py` (missing BN in global_avg_pool) would silently
shadow the official one.

Purpose
-------
The 4 official .pth files under pretrained/ (LCSD_resnet{50,101}_{1,5}shot)
were trained by the original CrackNex authors with native-size eval. This
script runs them under our 6k eval protocol so the resulting mIoU values
can be compared with our A/A'/D/E/H LCSD 6k numbers.

Protocol alignment (vs. our 6k eval):
  - dataset: LCSD, --n-class 2         (both ours and official map agree)
  - filter:  _filter_ids keeps 40 images (byte-identical between
            test_5shot/dataset/fewshot.py and dataset/fewshot.py)
  - seed:    set_seed(args.seed + k) for k in 0..4  (same schedule as
            test_ablation.py and test_5shot/test.py)
  - crop:    --eval-resize 256         (matches our 6k; the paper's 63.85
            is native-size, so this is the ONLY protocol gap we're
            deliberately closing)
  - workers: --num-workers 0           (matches evaluate_all.py)

Refresh the _official/ mirror:
    bash eval_official_sync.sh

Usage
-----
  python eval_official.py \
      --data-root ./Datasets_CrackNex/LCSD \
      --dataset LCSD --n-class 2 --shot 1 \
      --backbone resnet50 \
      --path pretrained/LCSD_resnet50_1shot_63.85.pth \
      --savepath results_official/LCSD/resnet50_1shot \
      --eval-resize 256 --num-workers 0

Outputs under --savepath:
  seed{0..4}.json   per-seed mIoU + weight path
  summary.json      mean/std + full protocol (git, eval_resize, num_workers)
"""
import argparse
import subprocess
import sys


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-root', type=str, required=True)
    ap.add_argument('--dataset', type=str, default='LCSD',
                    choices=['LCSD', 'llCrackSeg9k', 'DeepCrack', 'CrackForest', 'CHCrack5K'])
    ap.add_argument('--backbone', type=str, choices=['resnet50', 'resnet101'], default='resnet50')
    ap.add_argument('--shot', type=int, default=1)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--n-class', type=int, required=True,
                    help='PASS EXPLICITLY. LCSD=2, DeepCrack/CrackForest=1.')
    ap.add_argument('--path', type=str, required=True, help='checkpoint .pth')
    ap.add_argument('--savepath', type=str, required=True)
    ap.add_argument('--eval-resize', type=int, default=256,
                    help='square center-crop size for eval. 256 matches our 6k. '
                         'Set to 0 to force native-size (official-paper protocol).')
    ap.add_argument('--num-workers', type=int, default=0)
    args = ap.parse_args()
    return args


def main():
    args = parse_args()
    cmd = [
        sys.executable, '-W', 'ignore', '_official_eval_worker.py',
        '--data-root', args.data_root,
        '--dataset', args.dataset,
        '--backbone', args.backbone,
        '--shot', str(args.shot),
        '--seed', str(args.seed),
        '--n-class', str(args.n_class),
        '--path', args.path,
        '--savepath', args.savepath,
        '--eval-resize', str(args.eval_resize),
        '--num-workers', str(args.num_workers),
    ]
    print('$' + ' '.join(cmd))
    r = subprocess.run(cmd, check=False, timeout=3600)
    sys.exit(r.returncode)


if __name__ == '__main__':
    main()
