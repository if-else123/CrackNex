#!/usr/bin/env python
"""Worker for eval_official.py. Runs in a fresh Python subprocess.

This script is NOT called directly. It is invoked by eval_official.py so
that its sys.path is fully controlled here:
  - sys.path.insert(0, '_official') so `from model.CrackNex_matching
    import CrackNex` resolves to the OFFICIAL copy (with BN in
    global_avg_pool)
  - main-repo `dataset` and `util` are imported next (they do NOT live
    under _official/, so no collision — _official only contains model/)
  - the main repo's `model/` package is NEVER put on sys.path, so it
    never enters sys.modules

Why subprocess and not in-process import:
  The main repo's model/CrackNex_matching.py:59 is missing
  `nn.BatchNorm2d(512)` in global_avg_pool compared to
  test_5shot/model/CrackNex_matching.py:59. In-process sys.path
  manipulation risks sys.modules caching the wrong module and silently
  loading the wrong weights. A subprocess gives us zero shared state.

See eval_official.py docstring for the full protocol-alignment story.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import DataParallel
from torch.utils.data import DataLoader

# --- sys.path setup: _official FIRST so its model/ wins ---
REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / '_official'))
sys.path.insert(0, str(REPO_ROOT))  # main repo for dataset/ and util/

# Official model (from _official/model/):
from model.CrackNex_matching import CrackNex as CrackNexOfficial  # noqa: E402
# Main-repo dataset and util (NOT under _official/):
from dataset.fewshot import FewShot                               # noqa: E402
from util.utils import count_params, set_seed, mIOU               # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-root', type=str, required=True)
    ap.add_argument('--dataset', type=str, default='LCSD',
                    choices=['LCSD', 'llCrackSeg9k', 'DeepCrack', 'CrackForest', 'CHCrack5K'])
    ap.add_argument('--backbone', type=str, choices=['resnet50', 'resnet101'], default='resnet50')
    ap.add_argument('--shot', type=int, default=1)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--n-class', type=int, required=True)
    ap.add_argument('--path', type=str, required=True)
    ap.add_argument('--savepath', type=str, required=True)
    ap.add_argument('--eval-resize', type=int, default=256)
    ap.add_argument('--num-workers', type=int, default=0)
    return ap.parse_args()


def evaluate(model, dataloader):
    metric = mIOU(3)
    for img_s_list, hiseq_s_list, mask_s_list, img_q, hiseq_q, mask_q, cls, _, id_q in dataloader:
        img_q, hiseq_q, mask_q = img_q.cuda(), hiseq_q.cuda(), mask_q.cuda()
        for k in range(len(img_s_list)):
            img_s_list[k], hiseq_s_list[k], mask_s_list[k] = (
                img_s_list[k].cuda(), hiseq_s_list[k].cuda(), mask_s_list[k].cuda())
        cls = cls[0].item()

        with torch.no_grad():
            out_ls = model(img_s_list, hiseq_s_list, mask_s_list, img_q, hiseq_q, mask_q)
        pred = torch.argmax(out_ls[0], dim=1)
        pred[pred == 1] = cls
        mask_q[mask_q == 1] = cls

        metric.add_batch(pred.cpu().numpy(), mask_q.cpu().numpy())
    return metric.evaluate() * 100.0


def git_hash():
    try:
        return subprocess.check_output(
            ['git', 'rev-parse', '--short', 'HEAD'],
            stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return 'unknown'


def main():
    args = parse_args()
    print('\n' + str(args))
    print('Official model class file: %s' % CrackNexOfficial.__module__
          + '.' + CrackNexOfficial.__name__)

    os.makedirs(args.savepath, exist_ok=True)

    eval_resize = args.eval_resize if args.eval_resize else None
    testset = FewShot(args.data_root, None, 'val',
                      args.shot, episode=100, n_class=args.n_class,
                      eval_resize=eval_resize)
    kept = len(testset)
    print('LCSD val after filter: %d images (expected 40; "41" is '
          'pre-filter, _filter_ids drops one).' % kept)

    testloader = DataLoader(testset, batch_size=1, shuffle=False,
                            pin_memory=True, num_workers=args.num_workers,
                            drop_last=False)

    model = CrackNexOfficial(args.backbone)
    checkpoint = torch.load(args.path, map_location='cpu', weights_only=False)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model_state = checkpoint['model_state_dict']
    else:
        model_state = checkpoint
    # strict=True on purpose. Silent mismatch = Day 9 failure mode.
    model.load_state_dict(model_state)
    print('Loaded state_dict strictly: %d keys' % len(model_state))
    print('Params: %.1fM' % count_params(model))

    best_model = DataParallel(model).cuda()
    best_model.eval()

    per_seed_miou = []
    for seed in range(5):
        print('\nRun %i:' % (seed + 1))
        set_seed(args.seed + seed)
        miou = evaluate(best_model, testloader)
        per_seed_miou.append(miou)
        with open(os.path.join(args.savepath, 'seed%d.json' % seed), 'w') as f:
            json.dump({'weight': args.path, 'seed': seed,
                       'miou': round(miou, 4)}, f, indent=2)
        print('  mIoU: %.4f' % miou)

    mean = sum(per_seed_miou) / len(per_seed_miou)
    std = float(np.std(per_seed_miou))

    summary = {
        'weight': args.path,
        'dataset': args.dataset,
        'backbone': args.backbone,
        'shot': args.shot,
        'n_class': args.n_class,
        'kept_val_images': kept,
        'seeds': list(range(5)),
        'per_seed_miou': [round(x, 4) for x in per_seed_miou],
        'mean_miou': round(mean, 4),
        'std_miou': round(std, 4),
        'eval_resolution': {
            'size': eval_resize,
            'source': ('explicit --eval-resize' if eval_resize
                       else 'native (official-paper protocol)'),
        },
        'num_workers': args.num_workers,
        'official_model_file': os.path.abspath(CrackNexOfficial.__module__.split('.')[0] + '.py')
        if '.' in CrackNexOfficial.__module__ else '?',
        'git': git_hash(),
        'command': ' '.join(sys.argv),
        'eval_command': ' '.join(sys.argv),
        'note': ('Original CrackNex authors\' pretrained weights, re-evaluated '
                 'under our 6k eval protocol (same dataset filter, same '
                 '5-seed schedule, eval_resize=256, num_workers=0). Only '
                 'eval crop differs from the paper\'s reported number '
                 '(native vs 256).'),
    }
    with open(os.path.join(args.savepath, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)

    print('\n' + '*' * 40)
    print('Averaged mIoU on 5 seeds: %.2f ± %.2f' % (mean, std))
    print('Wrote %s' % os.path.join(args.savepath, 'summary.json'))
    print('*' * 40)


if __name__ == '__main__':
    main()
