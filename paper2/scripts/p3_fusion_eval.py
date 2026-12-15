#!/usr/bin/env python
"""P3: does the fusion rule matter, and does it explain the P2 mechanism result?

One pass over the eval set computes, for *identical* supports and queries:

  rule A - native prototype pooling: all k supports go into the model in one
           call; the model averages the k foreground/background prototypes
           internally and emits one logit map. This is the rule every number in
           P0/P1/P2 was produced with.
  rule B - per-support prediction averaging: k separate single-support calls,
           softmax each, average the probability maps, argmax.
  rule C - per-support majority vote: k separate single-support calls, argmax
           each, a pixel is crack if strictly more than half the supports call
           it crack (even k -> ties fall to background).
  rule C2 - per-support OR (secondary, recorded, not headlined): crack if any
           support calls it crack.

`test_ablation.py` is not imported or modified. This script re-implements its
evaluate() loop - same class remapping (pred[pred==1]=cls, mask_q[mask_q==1]=cls),
same mIOU(3), same 5-seed loop driven by set_seed(args.seed + seed), same
eval_resize - so rule A here is comparable with the stored P1/P2 cells, and the
k=1 positive control below proves it.

The four rules come out of the same batch, so B-A, C-A and C2-A are strictly
paired by construction: same support ids, same query, same seed.

Positive control: at k=1 rule A must reproduce the stored k=1 baseline
(DeepCrack 84.75, CrackForest 73.42) and rules B/C must equal rule A
bit-for-bit, because with a single support there is nothing to fuse. If either
half of that fails, the harness is wrong and no P3 number may be reported.

Usage (the resumable driver is p3_eval3.py):
    python paper2/scripts/p3_fusion_eval.py --data-root <root> \
        --dataset DeepCrack --shot 5 --condition clean --savepath <dir>
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn import DataParallel
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from dataset.fewshot import FewShot                      # noqa: E402
from model.CrackNex_ablation import CrackNex             # noqa: E402
from util.utils import count_params, set_seed, mIOU      # noqa: E402

sys.path.insert(0, os.path.join(ROOT, 'paper2', 'scripts'))
import p2_hook                                           # noqa: E402

N_CLASS = {'LCSD': 2, 'DeepCrack': 1, 'CrackForest': 1}
VAL_EPISODES = {'LCSD': 41, 'DeepCrack': 108, 'CrackForest': 24}
RULES = ('A', 'B', 'C', 'C2')


def parse_args():
    p = argparse.ArgumentParser(description='P3 fusion-rule evaluation')
    p.add_argument('--data-root', type=str, required=True)
    p.add_argument('--dataset', type=str, required=True,
                   choices=['DeepCrack', 'CrackForest', 'LCSD'])
    p.add_argument('--backbone', type=str, default='resnet50')
    p.add_argument('--shot', type=int, required=True)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--path', type=str, required=True, help='H-arm checkpoint')
    p.add_argument('--savepath', type=str, required=True)
    p.add_argument('--num-workers', type=int, default=0)
    p.add_argument('--eval-resize', type=int, default=256)
    # corruption condition, reusing the frozen P2 parameters verbatim
    p.add_argument('--condition', type=str, default='clean',
                   help='clean, or <kind>_<level> from the P2 addendum G grid')
    p.add_argument('--limit', type=int, default=0,
                   help='evaluate only the first N queries (smoke test)')
    # 2026-12-15 (CI evaluation 2026-12-14, B-class item 14): the fusion result
    # was measured on H only. Re-running it on A (SSP only) and D (all four
    # modules) checks whether "Avg/Vote beat Pool, Union trails" is a property
    # of the fusion rule or an artefact of the weak H configuration. Default H
    # keeps every earlier invocation bit-identical.
    p.add_argument('--config', type=str, default='H', choices=['A', 'H', 'D'],
                   help='module flags of the checkpoint being evaluated: '
                        'A = SSP only, H = SSP+ASPP (default), D = all four')
    return p.parse_args()


# module flags per configuration, matching the ablation variants of the
# companion paper (A = SSP only; H = SSP + ASPP; D = Decomp + PFM + SSP + ASPP)
CONFIG_FLAGS = {
    'A': dict(use_decomp=False, use_aspp=False, use_pfm=False, use_ssp=True),
    'H': dict(use_decomp=False, use_aspp=True, use_pfm=False, use_ssp=True),
    'D': dict(use_decomp=True, use_aspp=True, use_pfm=True, use_ssp=True),
}


def split_condition(cond):
    if cond == 'clean':
        return None, None
    kind = cond.split('_')[0]
    level = cond.split('_')[1]
    if kind not in ('erode', 'dilate', 'jitter', 'dropout', 'noop'):
        raise ValueError('unknown corruption kind in condition %r' % cond)
    return kind, level


def main():
    args = parse_args()
    kind, level = split_condition(args.condition)
    os.makedirs(args.savepath, exist_ok=True)

    n_class = N_CLASS[args.dataset]
    testset = FewShot(args.data_root, None, 'val', args.shot,
                      VAL_EPISODES[args.dataset], n_class=n_class,
                      eval_resize=args.eval_resize)
    if kind is not None:
        # Corrupt only the support masks, with the frozen P2 parameters and the
        # frozen per-annotation rng, so a P3 corruption cell sees exactly the
        # corrupted annotation the matching P2 cell saw.
        p2_hook.install(kind, level, args.dataset,
                        stats_path=os.path.join(args.savepath, 'survival.json'))
    testloader = DataLoader(testset, batch_size=1, shuffle=False,
                            pin_memory=True, num_workers=args.num_workers,
                            drop_last=False)

    model = CrackNex(args.backbone, **CONFIG_FLAGS[args.config])
    ckpt = torch.load(args.path, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict']
                          if isinstance(ckpt, dict) and 'model_state_dict' in ckpt
                          else ckpt)
    print('Evaluating model:', args.path)
    print('Params: %.1fM' % count_params(model))
    net = DataParallel(model).cuda()
    net.eval()

    per_rule = {r: [] for r in RULES}
    for seed in range(5):
        set_seed(args.seed + seed)
        metrics = {r: mIOU(3) for r in RULES}
        support_ids = []
        n_done = 0
        t0 = time.time()
        for batch in testloader:
            (img_s, hiseq_s, mask_s, img_q, hiseq_q, mask_q,
             cls, ids, id_q) = batch
            img_q, hiseq_q, mask_q = img_q.cuda(), hiseq_q.cuda(), mask_q.cuda()
            img_s = [t.cuda() for t in img_s]
            hiseq_s = [t.cuda() for t in hiseq_s]
            mask_s = [t.cuda() for t in mask_s]
            cls_v = cls[0].item()

            with torch.no_grad():
                out_a = net(img_s, hiseq_s, mask_s, img_q, hiseq_q, mask_q)[0]
                maps = []
                for j in range(len(img_s)):
                    o = net([img_s[j]], [hiseq_s[j]], [mask_s[j]],
                            img_q, hiseq_q, mask_q)[0]
                    maps.append(F.softmax(o, dim=1))

            stack = torch.stack(maps, 0)                     # (k, 1, 2, H, W)
            # class dim of each map is dim 1, i.e. dim 2 once stacked; taking
            # argmax(dim=1) here would reduce the size-1 batch dim instead and
            # silently make every vote 0 (it did, in the first smoke run).
            votes = stack.argmax(dim=2)                      # (k, 1, H, W)
            crack_votes = (votes == 1).float().sum(dim=0)    # (1, H, W)
            kk = float(len(maps))
            preds = {
                'A': out_a.argmax(dim=1),
                'B': stack.mean(dim=0).argmax(dim=1),
                'C': ((crack_votes * 2.0) > kk).long(),
                'C2': (crack_votes > 0).long(),
            }
            for r, pred in preds.items():
                pred = pred.clone()
                pred[pred == 1] = cls_v
                mq = mask_q.clone()
                mq[mq == 1] = cls_v
                metrics[r].add_batch(pred.cpu().numpy(), mq.cpu().numpy())
            support_ids.append(list(ids))
            n_done += 1
            if args.limit and n_done >= args.limit:
                break

        seed_vals = {}
        for r in RULES:
            miou = float(metrics[r].evaluate()) * 100.0
            per_rule[r].append(miou)
            seed_vals[r] = round(miou, 4)
            print('seed %d rule %s mIoU %.4f' % (seed, r, miou))
        print('  %d queries in %.1f s' % (n_done, time.time() - t0))
        with open(os.path.join(args.savepath, 'seed%d.json' % seed), 'w') as f:
            json.dump({'weight': args.path, 'dataset': args.dataset,
                       'shot': args.shot, 'condition': args.condition,
                       'seed': seed, 'n_queries': n_done, 'miou': seed_vals},
                      f, indent=2)
        if seed == 0:
            with open(os.path.join(args.savepath, 'support_ids_seed0.json'), 'w') as f:
                json.dump(support_ids, f)

    summary = {
        'weight': args.path, 'dataset': args.dataset, 'shot': args.shot,
        'condition': args.condition, 'corruption': [kind, level],
        'backbone': args.backbone, 'n_class': n_class,
        'eval_resize': args.eval_resize, 'num_workers': args.num_workers,
        'config': args.config,
        'flags': {'no_decomp': not CONFIG_FLAGS[args.config]['use_decomp'],
                  'no_aspp': not CONFIG_FLAGS[args.config]['use_aspp'],
                  'no_pfm': not CONFIG_FLAGS[args.config]['use_pfm'],
                  'no_ssp': not CONFIG_FLAGS[args.config]['use_ssp']},
        'seeds': list(range(5)),
        'per_seed_miou': {r: [round(x, 4) for x in per_rule[r]] for r in RULES},
        'mean_miou': {r: round(sum(per_rule[r]) / len(per_rule[r]), 4)
                      for r in RULES},
        'std_miou': {r: round(float(np.std(per_rule[r])), 4) for r in RULES},
        'rules': {
            'A': 'native pooled prototype (one call, all k supports)',
            'B': 'mean of per-support softmax maps',
            'C': 'per-support majority vote, ties to background',
            'C2': 'per-support OR (secondary)',
        },
        'command': ' '.join(sys.argv),
    }
    with open(os.path.join(args.savepath, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({r: (summary['mean_miou'][r], summary['std_miou'][r])
                      for r in RULES}, indent=1))
    print('Wrote %s' % os.path.join(args.savepath, 'summary.json'))


if __name__ == '__main__':
    main()
