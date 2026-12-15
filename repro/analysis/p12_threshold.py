#!/usr/bin/env python
"""P12: probability-threshold sweep (report C class).

The evaluation binarises with argmax, which for the two-class score is the same
as a 0.5 probability threshold on the crack class. This script re-scores one
weight under a sweep of crack-probability thresholds so the paper can show how
the pooled and crack-class scores move with the threshold instead of only
disclosing that the evaluation uses argmax.

Forward only. Re-scores seed-0, one dataset, one k, the native rule (Pool).
Output: paper2/results/p12/<ds>/threshold_sweep.json
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'paper2', 'scripts'))
sys.path.insert(0, os.path.join(ROOT, 'dataset'))
sys.path.insert(0, ROOT)

import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from dataset.fewshot import FewShot  # noqa: E402
from model.CrackNex_ablation import CrackNex  # noqa: E402

N_CLASS = {'DeepCrack': 1, 'CrackForest': 1, 'LCSD': 2}
VAL_EPISODES = {'DeepCrack': 97, 'CrackForest': 11, 'LCSD': 40}
THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7]


def main():
    ap = argparse.ArgumentParser(description='P12 probability-threshold sweep')
    ap.add_argument('--data-root', required=True)
    ap.add_argument('--dataset', required=True, choices=['DeepCrack', 'CrackForest', 'LCSD'])
    ap.add_argument('--path', required=True)
    ap.add_argument('--savepath', required=True)
    ap.add_argument('--shot', type=int, default=10)
    args = ap.parse_args()

    import torch.nn.functional as F

    os.makedirs(args.savepath, exist_ok=True)
    n_class = N_CLASS[args.dataset]
    testset = FewShot(args.data_root, None, 'val', args.shot,
                      VAL_EPISODES[args.dataset], n_class=n_class,
                      eval_resize=256)
    loader = DataLoader(testset, batch_size=1, shuffle=False, pin_memory=True,
                        num_workers=2, drop_last=False)

    model = CrackNex('resnet50', use_decomp=False, use_aspp=True,
                     use_pfm=False, use_ssp=True)
    ckpt = torch.load(args.path, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict']
                          if isinstance(ckpt, dict) and 'model_state_dict' in ckpt
                          else ckpt)
    net = torch.nn.DataParallel(model).cuda()
    net.eval()

    # 收集每个查询的 crack 概率图与真值（Pool 规则，argmax 基线）
    prob_maps, gt_masks = [], []
    for batch in loader:
        (img_s, hiseq_s, mask_s, img_q, hiseq_q, mask_q,
         cls, ids, id_q) = batch
        img_q, hiseq_q, mask_q = img_q.cuda(), hiseq_q.cuda(), mask_q.cuda()
        img_s = [t.cuda() for t in img_s]
        hiseq_s = [t.cuda() for t in hiseq_s]
        mask_s = [t.cuda() for t in mask_s]
        with torch.no_grad():
            out = net(img_s, hiseq_s, mask_s, img_q, hiseq_q, mask_q)[0]
            prob = F.softmax(out, dim=1)
        # crack 类索引：掩码前景类恒为 1（LCSD 标注里非背景值是 1，即使 cls 抽到 2）。
        crack_idx = 1
        prob_maps.append((prob[0, crack_idx].cpu(), mask_q[0].cpu(), int(cls[0].item())))
        del prob

    n_q = len(prob_maps)
    sweep = []
    for thr in THRESHOLDS:
        tp = fp = fn = tn = 0
        for prob, gt, cls_v in prob_maps:
            fg = (gt == 1)  # mask foreground class is 1 in the released annotations
            pred_crack = (prob > thr)
            tp += int((pred_crack & fg).sum())
            fp += int((pred_crack & ~fg).sum())
            fn += int((~pred_crack & fg).sum())
            tn += int((~pred_crack & ~fg).sum())
        iou_c = tp / max(tp + fp + fn, 1)
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        pooled_den = (2 * tn + tp + fp + fn)
        iou_pooled = (2 * tn + tp) / pooled_den if pooled_den else 0.0
        sweep.append({'threshold': thr, 'crack_iou': round(100 * iou_c, 2),
                      'pooled_mean_iou_pct': round(100 * iou_pooled, 2),
                      'precision': round(prec, 3), 'recall': round(rec, 3),
                      'tp': tp, 'fp': fp, 'fn': fn})

    out = {'dataset': args.dataset, 'shot': args.shot, 'rule': 'Pool (native)',
           'weight': os.path.basename(args.path), 'queries': n_q,
           'note': ('argmax on the two-class score equals a 0.5 threshold on the crack '
                    'probability; this sweep replaces it with explicit thresholds to show '
                    'how the pooled and crack-class scores move. Forward only.'),
           'sweep': sweep}
    with open(os.path.join(args.savepath, 'threshold_sweep.json'), 'w',
              encoding='utf-8') as f:
        json.dump(out, f, indent=1)
    print('P12 done:', json.dumps(sweep))


if __name__ == '__main__':
    main()
