"""Trivial-predictor floors for the 6k eval protocol.

Reviewers ask "is this above the all-background predictor?" -- that question has
a number only if we compute it, so this script evaluates the two constant
predictors on exactly the FewShot val id set that the baseline grid uses.
No model, no GPU, no accuracy claim about any method.
"""
from dataset.fewshot import FewShot
from util.utils import mIOU

import argparse
import json
import numpy as np
import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-root', type=str, required=True)
    p.add_argument('--dataset', type=str, required=True)
    p.add_argument('--crop-size', type=int, default=256)
    p.add_argument('--shot', type=int, default=1)
    p.add_argument('--out', type=str, default=None)
    args = p.parse_args()

    valset = FewShot(args.data_root, None, 'val', args.shot, 100,
                     n_class=1, eval_resize=args.crop_size)
    # Pooled accumulation (one confusion matrix over the whole val set) is what
     # test_ablation.evaluate() does, so the floor has to be computed the same way
    # or the two numbers are not comparable. Per-image mean kept as secondary.
    pooled = {n: mIOU(3) for n in ('all_background', 'all_foreground')}
    per_image = {n: [] for n in pooled}
    ratios = []
    for idx in range(len(valset)):
        _, _, _, _, _, mask_q, cls, _, _ = valset[idx]
        # indexing the dataset directly (no DataLoader collate) yields a plain
        # int for cls, a tensor only under batch=1 collation
        cls = int(cls.item()) if torch.is_tensor(cls) else int(cls)
        m = mask_q.clone()
        m[m == 1] = cls                      # same remap the real evaluator applies
        mask_np = m.numpy()[None]
        valid = mask_np != 255
        total = int(valid.sum())
        crack = int(((mask_np == cls) & valid).sum())
        ratios.append(crack / max(1, total))
        for name, pred in (('all_background', np.zeros_like(mask_np)),
                           ('all_foreground', np.full_like(mask_np, cls))):
            pooled[name].add_batch(pred, mask_np)
            metric = mIOU(3)
            metric.add_batch(pred, mask_np)
            per_image[name].append(metric.evaluate() * 100.0)

    out = {
        'dataset': args.dataset,
        'protocol': 'same FewShot(val) ids, deterministic center-crop and pooled '
                    'mIOU(3) accumulation as the baseline grid; pred==1 -> cls remap, '
                    '255 ignored',
        'val_images': len(ratios),
        'crack_ratio_mean': float(np.mean(ratios)),
        'crack_ratio_min': float(np.min(ratios)),
        'crack_ratio_max': float(np.max(ratios)),
        'all_background_miou_pooled': float(pooled['all_background'].evaluate() * 100.0),
        'all_foreground_miou_pooled': float(pooled['all_foreground'].evaluate() * 100.0),
        'all_background_miou_per_image_mean': float(np.mean(per_image['all_background'])),
        'all_foreground_miou_per_image_mean': float(np.mean(per_image['all_foreground'])),
    }
    print(json.dumps(out, indent=2))
    if args.out:
        with open(args.out, 'w') as f:
            json.dump(out, f, indent=2)


if __name__ == '__main__':
    main()
