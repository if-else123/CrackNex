"""Evaluate the OSLSM re-implementation on the crack grid.

No training: the paper's method produces the classifier from one forward pass
of the support, and both VGG16 bodies here are frozen at their ImageNet init
(see model/oslsm.py docstring for the 4 GB constraint). Evaluation protocol is
copied from test_ablation.evaluate(): FewShot val loader, mIOU over 3 classes
with the `pred==1 -> cls` remap, 5 eval seeds.
"""
from dataset.fewshot import FewShot
from model.oslsm import OSLSM
from util.utils import set_seed, mIOU, count_params

import argparse
import json
import os
import subprocess
import sys
import time
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm


def parse_args():
    p = argparse.ArgumentParser(description='OSLSM re-implementation evaluation')
    p.add_argument('--data-root', type=str, required=True)
    p.add_argument('--dataset', type=str, required=True,
                   choices=['DeepCrack', 'CrackForest', 'LCSD', 'llCrackSeg9k'])
    p.add_argument('--shot', type=int, default=1)
    p.add_argument('--crop-size', type=int, default=256,
                   help='eval center-crop size; keep 256 to match the 6k grid')
    p.add_argument('--head', type=str, default='hash', choices=['hash', 'ridge'],
                   help='hash = paper mechanism (fixed weight hashing, needs the '
                        'unobtainable authors weights so ours is regenerated from a seed); '
                        'ridge = closed-form per-episode logistic fit on the masked support')
    p.add_argument('--ridge-lambda', type=float, default=0.1)
    p.add_argument('--hash-seed', type=int, default=0)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--num-workers', type=int, default=0)
    p.add_argument('--save-predictions', action='store_true')
    p.add_argument('--out-dir', type=str, default=None,
                   help='default: outdir/baselines/<dataset>/oslsm_<head>/seed<seed>')
    args = p.parse_args()
    return args


def evaluate(model, loader, save_dir=None):
    metric = mIOU(3)
    tbar = tqdm(loader)
    for img_s_list, hiseq_s_list, mask_s_list, img_q, hiseq_q, mask_q, cls, _, id_q in tbar:
        img_q, hiseq_q, mask_q = img_q.cuda(), hiseq_q.cuda(), mask_q.cuda()
        for k in range(len(img_s_list)):
            img_s_list[k] = img_s_list[k].cuda()
            hiseq_s_list[k] = hiseq_s_list[k].cuda()
            mask_s_list[k] = mask_s_list[k].cuda()
        cls = cls[0].item()

        out_ls = model(img_s_list, hiseq_s_list, mask_s_list, img_q, hiseq_q, mask_q)
        pred = torch.argmax(out_ls[0], dim=1)
        pred[pred == 1] = cls
        mask_q[mask_q == 1] = cls

        if save_dir is not None:
            os.makedirs(save_dir, exist_ok=True)
            import numpy as np
            from PIL import Image
            result = pred.squeeze(0).cpu().numpy().copy()
            result[result == 2] = 255
            Image.fromarray(np.uint8(result)).save(
                os.path.join(save_dir, id_q[0] + '_pred.png'))

        metric.add_batch(pred.cpu().numpy(), mask_q.cpu().numpy())
        tbar.set_description('mIOU: %.2f' % (metric.evaluate() * 100.0))
    return metric.evaluate() * 100.0, metric.hist.copy()


def decompose(hist):
    """Split the pooled mIoU into the parts that decide *why* it is low.

    mIOU(3) averages the background and crack IoUs, so a single number cannot
    tell "floods the image with false foreground" from "finds almost no crack".
    Those two have opposite implications for whether the re-implementation or
    the method is at fault, so the confusion matrix is reported alongside.
    hist[true, pred]; rows/cols 0=background, 1=crack, 2=the ignore class.
    """
    valid = hist[:2, :2].sum()
    iu = np.diag(hist) / (hist.sum(axis=1) + hist.sum(axis=0) - np.diag(hist))
    return {
        'background_iou': float(iu[0]) * 100.0,
        'crack_iou': float(iu[1]) * 100.0,
        'pred_crack_ratio': float(hist[:2, 1].sum()) / float(valid) * 100.0,
        'gt_crack_ratio': float(hist[1, :2].sum()) / float(valid) * 100.0,
        'valid_pixels': int(valid),
    }


def git_hash():
    try:
        return subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return 'unknown'


def main():
    args = parse_args()
    print('\n' + str(args))
    out_dir = args.out_dir or 'outdir/baselines/%s/oslsm_%s/seed%d' % (
        args.dataset, args.head, args.seed)
    os.makedirs(out_dir, exist_ok=True)

    valset = FewShot(args.data_root, None, 'val', args.shot, 100,
                     n_class=1, eval_resize=args.crop_size)
    valloader = DataLoader(valset, batch_size=1, shuffle=False, pin_memory=True,
                           num_workers=args.num_workers, drop_last=False)
    print('val episodes (FewShot-filtered ids): %d' % len(valset))

    torch.backends.cudnn.benchmark = False
    set_seed(args.seed)
    model = OSLSM(hash_seed=args.hash_seed, head=args.head,
                  ridge_lambda=args.ridge_lambda).cuda().eval()
    print('Params: %.2fM (all frozen)' % count_params(model))

    t0 = time.time()
    scores = []
    diags = []
    hist_sum = np.zeros((3, 3))
    for seed in range(5):
        set_seed(args.seed + seed)
        miou, hist = evaluate(model, valloader,
                              save_dir=os.path.join(out_dir, 'pred_seed0')
                              if (args.save_predictions and seed == 0) else None)
        scores.append(miou)
        diags.append(decompose(hist))
        hist_sum += hist
        print('Run %i mIoU: %.2f  (crack IoU %.2f, pred-crack %.2f%% vs GT %.2f%%)'
              % (seed + 1, miou, diags[-1]['crack_iou'],
                 diags[-1]['pred_crack_ratio'], diags[-1]['gt_crack_ratio']))
    mean = sum(scores) / len(scores)
    std = float(np.std(scores))
    result = {
        'method': 'OSLSM (our PyTorch re-implementation)',
        'head': args.head,
        'dataset': args.dataset,
        'shot': args.shot,
        'crop': args.crop_size,
        'protocol': 'fully frozen ImageNet VGG16 backbones, no crack-domain training; '
                    '5 eval seeds over the same FewShot val ids as the 6k grid',
        'scores': scores,
        'mean': mean,
        'std': std,
        'diagnostics': {
            'pooled_over_5_seeds': decompose(hist_sum),
            'per_seed': diags,
            'note': 'IoU values are percentages; pred/gt_crack_ratio are the share of '
                    'valid pixels labelled crack by the model and by the ground truth. '
                    'Added 2026-10-12 to decide whether a below-floor mIoU comes from '
                    'false-positive flooding or from missing the crack class.',
        },
        'model_meta': model.meta,
        'val_episodes': len(valset),
        'seed': args.seed,
        'git': git_hash(),
        'command': ' '.join(sys.argv),
        'wall_min': (time.time() - t0) / 60.0,
    }
    with open(os.path.join(out_dir, 'eval_oslsm.json'), 'w') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print('\nAveraged mIoU on 5 seeds: %.2f (std %.2f)' % (mean, std))


if __name__ == '__main__':
    main()
