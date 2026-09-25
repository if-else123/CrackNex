#!/usr/bin/env python
"""Ablation testing with auto-named JSON output + optional prediction saving.

Mirrors test.py but uses the CrackNex_ablation model class so the
--no-{decomp,aspp,pfm,ssp} flags match what train_ablation.py produced.
Writes to --savepath (default ./results/):
    seed{0..4}.json   per-seed mIoU + weight path
    summary.json      mean/std + command + git hash
    seed0/*.png       sample predictions (only for seed 0, to keep size bounded)
"""
from dataset.fewshot import FewShot
from model.CrackNex_ablation import CrackNex
from util.utils import count_params, set_seed, mIOU

import argparse
import json
import os
import subprocess
import sys
import torch
from torch.nn import DataParallel
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
from PIL import Image


def parse_args():
    parser = argparse.ArgumentParser(description='Ablation Study - Testing')
    parser.add_argument('--data-root', type=str, required=True)
    parser.add_argument('--dataset', type=str, default='llCrackSeg9k',
                        choices=['llCrackSeg9k', 'LCSD', 'DeepCrack', 'CrackForest', 'CHCrack5K'])
    parser.add_argument('--backbone', type=str, choices=['resnet50', 'resnet101'], default='resnet50')
    parser.add_argument('--shot', type=int, default=1)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--n-class', type=int, default=None)
    parser.add_argument('--path', type=str, help='checkpoint path')
    parser.add_argument('--savepath', type=str, default='./results/')
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--save-predictions', action='store_true',
                        help='save per-sample prediction PNGs under --savepath/seed0/')

    parser.add_argument('--no-decomp', action='store_true')
    parser.add_argument('--no-aspp', action='store_true')
    parser.add_argument('--no-pfm', action='store_true')
    parser.add_argument('--no-ssp', action='store_true')

    args = parser.parse_args()
    return args


def evaluate(model, dataloader, args, save_dir=None):
    tbar = tqdm(dataloader)
    num_classes = 3
    metric = mIOU(num_classes)

    for i, (img_s_list, hiseq_s_list, mask_s_list, img_q, hiseq_q, mask_q, cls, _, id_q) in enumerate(tbar):
        img_q, hiseq_q, mask_q = img_q.cuda(), hiseq_q.cuda(), mask_q.cuda()
        for k in range(len(img_s_list)):
            img_s_list[k], hiseq_s_list[k], mask_s_list[k] = img_s_list[k].cuda(), hiseq_s_list[k].cuda(), mask_s_list[k].cuda()
        cls = cls[0].item()

        with torch.no_grad():
            out_ls = model(img_s_list, hiseq_s_list, mask_s_list, img_q, hiseq_q, mask_q)
        pred = torch.argmax(out_ls[0], dim=1)

        pred[pred == 1] = cls
        mask_q[mask_q == 1] = cls

        if save_dir is not None:
            os.makedirs(save_dir, exist_ok=True)
            result = pred.squeeze(0).cpu().numpy().copy()
            result[result == 2] = 255
            Image.fromarray(np.uint8(result)).save(
                os.path.join(save_dir, os.path.splitext(os.path.basename(id_q[0]))[0] + '_pred.png'))

        metric.add_batch(pred.cpu().numpy(), mask_q.cpu().numpy())
        tbar.set_description("Testing mIOU: %.2f" % (metric.evaluate() * 100.0))

    return metric.evaluate() * 100.0


def git_hash():
    try:
        return subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return 'unknown'


def main():
    args = parse_args()
    print('\n' + str(args))

    n_class_map = {'LCSD': 2, 'llCrackSeg9k': 2, 'DeepCrack': 1, 'CrackForest': 1, 'CHCrack5K': 1}
    n_class = args.n_class if args.n_class is not None else n_class_map.get(args.dataset, 1)

    val_episodes_map = {'LCSD': 41, 'llCrackSeg9k': 1486, 'DeepCrack': 108,
                        'CrackForest': 24, 'CHCrack5K': 501}
    val_episodes = val_episodes_map.get(args.dataset, 100)

    testset = FewShot(args.data_root, None, 'val', args.shot, val_episodes, n_class=n_class)
    testloader = DataLoader(testset, batch_size=1, shuffle=False,
                            pin_memory=True, num_workers=args.num_workers, drop_last=False)

    model = CrackNex(
        args.backbone,
        use_decomp=not args.no_decomp,
        use_aspp=not args.no_aspp,
        use_pfm=not args.no_pfm,
        use_ssp=not args.no_ssp,
    )
    checkpoint_path = args.path
    print('Evaluating model:', checkpoint_path)

    checkpoint = torch.load(checkpoint_path, weights_only=False)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model_state = checkpoint['model_state_dict']
        print('Loaded resume ckpt (epoch=%d, best_mIOU=%.2f)'
              % (checkpoint.get('epoch', 0), checkpoint.get('previous_best', 0)))
    else:
        model_state = checkpoint
    model.load_state_dict(model_state)

    print('\nParams: %.1fM' % count_params(model))
    best_model = DataParallel(model).cuda()
    best_model.eval()

    os.makedirs(args.savepath, exist_ok=True)

    print('\nEvaluating on 5 seeds.....')
    per_seed_miou = []
    for seed in range(5):
        print('\nRun %i:' % (seed + 1))
        set_seed(args.seed + seed)
        pred_dir = os.path.join(args.savepath, 'seed0') if (seed == 0 and args.save_predictions) else None
        miou = evaluate(best_model, testloader, args, save_dir=pred_dir)
        per_seed_miou.append(miou)
        with open(os.path.join(args.savepath, 'seed%d.json' % seed), 'w') as f:
            json.dump({'weight': checkpoint_path, 'seed': seed,
                       'miou': round(miou, 4)}, f, indent=2)

    mean = sum(per_seed_miou) / len(per_seed_miou)
    std = float(np.std(per_seed_miou))
    summary = {
        'weight': checkpoint_path,
        'dataset': args.dataset,
        'backbone': args.backbone,
        'shot': args.shot,
        'flags': {
            'no_decomp': args.no_decomp, 'no_aspp': args.no_aspp,
            'no_pfm': args.no_pfm, 'no_ssp': args.no_ssp,
        },
        'seeds': list(range(5)),
        'per_seed_miou': [round(x, 4) for x in per_seed_miou],
        'mean_miou': round(mean, 4),
        'std_miou': round(std, 4),
        'git': git_hash(),
        'command': ' '.join(sys.argv),
    }
    summary_path = os.path.join(args.savepath, 'summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print('Wrote %s' % summary_path)

    print('\n' + '*' * 32)
    print('Averaged mIOU on 5 seeds: %.2f ± %.2f' % (mean, std))
    print('*' * 32 + '\n')


if __name__ == '__main__':
    main()
