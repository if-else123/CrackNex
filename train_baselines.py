from dataset.supervised import CrackSupervised
from model.baselines import build
from util.utils import count_params, set_seed, mIOU

import argparse
import json
import math
import os
import subprocess as _sp
import sys
import time
import torch
from torch.nn import CrossEntropyLoss
from torch.optim import SGD
from torch.utils.data import DataLoader
from tqdm import tqdm


def parse_args():
    p = argparse.ArgumentParser(description='Fully-supervised segmentation baselines')
    p.add_argument('--data-root', type=str, required=True)
    p.add_argument('--dataset', type=str, required=True,
                   choices=['DeepCrack', 'CrackForest', 'LCSD', 'llCrackSeg9k'])
    p.add_argument('--baseline', type=str, required=True)
    p.add_argument('--lr', type=float, default=0.001)
    p.add_argument('--batch-size', type=int, default=4,
                   help='must be >=2: torchvision DeepLabV3 uses BatchNorm in its ASPP '
                        'block and raises with batch 1 in train mode')
    p.add_argument('--episode', type=int, default=6000,
                   help='total gradient updates (typical: 600 / 2000 / 6000). Kept equal to '
                        'the few-shot grid so both see the same number of parameter updates')
    p.add_argument('--snapshot', type=int, default=1000,
                   help='iterations per reporting period; episode//snapshot periods are run')
    p.add_argument('--crop-size', type=int, default=256,
                   help='train random-crop size and eval deterministic center-crop size')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--num-workers', type=int, default=0)
    p.add_argument('--out-dir', type=str, default=None,
                   help='default: outdir/baselines/<dataset>/<baseline>/seed<seed>')
    p.add_argument('--skip-eval', action='store_true', default=False)
    args = p.parse_args()
    return args


def save_training_config(args, out_dir):
    try:
        git = _sp.check_output(['git', 'rev-parse', '--short', 'HEAD'],
                               stderr=_sp.DEVNULL).decode().strip()
    except Exception:
        git = 'unknown'
    cfg = {
        'kind': 'fully_supervised_baseline',
        'baseline': args.baseline,
        'dataset': args.dataset,
        'crop': int(args.crop_size),
        'episode': int(args.episode),
        'snapshot': int(args.snapshot),
        'batch_size': int(args.batch_size),
        'lr': float(args.lr),
        'seed': int(args.seed),
        'num_workers': int(args.num_workers),
        'loss': 'CE',
        'n_class': 2,
        'backbone_init': ('coco' if args.baseline.endswith('_coco')
                          else 'scratch' if args.baseline.endswith('_scratch')
                          else 'imagenet' if args.baseline in
                               ('fcn_resnet50', 'deeplabv3_resnet50')
                          else 'random (U-Net is trained from scratch by convention)'),
        'git': git,
        'command': ' '.join(sys.argv),
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'train_config.json'), 'w') as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
    return cfg


def evaluate(model, loader, device):
    """Mirror of train_ablation.evaluate() for a binary (background, crack) model:
    argmax over 2 channels, mIoU averaged over the 2 classes, 255 ignored."""
    metric = mIOU(2)
    model.eval()
    with torch.no_grad():
        for img, mask, _ in tqdm(loader):
            img = img.to(device)
            logits = model(img)
            pred = torch.argmax(logits, dim=1).cpu()
            metric.add_batch(pred.numpy(), mask.numpy())
    return metric.evaluate() * 100.0


def main():
    args = parse_args()
    print('\n' + str(args))
    device = 'cuda'

    save_path = args.out_dir or 'outdir/baselines/%s/%s/seed%d' % (
        args.dataset, args.baseline, args.seed)
    os.makedirs(save_path, exist_ok=True)
    save_training_config(args, save_path)

    trainset = CrackSupervised(args.data_root, args.crop_size, 'train',
                               crack_class=1, filter_valid=False)
    # One "snapshot period" = `snapshot` gradient updates of `batch_size` images
    trainset.set_iters(args.snapshot * args.batch_size)
    trainloader = DataLoader(trainset, batch_size=args.batch_size, shuffle=True,
                             pin_memory=True, num_workers=args.num_workers,
                             drop_last=True)

    valset = CrackSupervised(args.data_root, None, 'val', crack_class=1,
                             eval_resize=args.crop_size, filter_valid=True)
    print('val images (after FewShot-equivalent validity filter): %d' % len(valset))
    valloader = DataLoader(valset, batch_size=1, shuffle=False,
                           pin_memory=True, num_workers=args.num_workers,
                           drop_last=False)

    torch.backends.cudnn.benchmark = False
    set_seed(args.seed)
    model = build(args.baseline).to(device)
    print('Params: %.2fM' % count_params(model))

    criterion = CrossEntropyLoss(ignore_index=255)
    optimizer = SGD([p for p in model.parameters() if p.requires_grad],
                    lr=args.lr, momentum=0.9, weight_decay=5e-4)

    total_iters = args.episode
    lr_decay_iters = {total_iters // 3, total_iters * 2 // 3}
    iters = 0
    t0 = time.time()
    skipped = 0

    for epoch in range(args.episode // args.snapshot):
        print('\n==> Period %i, lr = %.5f' % (epoch, optimizer.param_groups[0]['lr']))
        model.train()
        total_loss = 0.0
        period_iters = 0
        for img, mask, _ in tqdm(trainloader):
            img, mask = img.to(device), mask.to(device)
            optimizer.zero_grad()
            loss = criterion(model(img), mask)
            lv = loss.item()
            if math.isnan(lv) or math.isinf(lv):
                skipped += 1
                print('NaN/Inf detected, skip this batch')
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += lv
            period_iters += 1
            iters += 1
            if iters in lr_decay_iters:
                optimizer.param_groups[0]['lr'] /= 10.0

        print('Period %i mean loss %.3f | elapsed %.1f min | NaN skipped %d'
              % (epoch, total_loss / max(1, period_iters),
                 (time.time() - t0) / 60.0, skipped))

        torch.save({'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'iters': iters, 'args': vars(args)},
                   os.path.join(save_path, '_resume_latest.pth'))

    torch.save(model.state_dict(),
               os.path.join(save_path, '%s_final.pth' % args.baseline))

    if not args.skip_eval:
        print('\nEvaluating on 5 seeds.....')
        scores = []
        for seed in range(5):
            set_seed(args.seed + seed)
            scores.append(evaluate(model, valloader, device))
            print('Run %i mIoU: %.2f' % (seed + 1, scores[-1]))
        mean = sum(scores) / len(scores)
        print('\nAveraged mIOU on 5 seeds: %.2f' % mean)

        weight_name = '%s_final.pth' % args.baseline
        provenance = {
            'baseline': args.baseline,
            'dataset': args.dataset,
            'seed': args.seed,
            'scores': scores,
            'mean': mean,
            'weight': os.path.join(save_path, weight_name),
            'git': save_training_config(args, save_path)['git'],
            'command': ' '.join(sys.argv),
            'protocol': dict(crop=args.crop_size, updates=args.episode,
                             batch_size=args.batch_size, lr=args.lr,
                             loss='CE(ignore_index=255)', optimizer='SGD(m=0.9,wd=5e-4)',
                             split='full training split, no small-object filter',
                             eval_ids='identical to FewShot(mode=val) after _filter_ids'),
            'note': 'fully-supervised model: eval is deterministic, '
                    'the 5 seeds only re-seed an empty random path',
        }
        with open(os.path.join(save_path, 'eval_5seed.json'), 'w') as f:
            json.dump(provenance, f, indent=2, ensure_ascii=False)
        # Per-seed files so the baseline data uses the same layout as the
        # ablation grid (results/<DS>/<tag>/seed0/seed{N}.json).
        for seed, miou in enumerate(scores):
            one = dict(provenance)
            one.update(mean_miou=miou, eval_seed=seed, scores=None)
            with open(os.path.join(save_path, 'seed%d.json' % seed), 'w') as f:
                json.dump(one, f, indent=2, ensure_ascii=False)

    rp = os.path.join(save_path, '_resume_latest.pth')
    if os.path.exists(rp):
        os.remove(rp)
    print('\nTotal wall time: %.1f min' % ((time.time() - t0) / 60.0))


if __name__ == '__main__':
    main()
