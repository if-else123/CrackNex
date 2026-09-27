from dataset.fewshot import FewShot
from model.CrackNex_ablation import CrackNex
from model.CrackNex_ia_pfm import CrackNex_IA_PFM
from util.utils import count_params, set_seed, calc_crack_pixel_weight, mIOU

import argparse
from copy import deepcopy
import json
import math
import os
import sys
import time
import torch
from torch.cuda.amp import GradScaler, autocast
from torch.nn import CrossEntropyLoss, DataParallel
from torch.optim import SGD
from torch.utils.data import DataLoader
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser(description='Ablation Study for CrackNex')
    parser.add_argument('--data-root', type=str, required=True)
    parser.add_argument('--dataset', type=str, default='LCSD',
                        choices=['llCrackSeg9k', 'LCSD', 'DeepCrack', 'CrackForest'])
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--loss', type=str, choices=['CE', 'weightedCE'], default='CE')
    parser.add_argument('--crop-size', type=int, default=400)
    parser.add_argument('--backbone', type=str, choices=['resnet50', 'resnet101'], default='resnet50')
    parser.add_argument('--shot', type=int, default=1)
    parser.add_argument('--episode', type=int, default=600,
                        help='total episodes of training (typical: 600 / 2000 / 6000)')
    parser.add_argument('--snapshot', type=int, default=200,
                        help='save the model after each snapshot episodes')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--n-class', type=int, default=None)
    parser.add_argument('--out-dir', type=str, default=None,
                        help='output directory (default: outdir/ablation/<dataset>/<variant_tag>)')
    parser.add_argument('--num-workers', type=int, default=0,
                        help='DataLoader num_workers (must be consistent across runs for reproducibility)')
    parser.add_argument('--skip-eval', action='store_true', default=False,
                        help='skip per-epoch and final 5-seed evaluation (mIoU measured post-hoc by test.py)')
    parser.add_argument('--fp16', action='store_true', default=False,
                        help='enable fp16 mixed precision (autocast + GradScaler) to fit large models on consumer GPUs')

    # Ablation flags
    parser.add_argument('--no-decomp', action='store_true', help='Disable DecompNet + ref branch')
    parser.add_argument('--no-aspp', action='store_true', help='Disable ASPP module')
    parser.add_argument('--no-pfm', action='store_true', help='Disable PFM (use simple averaging)')
    parser.add_argument('--no-ssp', action='store_true', help='Disable SSP refinement')

    # IA-PFM (variant G): adds a spatial gate conditioned on img_q
    parser.add_argument('--ia-pfm', action='store_true', default=False,
                        help='Use CrackNex_IA_PFM variant with an illumination-adaptive '
                             'gate. Requires --no-decomp and --no-pfm both absent '
                             '(i.e. decomp + pfm both on).')

    args = parser.parse_args()
    return args


def save_training_config(args, out_dir):
    """Write train_config.json next to the weight dir.

    Evaluation (test_ablation.py) reads this sidecar to record crop / episode
    / seed / git hash into summary.json. Without it, summary.json cannot tell
    which training recipe produced the checkpoint.
    """
    import subprocess as _sp
    import hashlib as _hl
    try:
        git = _sp.check_output(['git', 'rev-parse', '--short', 'HEAD'],
                               stderr=_sp.DEVNULL).decode().strip()
    except Exception:
        git = 'unknown'
    cfg = {
        'crop': int(getattr(args, 'crop_size', 400)),
        'episode': int(getattr(args, 'episode', 600)),
        'snapshot': int(getattr(args, 'snapshot', 200)),
        'num_workers': int(getattr(args, 'num_workers', 0)),
        'fp16': bool(getattr(args, 'fp16', False)),
        'seed': int(getattr(args, 'seed', 0)),
        'dataset': getattr(args, 'dataset', ''),
        'shot': int(getattr(args, 'shot', 1)),
        'backbone': getattr(args, 'backbone', 'resnet50'),
        'loss': getattr(args, 'loss', 'CE'),
        'lr': float(getattr(args, 'lr', 0.001)),
        'flags': {
            'no_decomp': bool(getattr(args, 'no_decomp', False)),
            'no_aspp': bool(getattr(args, 'no_aspp', False)),
            'no_pfm': bool(getattr(args, 'no_pfm', False)),
            'no_ssp': bool(getattr(args, 'no_ssp', False)),
            'ia_pfm': bool(getattr(args, 'ia_pfm', False)),
        },
        'git': git,
        'command': ' '.join(sys.argv),
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'train_config.json'), 'w') as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
    return cfg


def evaluate(model, dataloader, args):
    tbar = tqdm(dataloader)
    num_classes = 3
    metric = mIOU(num_classes)
    for i, (img_s_list, hiseq_s_list, mask_s_list, img_q, hiseq_q, mask_q, cls, _, id_q) in enumerate(tbar):
        img_q, hiseq_q, mask_q = img_q.cuda(), hiseq_q.cuda(), mask_q.cuda()
        for k in range(len(img_s_list)):
            img_s_list[k], hiseq_s_list[k], mask_s_list[k] = img_s_list[k].cuda(), hiseq_s_list[k].cuda(), mask_s_list[k].cuda()
        cls = cls[0].item()

        with torch.no_grad():
            if args.fp16:
                with autocast():
                    out_ls = model(img_s_list, hiseq_s_list, mask_s_list, img_q, hiseq_q, mask_q)
            else:
                out_ls = model(img_s_list, hiseq_s_list, mask_s_list, img_q, hiseq_q, mask_q)
            pred = torch.argmax(out_ls[0], dim=1)

        pred[pred == 1] = cls
        mask_q[mask_q == 1] = cls

        metric.add_batch(pred.cpu().numpy(), mask_q.cpu().numpy())
        tbar.set_description("Testing mIOU: %.2f" % (metric.evaluate() * 100.0))

    return metric.evaluate() * 100.0


def main():
    args = parse_args()
    print('\n' + str(args))

    # Build variant tag (canonical order matches ablation_scripts/log_variant_*.txt)
    # Variant A = 'ssp', B = 'decomp_ssp', C = 'decomp_pfm_ssp', D = 'decomp_aspp_pfm_ssp', E = 'decomp_aspp_pfm'
    # Variant G = decomp+aspp+pfm+ssp+ia_pfm -> 'decomp_aspp_pfm_ssp_ia' (D + _ia suffix)
    variant_parts = []
    if not args.no_decomp: variant_parts.append('decomp')
    if not args.no_aspp: variant_parts.append('aspp')
    if not args.no_pfm: variant_parts.append('pfm')
    if not args.no_ssp: variant_parts.append('ssp')
    if args.ia_pfm: variant_parts.append('ia')
    variant_tag = '_'.join(variant_parts) if variant_parts else 'baseline'

    save_path = args.out_dir or ('outdir/ablation/%s/%s' % (args.dataset, variant_tag))
    os.makedirs(save_path, exist_ok=True)
    save_training_config(args, save_path)

    # Infer number of classes
    n_class_map = {'LCSD': 2, 'llCrackSeg9k': 2, 'DeepCrack': 1, 'CrackForest': 1}
    n_class = args.n_class if args.n_class is not None else n_class_map.get(args.dataset, 1)

    val_episodes_map = {'LCSD': 41, 'llCrackSeg9k': 1486, 'DeepCrack': 108, 'CrackForest': 24}
    val_episodes = val_episodes_map.get(args.dataset, 100)

    trainset = FewShot(args.data_root, args.crop_size, 'train', args.shot, args.snapshot, n_class=n_class)
    trainloader = DataLoader(trainset, batch_size=args.batch_size, shuffle=True,
                             pin_memory=True, num_workers=args.num_workers, drop_last=True)
    testset = FewShot(args.data_root, None, 'val', args.shot, val_episodes, n_class=n_class)
    testloader = DataLoader(testset, batch_size=1, shuffle=False,
                            pin_memory=True, num_workers=args.num_workers, drop_last=False)

    # Instantiate the right model class. IA-PFM adds an extra module but
    # keeps all base modules, so DataParallel / state_dict save-load work
    # identically to the ablation model.
    if args.ia_pfm:
        if args.no_pfm or args.no_decomp:
            print('WARNING: --ia-pfm requires both decomp and pfm to be on; '
                  'the IA gate is only defined for the full PFM path. '
                  'Falling back to the base model (ia_gate=None).')
        model = CrackNex_IA_PFM(
            args.backbone,
            use_decomp=not args.no_decomp,
            use_aspp=not args.no_aspp,
            use_pfm=not args.no_pfm,
            use_ssp=not args.no_ssp,
            ia_pfm=args.ia_pfm,
        )
    else:
        model = CrackNex(
            args.backbone,
            use_decomp=not args.no_decomp,
            use_aspp=not args.no_aspp,
            use_pfm=not args.no_pfm,
            use_ssp=not args.no_ssp,
        )
    print('\nParams: %.1fM' % count_params(model))
    print('Ablation variant: %s' % variant_tag)

    for param in model.rgb_layer0.parameters():
        param.requires_grad = False
    for param in model.rgb_layer1.parameters():
        param.requires_grad = False
    if model.ref_layer0 is not None:
        for param in model.ref_layer0.parameters():
            param.requires_grad = False
    if model.ref_layer1 is not None:
        for param in model.ref_layer1.parameters():
            param.requires_grad = False

    for module in model.modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            for param in module.parameters():
                param.requires_grad = False

    if args.loss == 'CE':
        criterion = CrossEntropyLoss(ignore_index=255)
    elif args.loss == 'weightedCE':
        crack_weight = [1, 0.4] * calc_crack_pixel_weight(args.data_root)
        print(f'positive weight: {crack_weight}')
        criterion = CrossEntropyLoss(weight=torch.Tensor([crack_weight]).to('cuda').squeeze(0), ignore_index=255)

    optimizer = SGD([param for param in model.parameters() if param.requires_grad],
                    lr=args.lr, momentum=0.9, weight_decay=5e-4)
    scaler = GradScaler(enabled=args.fp16)

    model = DataParallel(model).cuda()
    best_model = None

    iters = 0
    total_iters = args.episode // args.batch_size
    lr_decay_iters = [total_iters // 3, total_iters * 2 // 3]
    previous_best = 0

    for epoch in range(args.episode // args.snapshot):
        print("\n==> Epoch %i, learning rate = %.5f\t\t\t\t Previous best = %.2f"
              % (epoch, optimizer.param_groups[0]["lr"], previous_best))

        model.train()
        for module in model.modules():
            if isinstance(module, torch.nn.BatchNorm2d):
                module.eval()

        total_loss = 0.0
        tbar = tqdm(trainloader)
        set_seed(args.seed + epoch)

        for i, (img_s_list, hiseq_s_list, mask_s_list, img_q, hiseq_q, mask_q, _, _, _) in enumerate(tbar):
            img_q, hiseq_q, mask_q = img_q.cuda(), hiseq_q.cuda(), mask_q.cuda()
            for k in range(len(img_s_list)):
                img_s_list[k], hiseq_s_list[k], mask_s_list[k] = img_s_list[k].cuda(), hiseq_s_list[k].cuda(), mask_s_list[k].cuda()

            optimizer.zero_grad()

            if args.fp16:
                with autocast():
                    out_ls = model(img_s_list, hiseq_s_list, mask_s_list, img_q, hiseq_q, mask_q)
                    mask_s = torch.cat(mask_s_list, dim=0)
                    loss = criterion(out_ls[0], mask_q) + criterion(out_ls[1], mask_q)
                    if len(out_ls) > 2:
                        loss = loss + criterion(out_ls[2], mask_q)
                    if len(out_ls) > 3:
                        loss = loss + criterion(out_ls[3], mask_s) * 0.2
                    if len(out_ls) > 4:
                        loss = loss + criterion(out_ls[4], mask_s) * 0.2
            else:
                out_ls = model(img_s_list, hiseq_s_list, mask_s_list, img_q, hiseq_q, mask_q)
                mask_s = torch.cat(mask_s_list, dim=0)
                loss = criterion(out_ls[0], mask_q) + criterion(out_ls[1], mask_q)
                if len(out_ls) > 2:
                    loss = loss + criterion(out_ls[2], mask_q)
                if len(out_ls) > 3:
                    loss = loss + criterion(out_ls[3], mask_s) * 0.2
                if len(out_ls) > 4:
                    loss = loss + criterion(out_ls[4], mask_s) * 0.2

            loss_val = loss.item()
            if math.isnan(loss_val) or math.isinf(loss_val):
                print('NaN/Inf detected, skip this batch')
                continue

            if args.fp16:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            total_loss += loss_val
            iters += 1
            if iters in lr_decay_iters:
                optimizer.param_groups[0]['lr'] /= 10.0

            tbar.set_description('Loss: %.3f' % (total_loss / (i + 1)))

        if not args.skip_eval:
            model.eval()
            set_seed(args.seed)
            miou = evaluate(model, testloader, args)

            if miou >= previous_best:
                best_model = deepcopy(model)
                previous_best = miou

        # Periodic checkpoint: lets us resume from the last snapshot if killed.
        resume_path = os.path.join(save_path, '_resume_latest.pth')
        if best_model is not None:
            saved_state = best_model.module.state_dict() if hasattr(best_model, 'module') else best_model.state_dict()
        else:
            saved_state = model.module.state_dict() if hasattr(model, 'module') else model.state_dict()
        torch.save({
            'model_state_dict': saved_state,
            'optimizer_state_dict': optimizer.state_dict(),
            'epoch': epoch + 1,
            'previous_best': previous_best,
            'variant_tag': variant_tag,
            'args': vars(args),
        }, resume_path)

    if not args.skip_eval:
        print('\nEvaluating on 5 seeds.....')
        total_miou = 0.0
        for seed in range(5):
            print('\nRun %i:' % (seed + 1))
            set_seed(args.seed + seed)
            miou = evaluate(best_model, testloader, args)
            total_miou += miou

        print('\n' + '*' * 32)
        print('Averaged mIOU on 5 seeds: %.2f' % (total_miou / 5))
        print('*' * 32 + '\n')

        torch.save(best_model.module.state_dict(),
                   os.path.join(save_path, '%s_%ishot_%s_%.2f.pth' % (args.backbone, args.shot, variant_tag, total_miou / 5)))
    else:
        print('\n--skip-eval: saving final weights as %s_%ishot_%s_final.pth' % (args.backbone, args.shot, variant_tag))
        torch.save(model.module.state_dict(),
                   os.path.join(save_path, '%s_%ishot_%s_final.pth' % (args.backbone, args.shot, variant_tag)))

    # Clean up resume checkpoint on successful completion.
    resume_path = os.path.join(save_path, '_resume_latest.pth')
    if os.path.exists(resume_path):
        os.remove(resume_path)


if __name__ == '__main__':
    main()
