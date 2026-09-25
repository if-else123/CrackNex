from dataset.fewshot import FewShot
from model.CrackNex_matching import CrackNex
from util.utils import count_params, set_seed, calc_crack_pixel_weight, mIOU

import argparse
from copy import deepcopy
import math
import os
import time
import torch
from torch.cuda.amp import GradScaler, autocast
from torch.nn import CrossEntropyLoss, DataParallel
from torch.optim import SGD
from torch.utils.data import DataLoader
from tqdm import tqdm

def parse_args():
    parser = argparse.ArgumentParser(description='Mining Latent Classes for Few-shot Segmentation')
    # basic arguments
    parser.add_argument('--data-root',
                        type=str,
                        required=True,
                        help='root path of training dataset')
    parser.add_argument('--dataset',
                        type=str,
                        default='LCSD',
                        choices=['llCrackSeg9k', 'LCSD'],
                        help='training dataset')
    parser.add_argument('--batch-size',
                        type=int,
                        default=1,
                        help='batch size of training')
    parser.add_argument('--lr',
                        type=float,
                        default=0.001,
                        help='learning rate')
    parser.add_argument('--loss',
                        type=str,
                        choices=['CE', 'weightedCE'],
                        default='CE',
                        help='loss function')
    parser.add_argument('--crop-size',
                        type=int,
                        default=400,
                        help='cropping size of training samples')
    parser.add_argument('--backbone',
                        type=str,
                        choices=['resnet50', 'resnet101'],
                        default='resnet50',
                        help='backbone of semantic segmentation model')
    parser.add_argument('--n-class',
                        type=int,
                        default=None,
                        help='number of classes (default inferred from dataset)')

    # few-shot training arguments
    parser.add_argument('--shot',
                        type=int,
                        default=1,
                        help='number of support pairs')
    parser.add_argument('--episode',
                        type=int,
                        default=6000,
                        help='total episodes of training (typical: 600 / 2000 / 6000)')
    parser.add_argument('--snapshot',
                        type=int,
                        default=200,
                        choices=[200, 1200, 2000],
                        help='save the model after each snapshot episodes')
    parser.add_argument('--seed',
                        type=int,
                        default=0,
                        help='random seed to generate testing samples')
    parser.add_argument('--resume',
                        type=str,
                        default=None,
                        help='path to checkpoint to resume from')
    parser.add_argument('--skip-eval',
                        action='store_true',
                        default=False,
                        help='skip per-epoch and final 5-seed evaluation (mIoU measured post-hoc by test.py)')
    parser.add_argument('--out-dir',
                        type=str,
                        default=None,
                        help='output directory (default: outdir/models/<dataset>)')
    parser.add_argument('--num-workers',
                        type=int,
                        default=0,
                        help='DataLoader num_workers (must be consistent across runs for reproducibility)')

    args = parser.parse_args()
    return args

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

    save_path = args.out_dir or 'outdir/models/%s' % (args.dataset)
    os.makedirs(save_path, exist_ok=True)

    n_class_map = {'LCSD': 2, 'llCrackSeg9k': 2, 'DeepCrack': 1, 'CrackForest': 1}
    n_class = args.n_class if args.n_class is not None else n_class_map.get(args.dataset, 1)

    trainset = FewShot(args.data_root, args.crop_size,
                       'train', args.shot, args.snapshot, n_class=n_class)
    trainloader = DataLoader(trainset, batch_size=args.batch_size, shuffle=True,
                             pin_memory=True, num_workers=args.num_workers, drop_last=True)
    testset = FewShot(args.data_root, None, 'val',
                    args.shot, 41 if args.dataset == 'LCSD' else 1486, n_class=n_class)
    testloader = DataLoader(testset, batch_size=1, shuffle=False,
                            pin_memory=True, num_workers=args.num_workers, drop_last=False)

    model = CrackNex(args.backbone)
    print('\nParams: %.1fM' % count_params(model))

    for param in model.rgb_layer0.parameters():
        param.requires_grad = False
    for param in model.rgb_layer1.parameters():
        param.requires_grad = False
    for param in model.ref_layer0.parameters():
        param.requires_grad = False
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

    scaler = GradScaler()

    model = DataParallel(model).cuda()

    resume_path = args.resume or os.path.join(save_path, '%s_%ishot_resume_latest.pth' % (args.backbone, args.shot))
    start_epoch = 0
    previous_best = 0
    iters = 0
    best_model_state = None
    no_improve_count = 0
    early_stop_patience = 5

    if os.path.exists(resume_path):
        print('Resuming from checkpoint: %s' % resume_path)
        ckpt = torch.load(resume_path, weights_only=False)
        model.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        start_epoch = ckpt['epoch'] + 1
        iters = ckpt['iters']
        previous_best = ckpt['previous_best']
        best_model_state = ckpt['best_model_state']
        print('Resumed at epoch %d, previous best = %.2f' % (start_epoch, previous_best))

    total_iters = args.episode // args.batch_size
    lr_decay_iters = [total_iters // 3, total_iters * 2 // 3]
    num_epochs = args.episode // args.snapshot

    # each snapshot is considered as an epoch
    for epoch in range(start_epoch, num_epochs):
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

            with autocast():
                out_ls = model(img_s_list, hiseq_s_list, mask_s_list, img_q, hiseq_q, mask_q)
                mask_s = torch.cat(mask_s_list, dim=0)

                loss = criterion(out_ls[0], mask_q) + criterion(out_ls[1], mask_q) + criterion(out_ls[2], mask_q) + criterion(out_ls[3], mask_s) * 0.2

            loss_val = loss.item()
            if math.isnan(loss_val) or math.isinf(loss_val):
                print('NaN/Inf detected, skip this batch')
                optimizer.zero_grad()
                continue

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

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
                best_model_state = deepcopy(model.module.state_dict())
                previous_best = miou
                no_improve_count = 0
            else:
                no_improve_count += 1
                print('No improvement for %d epochs (patience=%d)' % (no_improve_count, early_stop_patience))

        torch.save({
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'epoch': epoch,
            'iters': iters,
            'previous_best': previous_best,
            'best_model_state': best_model_state,
            'args': vars(args),
        }, resume_path)
        print('Checkpoint saved: %s' % resume_path)

    if not args.skip_eval:
        print('\nLoading best model for final evaluation...')
        model.module.load_state_dict(best_model_state)

        print('\nEvaluating on 5 seeds.....')
        total_miou = 0.0
        for seed in range(5):
            print('\nRun %i:' % (seed + 1))
            set_seed(args.seed + seed)

            miou = evaluate(model, testloader, args)
            total_miou += miou

        print('\n' + '*' * 32)
        print('Averaged mIOU on 5 seeds: %.2f' % (total_miou / 5))
        print('*' * 32 + '\n')

        torch.save(model.module.state_dict(),
                   os.path.join(save_path, '%s_%ishot_%.2f.pth' % (args.backbone, args.shot, total_miou / 5)))
    else:
        print('\n--skip-eval: saving final weights as %s_%ishot_final.pth' % (args.backbone, args.shot))
        torch.save(model.module.state_dict(),
                   os.path.join(save_path, '%s_%ishot_final.pth' % (args.backbone, args.shot)))

    # On clean exit, remove resume file so the next run starts fresh.
    # Resume semantics are now "crashed mid-run only".
    if os.path.exists(resume_path) and os.path.abspath(resume_path) != os.path.abspath(args.resume or ''):
        try:
            os.remove(resume_path)
            print('Removed resume file after clean exit: %s' % resume_path)
        except Exception as e:
            print('Warning: could not remove resume file %s (%s)' % (resume_path, e))


if __name__ == '__main__':
    main()
