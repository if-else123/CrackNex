from dataset.fewshot import FewShot
from model.CrackNex_ablation import CrackNex
from util.utils import count_params, set_seed, mIOU

import argparse
import os
import torch
from torch.nn import DataParallel
from torch.utils.data import DataLoader
from tqdm import tqdm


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
    parser.add_argument('--savepath', type=str, default='./logs/')

    # Ablation flags (must match training)
    parser.add_argument('--no-decomp', action='store_true')
    parser.add_argument('--no-aspp', action='store_true')
    parser.add_argument('--no-pfm', action='store_true')
    parser.add_argument('--no-ssp', action='store_true')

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

    n_class_map = {
        'LCSD': 2, 'llCrackSeg9k': 2,
        'DeepCrack': 1, 'CrackForest': 1, 'CHCrack5K': 1,
    }
    n_class = args.n_class if args.n_class is not None else n_class_map.get(args.dataset, 1)

    val_episodes_map = {
        'LCSD': 41, 'llCrackSeg9k': 1486,
        'DeepCrack': 108, 'CrackForest': 24, 'CHCrack5K': 501,
    }
    val_episodes = val_episodes_map.get(args.dataset, 100)

    testset = FewShot(args.data_root, None, 'val',
                      args.shot, val_episodes, n_class=n_class)
    testloader = DataLoader(testset, batch_size=1, shuffle=False,
                            pin_memory=True, num_workers=4, drop_last=False)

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
    else:
        model_state = checkpoint
    model.load_state_dict(model_state)

    print('\nParams: %.1fM' % count_params(model))

    best_model = DataParallel(model).cuda()

    print('\nEvaluating on 5 seeds.....')
    total_miou = 0.0
    model.eval()
    for seed in range(5):
        print('\nRun %i:' % (seed + 1))
        set_seed(args.seed + seed)
        miou = evaluate(best_model, testloader, args)
        total_miou += miou

    print('\n' + '*' * 32)
    print('Averaged mIOU on 5 seeds: %.2f' % (total_miou / 5))
    print('*' * 32 + '\n')


if __name__ == '__main__':
    main()
