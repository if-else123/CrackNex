from dataset.fewshot import FewShot
from model.CrackNex_matching import CrackNex
from util.utils import count_params, set_seed

import argparse
import os
import torch
import numpy as np
from torch.nn import DataParallel
from torch.utils.data import DataLoader
from tqdm import tqdm
from PIL import Image


MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def denormalize(tensor):
    result = tensor.cpu().clone()
    for c, (m, s) in enumerate(zip(MEAN, STD)):
        result[c] = result[c] * s + m
    result = torch.clamp(result, 0, 1)
    return (result.numpy() * 255).astype(np.uint8)


def colorize_mask(mask):
    h, w = mask.shape
    color = np.zeros((h, w, 3), dtype=np.uint8)
    color[mask == 1] = [255, 0, 0]
    color[mask == 255] = [128, 128, 128]
    return color


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', type=str, required=True)
    parser.add_argument('--dataset', type=str, required=True)
    parser.add_argument('--backbone', type=str, default='resnet50')
    parser.add_argument('--shot', type=int, default=1)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--n-class', type=int, default=1)
    parser.add_argument('--path', type=str, required=True)
    parser.add_argument('--savepath', type=str, default='./visualization/')
    parser.add_argument('--max-images', type=int, default=20)
    return parser.parse_args()


def main():
    args = parse_args()
    print(args)

    os.makedirs(args.savepath, exist_ok=True)

    val_episodes_map = {
        'LCSD': 41, 'llCrackSeg9k': 1486,
        'DeepCrack': 108, 'CrackForest': 24, 'CHCrack5K': 501,
    }
    val_episodes = val_episodes_map.get(args.dataset, 100)

    testset = FewShot(args.data_root, None, 'val',
                      args.shot, val_episodes, n_class=args.n_class)
    testloader = DataLoader(testset, batch_size=1, shuffle=False,
                            pin_memory=True, num_workers=0, drop_last=False)

    model = CrackNex(args.backbone)
    checkpoint = torch.load(args.path, weights_only=False)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)

    print('Params: %.1fM' % count_params(model))
    model = DataParallel(model).cuda()
    model.eval()

    set_seed(args.seed)

    count = 0
    tbar = tqdm(testloader)

    for i, (img_s_list, hiseq_s_list, mask_s_list, img_q, hiseq_q, mask_q, cls, _, id_q) in enumerate(tbar):
        if count >= args.max_images:
            break

        img_q_cuda = img_q.cuda()
        hiseq_q_cuda = hiseq_q.cuda()
        mask_q_cuda = mask_q.cuda()
        for k in range(len(img_s_list)):
            img_s_list[k] = img_s_list[k].cuda()
            hiseq_s_list[k] = hiseq_s_list[k].cuda()
            mask_s_list[k] = mask_s_list[k].cuda()

        cls_val = cls[0].item()

        with torch.no_grad():
            out_ls = model(img_s_list, hiseq_s_list, mask_s_list,
                           img_q_cuda, hiseq_q_cuda, mask_q_cuda)
        pred = torch.argmax(out_ls[0], dim=1)
        pred[pred == 1] = cls_val

        pred_mask = pred.squeeze(0).cpu().numpy()
        gt_mask = mask_q.squeeze(0).cpu().numpy()
        gt_mask[gt_mask == cls_val] = 1
        gt_mask[gt_mask == 255] = 255

        img_rgb = denormalize(img_q.squeeze(0))
        img_rgb = np.transpose(img_rgb, (1, 2, 0))

        pred_color = colorize_mask(pred_mask)
        gt_color = colorize_mask(gt_mask)

        h, w = img_rgb.shape[:2]
        combined = np.zeros((h, w * 3 + 20, 3), dtype=np.uint8)
        combined[:, :, :] = 255
        combined[:h, :w] = img_rgb
        combined[:h, w + 5: w * 2 + 5] = gt_color
        combined[:h, w * 2 + 10: w * 3 + 10] = pred_color

        name = id_q[0]
        Image.fromarray(img_rgb).save(os.path.join(args.savepath, f'{name}_original.png'))
        Image.fromarray(gt_color).save(os.path.join(args.savepath, f'{name}_gt.png'))
        Image.fromarray(pred_color).save(os.path.join(args.savepath, f'{name}_pred.png'))
        Image.fromarray(combined).save(os.path.join(args.savepath, f'{name}_combined.png'))

        count += 1
        tbar.set_description(f'Saved {count}/{args.max_images}')

    print(f'\nDone! {count} images saved to {args.savepath}')


if __name__ == '__main__':
    main()
