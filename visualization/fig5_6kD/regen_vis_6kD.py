# -*- coding: utf-8 -*-
"""用产出表5-1/5-2 数字的 6k 消融 D 权重，重出图5-1/5-2 所需样本的可视化。

口径与 test_ablation.py 的 seed0 评测完全一致：
  - 模型类 model.CrackNex_ablation.CrackNex，四个模块全开（D 变体）
  - n_class=1, shot=1, eval_resize=256（取自 D 的 train_config.json sidecar）
  - set_seed(0)，按 val 顺序逐 episode 前向（保证支持集随机抽样与表格 seed0 同源）
只前向、不训练；不改任何现有脚本；输出到新目录，不覆盖旧 visualization。
"""
import os, sys, json, datetime
import numpy as np
import torch
from torch.nn import DataParallel
from torch.utils.data import DataLoader
from PIL import Image

REPO = r'C:\Users\DELL\Desktop\sci\01-毕设原始材料\项目代码-CrackNex'
sys.path.insert(0, REPO)
os.chdir(REPO)

from dataset.fewshot import FewShot
from model.CrackNex_ablation import CrackNex
from util.utils import set_seed, count_params

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
OUT = r'C:\Users\DELL\Desktop\sci\.tmp_thesis_check\vis_6kD'

TARGETS = {
    'DeepCrack': ['DC_0429', 'DC_0430', 'DC_0431', 'DC_0432'],
    'CrackForest': ['CF_094', 'CF_095', 'CF_096', 'CF_098'],
}
WEIGHTS = {
    'DeepCrack': 'outdir/ablation_6k/DeepCrack/D/seed0/resnet50_1shot_decomp_aspp_pfm_ssp_final.pth',
    'CrackForest': 'outdir/ablation_6k/CrackForest/D/seed0/resnet50_1shot_decomp_aspp_pfm_ssp_final.pth',
}
VAL_EP = {'DeepCrack': 108, 'CrackForest': 24}


def denormalize(t):
    r = t.cpu().clone()
    for c, (m, s) in enumerate(zip(MEAN, STD)):
        r[c] = r[c] * s + m
    r = torch.clamp(r, 0, 1)
    return (r.numpy() * 255).astype(np.uint8)


def colorize_mask(m):
    h, w = m.shape
    c = np.zeros((h, w, 3), dtype=np.uint8)
    c[m == 1] = [255, 0, 0]
    c[m == 255] = [128, 128, 128]
    return c


def crack_iou(pred, gt):
    p = (pred == 1); g = (gt == 1)
    inter = np.logical_and(p, g).sum(); union = np.logical_or(p, g).sum()
    return float(inter / union) if union else float('nan')


log = {'generated': datetime.datetime.now().isoformat(timespec='seconds'),
       'eval_resize': 256, 'seed': 0, 'model': 'CrackNex_ablation D (all modules on)',
       'note': '与 test_ablation.py seed0 同口径；只前向不训练', 'samples': {}}

for ds, targets in TARGETS.items():
    print('\n==== %s ====' % ds, flush=True)
    testset = FewShot('./Datasets_CrackNex/%s' % ds, None, 'val', 1, VAL_EP[ds],
                      n_class=1, eval_resize=256)
    loader = DataLoader(testset, batch_size=1, shuffle=False, pin_memory=True,
                        num_workers=0, drop_last=False)
    model = CrackNex('resnet50', use_decomp=True, use_aspp=True, use_pfm=True, use_ssp=True)
    ck = torch.load(WEIGHTS[ds], map_location='cpu', weights_only=False)
    state = ck['model_state_dict'] if isinstance(ck, dict) and 'model_state_dict' in ck else ck
    model.load_state_dict(state, strict=True)
    print('loaded strict OK | params %.1fM | val ids %d' % (count_params(model), len(testset)), flush=True)
    model = DataParallel(model).cuda()
    model.eval()
    set_seed(0)

    outdir = os.path.join(OUT, ds)
    os.makedirs(outdir, exist_ok=True)
    saved = set()
    log['samples'][ds] = {'weight': WEIGHTS[ds], 'items': {}}

    with torch.no_grad():
        for (img_s_list, hiseq_s_list, mask_s_list, img_q, hiseq_q, mask_q, cls, _, id_q) in loader:
            name = id_q[0]
            img_q_c, hiseq_q_c, mask_q_c = img_q.cuda(), hiseq_q.cuda(), mask_q.cuda()
            for k in range(len(img_s_list)):
                img_s_list[k] = img_s_list[k].cuda()
                hiseq_s_list[k] = hiseq_s_list[k].cuda()
                mask_s_list[k] = mask_s_list[k].cuda()
            cls_val = cls[0].item()
            out_ls = model(img_s_list, hiseq_s_list, mask_s_list, img_q_c, hiseq_q_c, mask_q_c)
            pred = torch.argmax(out_ls[0], dim=1)
            pred[pred == 1] = cls_val

            if name in targets and name not in saved:
                pred_mask = pred.squeeze(0).cpu().numpy()
                gt = mask_q.squeeze(0).cpu().numpy().copy()
                gt[gt == cls_val] = 1
                gt[gt == 255] = 255
                img_rgb = np.transpose(denormalize(img_q.squeeze(0)), (1, 2, 0))
                pred_color = colorize_mask(pred_mask)
                gt_color = colorize_mask(gt)
                h, w = img_rgb.shape[:2]
                combined = np.full((h, w * 3 + 20, 3), 255, dtype=np.uint8)
                combined[:h, :w] = img_rgb
                combined[:h, w + 5: w * 2 + 5] = gt_color
                combined[:h, w * 2 + 10: w * 3 + 10] = pred_color
                Image.fromarray(img_rgb).save(os.path.join(outdir, name + '_original.png'))
                Image.fromarray(gt_color).save(os.path.join(outdir, name + '_gt.png'))
                Image.fromarray(pred_color).save(os.path.join(outdir, name + '_pred.png'))
                Image.fromarray(combined).save(os.path.join(outdir, name + '_combined.png'))
                iou = crack_iou(pred_mask, gt)
                log['samples'][ds]['items'][name] = {'crack_iou': round(iou, 4), 'size': [h, w]}
                saved.add(name)
                print('  saved %s  crack IoU %.4f  (%d/%d)' % (name, iou, len(saved), len(targets)), flush=True)
            if len(saved) == len(targets):
                break
    print('  done %s, %d samples' % (ds, len(saved)), flush=True)

with open(os.path.join(OUT, 'regen_log.json'), 'w', encoding='utf-8') as f:
    json.dump(log, f, ensure_ascii=False, indent=2)
print('\nWrote log ->', os.path.join(OUT, 'regen_log.json'), flush=True)