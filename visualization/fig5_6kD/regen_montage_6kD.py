# -*- coding: utf-8 -*-
"""按 gen_vis_figures.py 同样的布局重拼 图5-1/5-2，数据源换成 6k D 权重的新可视化。"""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib import rcParams
from PIL import Image

rcParams['font.sans-serif'] = ['SimSun', 'Microsoft YaHei', 'DejaVu Sans']
rcParams['axes.unicode_minus'] = False

BASE = r'C:\Users\DELL\Desktop\sci\.tmp_thesis_check\vis_6kD'
OUTDIR = r'C:\Users\DELL\Desktop\sci\06-毕设改稿'


def make_figure(dataset, sample_ids, output_path):
    n = len(sample_ids)
    fig, axes = plt.subplots(n, 3, figsize=(12, 4 * n))
    if n == 1:
        axes = axes.reshape(1, -1)
    col_titles = ['原始图像', 'Ground Truth', '模型预测']
    for i, sid in enumerate(sample_ids):
        paths = [os.path.join(BASE, dataset, sid + s + '.png')
                 for s in ('_original', '_gt', '_pred')]
        for j, (path, title) in enumerate(zip(paths, col_titles)):
            if os.path.exists(path):
                axes[i, j].imshow(mpimg.imread(path))
            else:
                axes[i, j].text(0.5, 0.5, '文件缺失:\n' + os.path.basename(path),
                                ha='center', va='center', fontsize=10, color='red')
            if i == 0:
                axes[i, j].set_title(title, fontsize=20, fontweight='bold')
            axes[i, j].set_xticks([]); axes[i, j].set_yticks([])
            for spine in axes[i, j].spines.values():
                spine.set_visible(True); spine.set_linewidth(1.5)
        axes[i, 0].set_ylabel('样本 %d' % (i + 1), fontsize=16, fontweight='bold',
                              rotation=0, labelpad=50, va='center')
    plt.tight_layout()
    temp = output_path + '.temp.png'
    plt.savefig(temp, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    img = Image.open(temp)
    img.save(output_path, 'PNG', optimize=True)
    os.remove(temp)
    print('Saved: %s (%.2f MB, %dx%d)' % (output_path, os.path.getsize(output_path) / 1e6, img.size[0], img.size[1]))


make_figure('DeepCrack', ['DC_0429', 'DC_0430', 'DC_0431', 'DC_0432'],
            os.path.join(OUTDIR, '图5-1_DeepCrack可视化结果_6kD.png'))
make_figure('CrackForest', ['CF_094', 'CF_095', 'CF_096', 'CF_098'],
            os.path.join(OUTDIR, '图5-2_CrackForest可视化结果_6kD.png'))
print('Done!')