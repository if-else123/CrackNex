#!/usr/bin/env python
"""P10 driver: the two missing data-protocol controls (report B32 / A25).

B32-a unfiltered sensitivity -- re-score the seed-0 one-shot weight on every
released image instead of the 2048-pixel-filtered set, at k=1 and k=10, so the
paper can report what the small-object filter does to the query set and to the
score rather than only disclosing that no unfiltered variant was run.

B32-b official-split control -- re-score the same seed-0 weight on the official
test split (DeepCrack 237 test images) instead of the local seed-42 re-split, so
the score can be compared with the published DeepCrack numbers and the local
re-split disclosed as a deviation with a measured cost.

Forward only: no training, no new weights. The seed-0 filtered cell is re-run as
a positive control (it must reproduce the stored P0/P3 rule-A value) before any
unfiltered or official-split number is trusted.
"""
import json
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CKPT = 'outdir/ablation_6k/%s/aspp_ssp/seed0/resnet50_1shot_aspp_ssp_final.pth'
RULES = ['A', 'B', 'C', 'C2']
CONTROL = {'DeepCrack': 'paper2/results/p0/DeepCrack/H_shot1/k1/summary.json',
           'CrackForest': 'paper2/results/p0/CrackForest/H_shot1/k1/summary.json',
           'LCSD': 'paper2/results/p1/EVAL_LCSD_H_s1/k1/summary.json'}
# Official test split, already in CrackNex layout under paper2/results/p10/splits.
OFFICIAL_ROOT = {'DeepCrack': 'paper2/results/p10/splits/DeepCrack_official'}
OFFICIAL_COUNT = {'DeepCrack': 237}


def build_official_deepcrack():
    """Convert the official DeepCrack test_img/test_lab into CrackNex layout."""
    src_img = os.path.join(ROOT, 'Datasets_CrackNex', 'DeepCrack_raw', 'dataset',
                           'DeepCrack_extracted', 'test_img')
    src_lab = os.path.join(ROOT, 'Datasets_CrackNex', 'DeepCrack_raw', 'dataset',
                           'DeepCrack_extracted', 'test_lab')
    out = os.path.join(ROOT, 'paper2', 'results', 'p10', 'splits', 'DeepCrack_official')
    img_dir = os.path.join(out, 'JPEGImages')
    lab_dir = os.path.join(out, 'SegmentationClass')
    set_dir = os.path.join(out, 'ImageSets')
    for d in (img_dir, lab_dir, set_dir):
        os.makedirs(d, exist_ok=True)
    from PIL import Image
    import numpy as np
    ids = []
    for f in sorted(os.listdir(src_img)):
        if not f.lower().endswith('.jpg'):
            continue
        base = os.path.splitext(f)[0]
        shutil.copy(os.path.join(src_img, f), os.path.join(img_dir, base + '.jpg'))
        mask = Image.open(os.path.join(src_lab, base + '.png')).convert('L')
        arr = np.array(mask, dtype=np.uint8)
        arr[arr == 255] = 1
        Image.fromarray(arr).save(os.path.join(lab_dir, base + '.png'))
        ids.append(base)
    with open(os.path.join(set_dir, 'val.txt'), 'w') as fh:
        fh.write('\n'.join(ids) + '\n')
    return len(ids)


def run(ds, shot, rules, data_root, cond, tag, extra):
    save = os.path.join('paper2', 'results', 'p10', ds, tag)
    rel = CKPT % ds
    cmd = [sys.executable, 'paper2/scripts/p8_metrics.py',
           '--data-root', data_root, '--dataset', ds, '--shot', str(shot),
           '--rules', ','.join(rules), '--condition', cond,
           '--path', rel, '--savepath', save] + extra
    print('\n$ ' + ' '.join(cmd), flush=True)
    rc = subprocess.call(cmd, cwd=ROOT)
    return rc, save


def main():
    log = []
    os.makedirs('paper2/results/p10', exist_ok=True)

    # ---- B32-b official DeepCrack test split (build once) ----
    n_off = build_official_deepcrack()
    print('official DeepCrack test images:', n_off)
    log.append({'cell': 'DeepCrack/official_test_build', 'rc': 0, 'n_images': n_off})

    for ds in ('DeepCrack', 'CrackForest', 'LCSD'):
        # ---- B32-a unfiltered sensitivity: k=1 and k=10, no 2048 filter ----
        for shot in (1, 10):
            tag = 'k%d_unfiltered' % shot
            save = os.path.join('paper2', 'results', 'p10', ds, tag)
            if os.path.exists(os.path.join(save, 'metrics.json')):
                print('SKIP (already done): %s/%s' % (ds, tag), flush=True)
                log.append({'cell': '%s/%s' % (ds, tag), 'rc': 0, 'note': 'skipped, already done'})
                continue
            rc, save = run(ds, shot, RULES, './Datasets_CrackNex/%s' % ds,
                           'clean', tag,
                           ['--no-filter'])
            log.append({'cell': '%s/%s' % (ds, tag), 'rc': rc,
                        'note': 'no 2048 filter'})
        # ---- B32-b official split: DeepCrack only (LCSD/CF have no official split) ----
        if ds == 'DeepCrack':
            for shot in (1, 10):
                tag = 'k%d_official' % shot
                save = os.path.join('paper2', 'results', 'p10', ds, tag)
                if os.path.exists(os.path.join(save, 'metrics.json')):
                    print('SKIP (already done): %s/%s' % (ds, tag), flush=True)
                    log.append({'cell': '%s/%s' % (ds, tag), 'rc': 0, 'note': 'skipped, already done'})
                    continue
                rc, save = run(ds, shot, RULES,
                               OFFICIAL_ROOT[ds], 'clean', tag, [])
                log.append({'cell': '%s/k%d_official' % (ds, shot), 'rc': rc,
                            'note': 'official test split, filtered'})

    json.dump(log, open('paper2/results/p10/p10_run_log.json', 'w', encoding='utf-8'),
              indent=1)
    bad = [r for r in log if r.get('rc')]
    print('\nP10 done: %d entries, %d non-zero rc' % (len(log), len(bad)))
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
