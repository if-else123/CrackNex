#!/usr/bin/env python
"""Clean k=5 baseline per training seed, for the heavy-erosion comparison.

CI evaluation 2026-12-14, problem 16: Table 8 prints heavy erosion at k=5 but
no clean cell at the same k and the same sampling, so the "heavy erosion moves
the score" direction is read against a different sampling. Seed 0's clean k=5
already exists at paper2/results/p3/<ds>/k5/clean (it is what the mask tables
pair against); this fills the two missing training seeds, Pool only, so the
heavy-erosion arm gains a same-sampling baseline on all three seeds.

Forward only. Reuses p8_metrics.py, the same engine p9_seeds.py drives, so the
cells land in the p9 layout and reproduce the stored seed-0 clean k=5 as a
positive control before any seed-1/2 number is trusted.
"""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATASETS = ('DeepCrack', 'CrackForest', 'LCSD')
CKPT = {
    0: 'outdir/ablation_6k/%s/aspp_ssp/seed0/resnet50_1shot_aspp_ssp_final.pth',
    1: 'paper2/outdir/p1/%s/SV_%s_H_s1_seed1/resnet50_1shot_aspp_ssp_final.pth',
    2: 'paper2/outdir/p1/%s/SV_%s_H_s1_seed2/resnet50_1shot_aspp_ssp_final.pth',
}
TOL = 0.011


def main():
    log = []
    for ds in DATASETS:
        for seed in (0, 1, 2):
            rel = CKPT[seed] % ds if seed == 0 else CKPT[seed] % (ds, ds)
            abspath = os.path.join(ROOT, rel)
            if not os.path.exists(abspath):
                print('MISSING weight, skip:', rel)
                log.append({'cell': '%s/k5_clean_seed%d' % (ds, seed), 'rc': -1,
                            'error': 'weight missing'})
                continue
            tag = 'k5_clean_seed%d' % seed
            save = os.path.join('paper2', 'results', 'p9', ds, tag)
            if os.path.exists(os.path.join(ROOT, save, 'metrics.json')):
                print('exists, skip:', tag)
                log.append({'cell': '%s/%s' % (ds, tag), 'rc': 0, 'note': 'exists'})
                continue
            cmd = [sys.executable, 'paper2/scripts/p8_metrics.py',
                   '--data-root', './Datasets_CrackNex/%s' % ds,
                   '--dataset', ds, '--shot', '5',
                   '--rules', 'A', '--condition', 'clean',
                   '--path', rel, '--savepath', save, '--tol', str(TOL),
                   '--num-workers', '0']
            print('\n$ ' + ' '.join(cmd), flush=True)
            rc = subprocess.call(cmd, cwd=ROOT)
            row = {'cell': '%s/%s' % (ds, tag), 'rc': rc, 'note': 'clean k5 baseline'}
            mf = os.path.join(ROOT, save, 'metrics.json')
            if os.path.exists(mf):
                d = json.load(open(mf, encoding='utf-8'))
                row.update(nq=d['n_queries'], agg=d['aggregate_miou_pct'])
            log.append(row)
    json.dump(log, open(os.path.join(ROOT, 'paper2/results/p9/p9_clean_k5_log.json'),
                        'w', encoding='utf-8'), indent=1)
    bad = [r for r in log if r.get('rc')]
    print('\nclean-k5 done: %d cells, %d non-zero rc' % (len(log), len(bad)))
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
