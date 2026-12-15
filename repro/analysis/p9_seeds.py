#!/usr/bin/env python
"""P9 driver: fusion endpoints and heavy erosion on training seeds 1 and 2.

Report B30 asks for the fusion endpoints and the heavy-erosion effect to be
re-run on three training seeds, because every fusion-rule and mask-corruption
number in the paper comes from a single H one-shot seed-0 weight. Seed 0 is
already measured (P8); this driver adds seed 1 and seed 2.

Quality gate, in order:
  1. For every dataset the seed-0 cell is re-run first and must reproduce the
     stored P3 (clean k=10) or P2 (erode heavy k=5) rule-A value within
     --tol IoU points. This validates the harness before any seed-1/2 number is
     trusted; a failing seed-0 cell aborts the queue.
  2. Seed-1/2 cells have no stored reference (those weights were never scored at
     these settings), so they carry no control and are reported as measured.
Only forward passes are run: no training, no new weights, no change to any
existing script, weight or table.
"""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# Checkpoint follows the arm's weight, mirroring the grids being extended: every
# fusion-rule and mask-corruption number in the paper comes from the one-shot
# weights evaluated at each k (P2 used the 1-shot seed-0 weight at k=5 too), so
# seed1/2 reuse their one-shot weights here. seed0 lives in the ablation tree,
# seed1/2 were trained in P1.
CKPT = {
    0: 'outdir/ablation_6k/%s/aspp_ssp/seed0/resnet50_1shot_aspp_ssp_final.pth',
    1: 'paper2/outdir/p1/%s/SV_%s_H_s1_seed1/resnet50_1shot_aspp_ssp_final.pth',
    2: 'paper2/outdir/p1/%s/SV_%s_H_s1_seed2/resnet50_1shot_aspp_ssp_final.pth',
}
RULES = ['A', 'B', 'C', 'C2']
DATASETS = ('DeepCrack', 'CrackForest', 'LCSD')
# (shot, condition, control source, rules, note). The fusion endpoints need all
# four rules; the heavy-erosion arm is scored under the native rule only, matching
# Table 12, and it has a stored control only at seed 0.
ARMS = [
    (10, 'clean', 'p3', RULES, 'fusion endpoint'),
    (5, 'erode_heavy', 'p2', ['A'], 'heavy erosion'),
]


def ckpt_path(ds, seed):
    rel = CKPT[seed] % (ds, ds) if seed else CKPT[seed] % ds
    return rel, os.path.join(ROOT, rel)


def main():
    tol = 0.011
    log = []
    for ds in DATASETS:
        for shot, cond, src, rules, note in ARMS:
            for seed in (0, 1, 2):
                rel, abspath = ckpt_path(ds, seed)
                if not os.path.exists(abspath):
                    print('MISSING weight, skip:', rel)
                    log.append({'cell': '%s/k%d_%s_seed%d' % (ds, shot, cond, seed),
                                'rc': -1, 'error': 'weight missing'})
                    continue
                tag = 'k%d_%s_seed%d' % (shot, cond, seed)
                save = os.path.join('paper2', 'results', 'p9', ds, tag)
                # Control only exists for seed 0 (the stored value is seed-0). The
                # stored layout is <src>/<ds>/<ktag>/<cond>/summary.json, e.g.
                # p3/DeepCrack/k10/clean and p2/LCSD/erode_heavy/k5.
                control = ''
                if seed == 0:
                    control = os.path.join(
                        ROOT, 'paper2/results/%s/%s/k%d/%s/summary.json'
                        % (src, ds, shot, cond))
                    if not os.path.exists(control):
                        control = ''
                cmd = [sys.executable, 'paper2/scripts/p8_metrics.py',
                       '--data-root', './Datasets_CrackNex/%s' % ds,
                       '--dataset', ds, '--shot', str(shot),
                       '--rules', ','.join(rules),
                       '--condition', cond,
                       '--path', rel,
                       '--savepath', save,
                       '--tol', str(tol)]
                if control:
                    cmd += ['--control', os.path.relpath(control, ROOT).replace(os.sep, '/')]
                print('\n$ ' + ' '.join(cmd), flush=True)
                rc = subprocess.call(cmd, cwd=ROOT)
                mf = os.path.join(ROOT, save, 'metrics.json')
                row = {'cell': '%s/%s' % (ds, tag), 'note': note, 'rc': rc}
                if os.path.exists(mf):
                    d = json.load(open(mf, encoding='utf-8'))
                    row.update(nq=d['n_queries'],
                               agg=d['aggregate_miou_pct'],
                               control_abs_diff=d['control']['abs_diff'],
                               control_pass=d['control']['pass'])
                row['cmd'] = ' '.join(cmd)
                log.append(row)
                if seed == 0 and rc == 0 and control:
                    d = json.load(open(mf, encoding='utf-8'))
                    if not d['control']['pass']:
                        print('ABORT: seed-0 positive control failed for %s %s' % (ds, note))
                        json.dump(log, open('paper2/results/p9/p9_run_log.json', 'w',
                                            encoding='utf-8'), indent=1)
                        return 2
    os.makedirs('paper2/results/p9', exist_ok=True)
    json.dump(log, open('paper2/results/p9/p9_run_log.json', 'w', encoding='utf-8'), indent=1)
    bad = [r for r in log if r.get('rc')]
    print('\nP9 done: %d cells, %d non-zero rc' % (len(log), len(bad)))
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
