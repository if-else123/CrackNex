#!/usr/bin/env python
"""P8 driver: run every per-query geometry cell, mirroring the P5 cell list.

Cells 1-16 reproduce the P5 ledger set one for one (same directory tags) so each new
metrics file can be cross-checked against an already-verified per-query record.
Cells 17-19 add k=5, the budget the fusion-rule table uses most often, so the
per-rule cost statement is not limited to the two endpoints; those three have the
stored P3 k=5 rule-A value as control 1 and no P5 ledger.
"""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
R = os.path.join(ROOT, 'paper2', 'results')
CKPT = 'outdir/ablation_6k/%s/aspp_ssp/seed0/resnet50_1shot_aspp_ssp_final.pth'
K1_CONTROL = {'DeepCrack': 'paper2/results/p0/DeepCrack/H_shot1/k1/summary.json',
              'CrackForest': 'paper2/results/p0/CrackForest/H_shot1/k1/summary.json',
              'LCSD': 'paper2/results/p1/EVAL_LCSD_H_s1/k1/summary.json'}

CELLS = []
for ds in ('CrackForest', 'DeepCrack', 'LCSD'):
    if ds == 'CrackForest':
        CELLS.append((ds, 1, 'clean', ['A'], K1_CONTROL[ds], 'k1'))
    else:
        CELLS.append((ds, 1, 'clean', ['A'], K1_CONTROL[ds], 'k1_clean'))
        for cond in ('erode_heavy', 'dilate_heavy', 'jitter_heavy', 'dropout_heavy'):
            CELLS.append((ds, 1, cond, ['A'],
                          'paper2/results/p2/%s/%s/k1/summary.json' % (ds, cond),
                          'k1_%s' % cond))
    CELLS.append((ds, 5, 'clean', ['A', 'B', 'C', 'C2'],
                  'paper2/results/p3/%s/k5/clean/summary.json' % ds, 'k5'))
    CELLS.append((ds, 10, 'clean', ['A', 'B', 'C', 'C2'],
                  'paper2/results/p3/%s/k10/clean/summary.json' % ds, 'k10'))


def main():
    log = []
    for ds, shot, cond, rules, control, tag in CELLS:
        save = os.path.join('paper2', 'results', 'p8', ds, tag)
        ledger = os.path.join('paper2', 'results', 'p5', ds, tag, 'ledger.json')
        cmd = [sys.executable, 'paper2/scripts/p8_metrics.py',
               '--data-root', './Datasets_CrackNex/%s' % ds,
               '--dataset', ds, '--shot', str(shot),
               '--rules', ','.join(rules),
               '--condition', cond,
               '--path', CKPT % ds,
               '--savepath', save,
               '--control', control,
               '--p5-ledger', ledger if os.path.exists(ledger) else '']
        print('\n$ ' + ' '.join(cmd), flush=True)
        rc = subprocess.call(cmd, cwd=ROOT)
        mf = os.path.join(ROOT, save, 'metrics.json')
        row = {'cell': '%s/%s' % (ds, tag), 'rules': rules, 'rc': rc}
        if os.path.exists(mf):
            d = json.load(open(mf, encoding='utf-8'))
            row.update(nq=d['n_queries'],
                       agg=d['aggregate_miou_pct'],
                       control_abs_diff=d['control']['abs_diff'],
                       control_pass=d['control']['pass'],
                       row_max_diff=d['p5_row_check']['max_abs_diff'],
                       row_pass=d['p5_row_check']['pass'],
                       row_skipped=d['p5_row_check']['skipped'],
                       wall_s=d['env']['wall_s'],
                       peak_gib=d['env']['peak_reserved_gib'],
                       cost=d['cost'],
                       micro=d['crack_class_micro'])
        log.append(row)
        print(json.dumps({k: v for k, v in row.items() if k != 'micro'},
                         ensure_ascii=False), flush=True)
        if rc != 0:
            print('cell failed, stopping the queue', flush=True)
            break
    out = os.path.join(R, 'p8', 'p8_run_log.json')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(log, open(out, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    bad = [r for r in log if r['rc'] != 0]
    print('\ncells run: %d, failures: %d' % (len(log), len(bad)))
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
