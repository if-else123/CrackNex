"""Extend one checkpoint's evaluation to more episodes, without touching the evaluator.

test_ablation.py evaluates exactly 5 episodes:
    for seed in range(5): set_seed(args.seed + seed); FewShot(...)
Episode sampling depends only on (dataset, k, eval seed), never on the weights.
So a second invocation with --seed 5 covers a disjoint block of 5 equally valid
episodes, and --seed 10 / 15 continue the sequence. This script runs those
extra blocks and merges the per-episode mIoU into one summary.

Nothing in test_ablation.py is modified, so the first paper's numbers stay
byte-identical.

Layout written per run:
  paper2/results/p1/<run_id>_ep20/k<k>/summary.json   merged, N episodes
  paper2/results/p1/<run_id>_ep20/k<k>/s<block>/...   raw block output
Block 0 is reused from paper2/results/p1/<run_id>/k<k>/summary.json.
"""
import argparse
import json
import os
import subprocess
import sys
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
PY = sys.executable
DATA_ROOTS = {
    'DeepCrack': './Datasets_CrackNex/DeepCrack',
    'CrackForest': './Datasets_CrackNex/CrackForest',
    'LCSD': './Datasets_CrackNex/LCSD',
}


def read_json(p):
    with open(p, encoding='utf-8') as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--run-id', required=True)
    ap.add_argument('--n-class', type=int, required=True)
    ap.add_argument('--ks', default='1,5,10')
    ap.add_argument('--blocks', default='5,10,15')
    ap.add_argument('--eval-resize', type=int, default=256)
    ap.add_argument('--num-workers', type=int, default=0)
    ap.add_argument('--no-decomp', action='store_true')
    ap.add_argument('--no-aspp', action='store_true')
    ap.add_argument('--no-pfm', action='store_true')
    ap.add_argument('--no-ssp', action='store_true')
    ap.add_argument('--ia-pfm', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()

    ks = [int(x) for x in args.ks.split(',') if x]
    blocks = [int(x) for x in args.blocks.split(',') if x]
    flags = [f for f, on in [('--no-decomp', args.no_decomp), ('--no-aspp', args.no_aspp),
                             ('--no-pfm', args.no_pfm), ('--no-ssp', args.no_ssp),
                             ('--ia-pfm', args.ia_pfm)] if on]
    src_dir = os.path.join(REPO, 'paper2', 'results', 'p1', args.run_id)
    out_dir = os.path.join(REPO, 'paper2', 'results', 'p1', args.run_id + '_ep20')
    t_start = time.time()

    for k in ks:
        base_sum = os.path.join(src_dir, 'k%d' % k, 'summary.json')
        if not os.path.exists(base_sum):
            print('[FAIL] missing block-0 summary for k=%d: %s' % (k, base_sum))
            return 2
        merged_path = os.path.join(out_dir, 'k%d' % k, 'summary.json')
        sources = [os.path.relpath(base_sum, REPO).replace('\\', '/')]
        for b in blocks:
            save = os.path.join(out_dir, 'k%d' % k, 's%d' % b)
            if os.path.exists(os.path.join(save, 'summary.json')):
                print('[skip] k=%d block=%d' % (k, b))
            else:
                argv = [PY, '-u', 'test_ablation.py',
                        '--data-root', DATA_ROOTS[args.dataset],
                        '--dataset', args.dataset,
                        '--backbone', 'resnet50',
                        '--shot', str(k),
                        '--seed', str(b),
                        '--n-class', str(args.n_class),
                        '--path', args.ckpt,
                        '--savepath', os.path.relpath(save, REPO),
                        '--eval-resize', str(args.eval_resize),
                        '--num-workers', str(args.num_workers)] + flags
                if args.dry_run:
                    print('[dry]', ' '.join(argv))
                    continue
                print('[eval] k=%d block=%d -> %s' % (k, b, save), flush=True)
                log = os.path.join(REPO, 'paper2', 'logs', 'p1',
                                   '%s_k%d_s%d.eval.log' % (args.run_id, k, b))
                os.makedirs(os.path.dirname(log), exist_ok=True)
                with open(log, 'w') as fh:
                    rc = subprocess.run(argv, cwd=REPO, stdout=fh,
                                        stderr=subprocess.STDOUT).returncode
                if rc != 0 or not os.path.exists(os.path.join(save, 'summary.json')):
                    print('[FAIL] k=%d block=%d rc=%d see %s' % (k, b, rc, log))
                    return 3
            sources.append(os.path.relpath(os.path.join(save, 'summary.json'),
                                           REPO).replace('\\', '/'))
        if args.dry_run:
            continue

        per = []
        meta = read_json(base_sum)
        for path in sources:
            d = read_json(os.path.join(REPO, path))
            per.extend(d['per_seed_miou'])
        mean = sum(per) / len(per)
        var = sum((x - mean) ** 2 for x in per) / len(per)
        merged = {
            'weight': meta.get('weight'),
            'dataset': meta['dataset'],
            'backbone': meta.get('backbone'),
            'shot': meta['shot'],
            'flags': meta.get('flags'),
            'seeds': ['block%d+%d' % (b, i) for b in [0] + blocks for i in range(5)],
            'episode_blocks': [0] + blocks,
            'episodes_per_block': 5,
            'n_episodes': len(per),
            'per_seed_miou': [round(x, 4) for x in per],
            'mean_miou': mean,
            'std_miou': var ** 0.5,
            'eval_resolution': meta.get('eval_resolution'),
            'training_config': meta.get('training_config'),
            'git': meta.get('git'),
            'command': meta.get('command'),
            'extended_by': 'paper2/scripts/extend_eval_episodes.py',
            'source_summaries': sources,
            'note': 'Same evaluator, same checkpoint, disjoint 5-episode blocks '
                    'obtained with --seed 5/10/15. Episode sampling is a function '
                    'of (dataset, k, eval seed) only.',
        }
        os.makedirs(os.path.dirname(merged_path), exist_ok=True)
        with open(merged_path, 'w', encoding='utf-8') as f:
            json.dump(merged, f, indent=2)
        print('[merge] k=%d n=%d mean=%.4f std=%.4f -> %s'
              % (k, len(per), mean, var ** 0.5,
                 os.path.relpath(merged_path, REPO)))
    print('[done] %.1f min' % ((time.time() - t_start) / 60.0))
    return 0


if __name__ == '__main__':
    sys.exit(main())
