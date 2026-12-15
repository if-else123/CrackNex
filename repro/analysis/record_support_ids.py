#!/usr/bin/env python
"""Record which support images each eval seed actually draws (P0-A side artifact).

Why: test_ablation.py does not log support ids, and the k=1 support is in
general *not* the first support of k=5 (``shot`` changes the number of
``random.choice`` calls, so the random streams diverge). Any pairing claim
needs this evidence; without it the plan defaults to unpaired statistics.

How: replays exactly the sampling path of test_ablation.py for each eval seed
(``set_seed(args.seed + seed)`` then ``FewShot.__getitem__(i)`` for
``i = 0 .. len(dataset)-1``, same order as DataLoader(shuffle=False,
num_workers=0)). Only image loading happens here -- no forward pass -- so this
costs seconds, not a full eval run. The original scripts are imported, never
modified.

Output: paper2/results/p0/{dataset}/H_shot1/k{k}_support_ids.json
"""
import argparse
import json
import os
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, REPO)

from dataset.fewshot import FewShot          # noqa: E402
from util.utils import set_seed              # noqa: E402

N_CLASS_MAP = {'LCSD': 2, 'llCrackSeg9k': 2, 'DeepCrack': 1,
               'CrackForest': 1, 'CHCrack5K': 1}
VAL_EPISODES_MAP = {'LCSD': 41, 'llCrackSeg9k': 1486, 'DeepCrack': 108,
                    'CrackForest': 24, 'CHCrack5K': 501}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', required=True)
    ap.add_argument('--dataset', required=True,
                    choices=list(N_CLASS_MAP))
    ap.add_argument('--shot', type=int, required=True)
    ap.add_argument('--seed', type=int, default=0, help='base seed, same as test_ablation.py')
    ap.add_argument('--eval-resize', type=int, default=256)
    ap.add_argument('--savepath', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    n_class = N_CLASS_MAP[args.dataset]
    episodes = VAL_EPISODES_MAP[args.dataset]

    per_seed = []
    for seed in range(5):
        set_seed(args.seed + seed)
        ds = FewShot(args.data_root, None, 'val', args.shot, episodes,
                     n_class=n_class, eval_resize=args.eval_resize)
        records = []
        for i in range(len(ds)):
            out = ds[i]
            id_s = list(out[7])
            id_q = out[8]
            records.append({'i': i, 'query': id_q, 'supports': id_s})
        per_seed.append({'seed': seed, 'n_queries': len(records), 'episodes': records})
        print('[seed %d] %d queries, first supports: %s'
              % (seed, len(records), records[0]['supports'] if records else []))

    # Does the k=1 draw appear as the first support of the k>1 draw for the
    # same (seed, query)? Only recorded when the companion k=1 file exists.
    k1_path = os.path.join(os.path.dirname(args.savepath), 'k1_support_ids.json')
    nesting = None
    if args.shot != 1 and os.path.exists(k1_path):
        with open(k1_path) as f:
            k1 = json.load(f)
        same_count = 0
        total = 0
        for s_here, s_k1 in zip(per_seed, k1['per_seed']):
            q_here = {r['query']: r['supports'] for r in s_here['episodes']}
            for r in s_k1['episodes']:
                if r['query'] in q_here:
                    total += 1
                    if q_here[r['query']][0] == r['supports'][0]:
                        same_count += 1
        nesting = {'queries_compared': total, 'first_support_matches': same_count,
                   'fraction': round(same_count / total, 4) if total else None}

    payload = {
        'dataset': args.dataset,
        'shot': args.shot,
        'base_seed': args.seed,
        'eval_resize': args.eval_resize,
        'data_root': args.data_root,
        'nesting_vs_k1': nesting,
        'per_seed': per_seed,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(payload, f, indent=2)
    print('wrote', args.out)
    if nesting:
        print('nesting vs k=1:', nesting)


if __name__ == '__main__':
    main()
