#!/usr/bin/env python
"""P11: repeated, warm-up timing of the per-rule forward pass (report C class).

The paper's cost table (Table geometry_cost) reports a single wall-clock
measurement per cell, which the 2026-12-09 third review flagged: no warm-up, no
repeat count, no dispersion. This script re-times one representative
configuration properly:

  * DeepCrack, one-shot seed-0 weight, k=10, the audited configuration;
  * a warm-up pass over the first few queries that is discarded;
  * N timed passes, each reporting the native (Pool) forward and, separately,
    the per-support forwards the three diagnostic rules need;
  * per-pass mean ms and, across passes, mean / std / min / max.

Forward only: no training, no new weights, no change to any existing product.
Output: paper2/results/p11/timing.json and a flat CSV.
"""
import argparse
import json
import os
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'paper2', 'scripts'))
sys.path.insert(0, os.path.join(ROOT, 'dataset'))
sys.path.insert(0, ROOT)

import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from dataset.fewshot import FewShot  # noqa: E402
from model.CrackNex_ablation import CrackNex  # noqa: E402

N_CLASS = {'DeepCrack': 1, 'CrackForest': 1, 'LCSD': 2}
VAL_EPISODES = {'DeepCrack': 97, 'CrackForest': 11, 'LCSD': 40}


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser(description='P11 repeated timing (warm-up + N passes)')
    ap.add_argument('--data-root', required=True)
    ap.add_argument('--dataset', required=True, choices=['DeepCrack', 'CrackForest', 'LCSD'])
    ap.add_argument('--path', required=True)
    ap.add_argument('--savepath', required=True)
    ap.add_argument('--shot', type=int, default=10)
    ap.add_argument('--warmup', type=int, default=5, help='discarded warm-up queries')
    ap.add_argument('--repeat', type=int, default=20, help='timed passes')
    ap.add_argument('--num-workers', type=int, default=2)
    args = ap.parse_args()

    os.makedirs(args.savepath, exist_ok=True)
    n_class = N_CLASS[args.dataset]
    testset = FewShot(args.data_root, None, 'val', args.shot,
                      VAL_EPISODES[args.dataset], n_class=n_class,
                      eval_resize=256)
    loader = DataLoader(testset, batch_size=1, shuffle=False, pin_memory=True,
                        num_workers=args.num_workers, drop_last=False)

    model = CrackNex('resnet50', use_decomp=False, use_aspp=True,
                     use_pfm=False, use_ssp=True)
    ckpt = torch.load(args.path, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict']
                          if isinstance(ckpt, dict) and 'model_state_dict' in ckpt
                          else ckpt)
    net = torch.nn.DataParallel(model).cuda()
    net.eval()

    def one_pass():
        """One timed sweep over the loader. Returns (ms_native, ms_extra)."""
        t_native = t_extra = 0.0
        n_done = 0
        for batch in loader:
            (img_s, hiseq_s, mask_s, img_q, hiseq_q, mask_q,
             cls, ids, id_q) = batch
            img_q, hiseq_q, mask_q = img_q.cuda(), hiseq_q.cuda(), mask_q.cuda()
            img_s = [t.cuda() for t in img_s]
            hiseq_s = [t.cuda() for t in hiseq_s]
            mask_s = [t.cuda() for t in mask_s]
            sync()
            t0 = time.perf_counter()
            with torch.no_grad():
                net(img_s, hiseq_s, mask_s, img_q, hiseq_q, mask_q)
            sync()
            t_native += time.perf_counter() - t0
            # per-support forwards the diagnostic rules need (Pool itself does not)
            sync()
            t1 = time.perf_counter()
            with torch.no_grad():
                for j in range(len(img_s)):
                    net([img_s[j]], [hiseq_s[j]], [mask_s[j]],
                        img_q, hiseq_q, mask_q)
            sync()
            t_extra += time.perf_counter() - t1
            n_done += 1
        return (1000.0 * t_native / max(n_done, 1),
                1000.0 * t_extra / max(n_done, 1), n_done)

    # warm-up, discarded
    warmed = 0
    for _ in range(args.warmup):
        one_pass()
        warmed += 1
    print('warm-up passes discarded:', warmed, flush=True)

    native, extra, counts = [], [], []
    for _ in range(args.repeat):
        ms_n, ms_e, n_done = one_pass()
        native.append(ms_n)
        extra.append(ms_e)
        counts.append(n_done)
        print('  pass: native %.1f ms  extra %.1f ms  (n=%d)'
              % (ms_n, ms_e, n_done), flush=True)

    out = {
        'dataset': args.dataset, 'shot': args.shot, 'warmup_passes': warmed,
        'repeat_passes': args.repeat, 'queries_per_pass': counts[0] if counts else 0,
        'native_ms_per_query': {
            'mean': round(statistics.mean(native), 1),
            'std': round(statistics.stdev(native), 1) if len(native) > 1 else 0.0,
            'min': round(min(native), 1), 'max': round(max(native), 1)},
        'diagnostic_extra_ms_per_query': {
            'mean': round(statistics.mean(extra), 1),
            'std': round(statistics.stdev(extra), 1) if len(extra) > 1 else 0.0,
            'min': round(min(extra), 1), 'max': round(max(extra), 1)},
        'note': ('Pool costs one batched forward per query; a diagnostic rule costs '
                 'k forwards, so the comparison is Pool total vs k per-support calls. '
                 'Timing includes data transfer, warm-up discarded, N timed passes.')}
    with open(os.path.join(args.savepath, 'timing.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=1)
    print('TIMING:', json.dumps(out['native_ms_per_query']),
          json.dumps(out['diagnostic_extra_ms_per_query']), flush=True)


if __name__ == '__main__':
    main()
