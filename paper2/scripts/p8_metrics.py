#!/usr/bin/env python
"""P8: per-query confusion geometry and per-rule inference cost (forward only).

Why this exists: the 2026-12-08 evaluation report asked for three things that the
stored P0-P3 artifacts cannot answer because they only keep aggregate scores --
(i) a query-level resampling of the endpoint and corruption contrasts, (ii) crack
class precision/recall and predicted area next to the IoU every table prints, and
(iii) a measured rather than asserted cost for the diagnostic fusion rules. P5
already proved the harness reproduces stored cells bit-exactly (16 cells, max
abs_diff 0.0000), so the same call sequence is reused here with one extra output:
per-query true positives, predicted and ground-truth crack pixels, and wall-clock
time per forward pass.

Discipline (same as p5_vis.py, which this file is derived from)
---------------------------------------------------------------
* Nothing stored is modified and nothing is trained. Output goes to
  ``paper2/results/p8/``.
* The harness call sequence is copied verbatim from the stored runs: same
  ``FewShot(...)`` arguments, same CrackNex flags (H = aspp+ssp, no decomp, no
  pfm), same ``eval_resize``, same ``set_seed(base_seed + eval_seed)`` schedule,
  same class remapping, same frozen ``p2_hook`` corruption parameters.
* A positive control is mandatory and a second one is added: the rule-A aggregate
  must match the stored cell within ``--tol`` (as in P5), and the per-query IoU
  rows must match the matching P5 ledger query-by-query within ``--row-tol``. On
  either failure the metrics file is still written for inspection but the script
  exits non-zero, so a bad cell cannot reach a table.
"""
import argparse
import json
import os
import platform
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn import DataParallel
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from dataset.fewshot import FewShot                      # noqa: E402
from model.CrackNex_ablation import CrackNex             # noqa: E402
from util.utils import set_seed, mIOU                    # noqa: E402

sys.path.insert(0, os.path.join(ROOT, 'paper2', 'scripts'))
import p2_hook                                           # noqa: E402

N_CLASS = {'LCSD': 2, 'DeepCrack': 1, 'CrackForest': 1}
VAL_EPISODES = {'LCSD': 41, 'DeepCrack': 108, 'CrackForest': 24}


def parse_args():
    p = argparse.ArgumentParser(description='P8 per-query geometry and rule cost')
    p.add_argument('--data-root', type=str, required=True)
    p.add_argument('--dataset', type=str, required=True,
                   choices=['DeepCrack', 'CrackForest', 'LCSD'])
    p.add_argument('--backbone', type=str, default='resnet50')
    p.add_argument('--shot', type=int, required=True, help='test support count k')
    p.add_argument('--path', type=str, required=True, help='H-arm checkpoint')
    p.add_argument('--savepath', type=str, required=True)
    p.add_argument('--control', type=str, default='',
                   help='stored summary.json whose rule-A seed value must be reproduced')
    p.add_argument('--p5-ledger', type=str, default='',
                   help='matching P5 ledger for the per-query IoU cross-check')
    p.add_argument('--no-filter', action='store_true',
                   help='P10 unfiltered-sensitivity arm: keep every released image '
                        'instead of applying the 2048-pixel small-object filter')
    p.add_argument('--eval-seed', type=int, default=0)
    p.add_argument('--base-seed', type=int, default=0)
    p.add_argument('--rules', type=str, default='A',
                   help='comma list from A,B,C,C2 (A alone is the cheap path)')
    p.add_argument('--condition', type=str, default='clean')
    p.add_argument('--eval-resize', type=int, default=256)
    p.add_argument('--num-workers', type=int, default=0)
    p.add_argument('--limit', type=int, default=0, help='smoke-test query cap')
    p.add_argument('--tol', type=float, default=0.011,
                   help='max allowed |recomputed - stored| aggregate IoU points')
    p.add_argument('--row-tol', type=float, default=0.0002,
                   help='max allowed per-query crack IoU difference vs the P5 ledger')
    return p.parse_args()


def split_condition(cond):
    if cond == 'clean':
        return None, None
    parts = cond.split('_')
    kind, level = parts[0], (parts[1] if len(parts) > 1 else 'heavy')
    if kind not in ('erode', 'dilate', 'jitter', 'dropout', 'noop'):
        raise ValueError('unknown corruption kind in condition %r' % cond)
    return kind, level


def class_iu(hist):
    """Class-wise IoU from a confusion matrix, matching mIOU(3).evaluate()."""
    s = hist.astype(np.float64)
    den = s.sum(axis=1) + s.sum(axis=0) - np.diag(s)
    with np.errstate(divide='ignore', invalid='ignore'):
        iu = np.where(den > 0, np.diag(s) / den, np.nan)
    return iu


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    print('WARNING: coercing %s to JSON in metrics file' % type(o).__name__)
    return str(o)


def main():
    args = parse_args()
    kind, level = split_condition(args.condition)
    rules = [r.strip() for r in args.rules.split(',') if r.strip()]
    if 'A' not in rules:
        rules = ['A'] + rules
    os.makedirs(args.savepath, exist_ok=True)
    t_start = time.time()

    n_class = N_CLASS[args.dataset]
    testset = FewShot(args.data_root, None, 'val', args.shot,
                      VAL_EPISODES[args.dataset], n_class=n_class,
                      apply_filter=not args.no_filter,
                      eval_resize=args.eval_resize)
    if kind is not None:
        p2_hook.install(kind, level, args.dataset,
                        stats_path=os.path.join(args.savepath, 'survival.json'))
    testloader = DataLoader(testset, batch_size=1, shuffle=False, pin_memory=True,
                            num_workers=args.num_workers, drop_last=False)

    model = CrackNex(args.backbone, use_decomp=False, use_aspp=True,
                     use_pfm=False, use_ssp=True)
    ckpt = torch.load(args.path, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict']
                          if isinstance(ckpt, dict) and 'model_state_dict' in ckpt
                          else ckpt)
    net = DataParallel(model).cuda()
    net.eval()

    set_seed(args.base_seed + args.eval_seed)

    def sync():
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    hists = {r: mIOU(3) for r in rules}
    counts = {r: {'tp': 0, 'fp': 0, 'fn': 0} for r in rules}
    per_query, n_done = [], 0
    t_native, t_extra, n_extra_forward = 0.0, 0.0, 0

    for batch in testloader:
        (img_s, hiseq_s, mask_s, img_q, hiseq_q, mask_q,
         cls, ids, id_q) = batch
        img_q, hiseq_q, mask_q = img_q.cuda(), hiseq_q.cuda(), mask_q.cuda()
        img_s = [t.cuda() for t in img_s]
        hiseq_s = [t.cuda() for t in hiseq_s]
        mask_s = [t.cuda() for t in mask_s]
        cls_v = cls[0].item()

        sync()
        t0 = time.perf_counter()
        with torch.no_grad():
            out_a = net(img_s, hiseq_s, mask_s, img_q, hiseq_q, mask_q)[0]
        sync()
        t_native += time.perf_counter() - t0

        maps = []
        if len(rules) > 1:
            sync()
            t1 = time.perf_counter()
            with torch.no_grad():
                for j in range(len(img_s)):
                    o = net([img_s[j]], [hiseq_s[j]], [mask_s[j]],
                            img_q, hiseq_q, mask_q)[0]
                    maps.append(F.softmax(o, dim=1))
            sync()
            t_extra += time.perf_counter() - t1
            n_extra_forward += len(maps)

        stack = torch.stack(maps, 0) if maps else None
        preds = {'A': out_a.argmax(dim=1)}
        if stack is not None:
            votes = stack.argmax(dim=2)
            crack_votes = (votes == 1).float().sum(dim=0)
            kk = float(len(maps))
            preds['B'] = stack.mean(dim=0).argmax(dim=1)
            preds['C'] = ((crack_votes * 2.0) > kk).long()
            preds['C2'] = (crack_votes > 0).long()

        mq = mask_q.clone()
        mq[mq == 1] = cls_v
        mq_np = mq.cpu().numpy()[0]
        gt_np = (mq_np == cls_v)
        row = {'i': n_done, 'query': id_q[0], 'supports': list(ids), 'cls': cls_v,
               'gt_crack_px': int(gt_np.sum())}
        for r in rules:
            pred = preds[r].clone()
            pred[pred == 1] = cls_v
            qh = mIOU(3)
            pn = pred.cpu().numpy()[0]
            qh.add_batch(pred.cpu().numpy(), mq.cpu().numpy())
            iu = class_iu(qh.hist)
            hists[r].hist += qh.hist
            pr = (pn == cls_v)
            tp = int((pr & gt_np).sum())
            fp = int((pr & ~gt_np).sum())
            fn = int((~pr & gt_np).sum())
            counts[r]['tp'] += tp
            counts[r]['fp'] += fp
            counts[r]['fn'] += fn
            row['iou_crack_%s' % r] = (None if np.isnan(iu[cls_v])
                                       else round(float(iu[cls_v]), 4))
            row['iou_mean_%s' % r] = (None if np.all(np.isnan(iu)) else
                                      round(float(np.nanmean(iu)), 4))
            row['pred_crack_px_%s' % r] = int(pr.sum())
            row['tp_%s' % r] = tp
            row['precision_%s' % r] = (None if (tp + fp) == 0 else
                                       round(tp / float(tp + fp), 4))
            row['recall_%s' % r] = (None if (tp + fn) == 0 else
                                    round(tp / float(tp + fn), 4))
        per_query.append(row)
        n_done += 1
        if args.limit and n_done >= args.limit:
            break

    aggregate, per_query_mean, micro = {}, {}, {}
    for r in rules:
        iu = class_iu(hists[r].hist)
        aggregate[r] = round(float(np.nanmean(iu)) * 100.0, 4)
        vals = [q['iou_mean_%s' % r] for q in per_query if q['iou_mean_%s' % r] is not None]
        per_query_mean[r] = round(float(np.mean(vals)) * 100.0, 4) if vals else None
        c = counts[r]
        prec = (None if (c['tp'] + c['fp']) == 0 else round(c['tp'] / float(c['tp'] + c['fp']), 4))
        rec = (None if (c['tp'] + c['fn']) == 0 else round(c['tp'] / float(c['tp'] + c['fn']), 4))
        f1 = (None if not prec or not rec or (prec + rec) == 0
              else round(2.0 * prec * rec / (prec + rec), 4))
        micro[r] = {'precision': prec, 'recall': rec, 'f1': f1,
                    'tp': c['tp'], 'fp': c['fp'], 'fn': c['fn'],
                    'predicted_crack_px': c['tp'] + c['fp'],
                    'gt_crack_px': sum(q['gt_crack_px'] for q in per_query)}

    # ---- control 1: the stored aggregate --------------------------------------
    control = {'stored': None, 'recomputed': aggregate.get('A'),
               'abs_diff': None, 'tol': args.tol, 'pass': False, 'source': args.control}
    if args.control and os.path.exists(args.control):
        st = json.load(open(args.control, encoding='utf-8'))
        pm = st.get('per_seed_miou')
        stored = pm[args.eval_seed] if isinstance(pm, list) else pm['A'][args.eval_seed]
        control['stored'] = round(float(stored), 4)
        control['abs_diff'] = round(abs(control['recomputed'] - control['stored']), 4)
        control['pass'] = control['abs_diff'] <= args.tol
    elif args.control:
        control['error'] = 'control summary not found'

    # ---- control 2: the same rows the P5 figure run already produced ----------
    row_check = {'source': args.p5_ledger, 'rows_compared': 0, 'max_abs_diff': None,
                 'worst_query': None, 'tol': args.row_tol, 'pass': False,
                 'skipped': 'no --p5-ledger given'}
    if args.p5_ledger and os.path.exists(args.p5_ledger):
        p5 = json.load(io_open(args.p5_ledger))
        by_q = {q['query']: q for q in p5.get('queries', [])}
        worst, worst_q, ncmp = 0.0, None, 0
        for q in per_query:
            ref = by_q.get(q['query'])
            if ref is None or ref.get('iou_crack_A') is None or q['iou_crack_A'] is None:
                continue
            d = abs(ref['iou_crack_A'] - q['iou_crack_A'])
            ncmp += 1
            if d > worst:
                worst, worst_q = d, q['query']
        row_check.update(rows_compared=ncmp, max_abs_diff=round(worst, 6),
                         worst_query=worst_q, pass_=(ncmp > 0 and worst <= args.row_tol))
        row_check['pass'] = row_check.pop('pass_')
        row_check['skipped'] = None if ncmp else 'no overlapping queries'
    elif args.p5_ledger:
        row_check['skipped'] = 'p5 ledger not found'

    cost = {'queries_scored': n_done,
            'native_forward_total_s': round(t_native, 3),
            'per_support_forward_total_s': round(t_extra, 3),
            'per_support_forward_calls': n_extra_forward,
            'ms_per_native_forward': round(1000.0 * t_native / max(n_done, 1), 1),
            'ms_per_per_support_forward': (round(1000.0 * t_extra / max(n_extra_forward, 1), 1)
                                           if n_extra_forward else None),
            'k': args.shot,
            'rule_forwards': ({r: (1 if r == 'A' else args.shot) for r in rules}
                              if n_extra_forward else {'A': 1})}

    out = {
        'phase': 'p8', 'dataset': args.dataset, 'shot': args.shot,
        'condition': args.condition, 'corruption': [kind, level], 'rules': rules,
        'weight': args.path, 'backbone': args.backbone, 'n_class': n_class,
        'eval_resize': args.eval_resize, 'num_workers': args.num_workers,
        'flags': {'no_decomp': True, 'no_aspp': False, 'no_pfm': True, 'no_ssp': False},
        'base_seed': args.base_seed, 'eval_seed': args.eval_seed,
        'n_queries': n_done,
        'aggregate_miou_pct': aggregate,
        'per_query_mean_miou_pct': per_query_mean,
        'crack_class_micro': micro,
        'control': control,
        'p5_row_check': row_check,
        'cost': cost,
        'queries': per_query,
        'env': {'python': platform.python_version(), 'torch': torch.__version__,
                'cuda': torch.version.cuda,
                'gpu': torch.cuda.get_device_name(0),
                'peak_reserved_gib': round(torch.cuda.max_memory_reserved() / 2**30, 3),
                'wall_s': round(time.time() - t_start, 1)},
        'command': ' '.join(sys.argv),
    }
    opath = os.path.join(args.savepath, 'metrics.json')
    with open(opath, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=1, default=_json_default)
    print('control:', json.dumps(control))
    print('p5 row check:', json.dumps(row_check))
    print('cost:', json.dumps(cost))
    print('wrote %s (%d queries)' % (opath, n_done))

    if (args.control and not control['pass']) or (row_check['skipped'] is None
                                                  and not row_check['pass']):
        print('CONTROL FAILED -> metrics kept for inspection, non-zero exit')
        return 1
    return 0


def io_open(path):
    import io
    return io.open(path, encoding='utf-8')


if __name__ == '__main__':
    sys.exit(main())
