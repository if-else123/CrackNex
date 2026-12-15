#!/usr/bin/env python
"""P5: per-query prediction maps for the qualitative figure (forward only).

Why this exists: every stored P0-P3 artifact keeps aggregate and per-seed scores
but no prediction map, so the manuscript could only show quantitative response
surfaces. This script produces the missing qualitative evidence without
touching any stored number.

Discipline
----------
* No existing script is modified. `p3_fusion_eval.py` and `test_ablation.py` are
  re-implemented here only in the sense that the harness call sequence is copied
  verbatim: same ``FewShot(...)`` arguments, same ``CrackNex`` module flags
  (H = aspp+ssp, no decomp, no pfm), same ``eval_resize``, same
  ``set_seed(base_seed + eval_seed)`` episode schedule, same class remapping
  (``pred[pred == 1] = cls``, ``mask_q[mask_q == 1] = cls``), same ``mIOU(3)``,
  and the same frozen ``p2_hook`` corruption parameters when a condition is set.
* No weight is modified and nothing is trained. Output goes to a new directory.
* A positive control is mandatory. Rule A must reproduce the stored per-seed
  value of the matching cell within ``--tol`` IoU points. On failure the ledger is
  still written (so the mismatch is inspectable) but every panel is deleted and
  the script exits non-zero, because off-protocol pictures are worse than none.

Selection rule (declared before looking at pictures, to avoid cherry-picking)
---------------------------------------------------------------------------
Among scored queries with a non-empty ground-truth crack, rank by rule A crack
IoU and take the worst, the median and the best. When several rules are run in
one pass, additionally take the query with the largest |IoU(A) - IoU(best other
rule)|, which is the panel that actually shows the fusion lever. Every chosen
index is recorded in the ledger together with its rank.

Two scoring definitions are reported, because they are not the same number:
``aggregate`` is the class-wise IoU computed from the confusion matrix summed
over queries (this is what P0-P3 stored and what the tables print), and
``per_query_mean`` is the mean of the per-query class-wise IoUs. The ledger
carries both so the prose can say which one it means.

Usage
-----
    python paper2/scripts/p5_vis.py --data-root ./Datasets_CrackNex/DeepCrack \
        --dataset DeepCrack --shot 10 --path <H checkpoint> \
        --savepath paper2/results/p5/DeepCrack/k10 \
        --control paper2/results/p3/DeepCrack/k10/clean/summary.json \
        --rules A,B,C,C2 --select 3
"""
import argparse
import json
import os
import platform
import statistics
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn import DataParallel
from torch.utils.data import DataLoader
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from dataset.fewshot import FewShot                      # noqa: E402
from model.CrackNex_ablation import CrackNex             # noqa: E402
from util.utils import count_params, set_seed, mIOU      # noqa: E402

sys.path.insert(0, os.path.join(ROOT, 'paper2', 'scripts'))
import p2_hook                                           # noqa: E402

N_CLASS = {'LCSD': 2, 'DeepCrack': 1, 'CrackForest': 1}
VAL_EPISODES = {'LCSD': 41, 'DeepCrack': 108, 'CrackForest': 24}
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def parse_args():
    p = argparse.ArgumentParser(description='P5 per-query prediction dump')
    p.add_argument('--data-root', type=str, required=True)
    p.add_argument('--dataset', type=str, required=True,
                   choices=['DeepCrack', 'CrackForest', 'LCSD'])
    p.add_argument('--backbone', type=str, default='resnet50')
    p.add_argument('--shot', type=int, required=True, help='test support count k')
    p.add_argument('--path', type=str, required=True, help='H-arm checkpoint')
    p.add_argument('--savepath', type=str, required=True)
    p.add_argument('--control', type=str, default='',
                   help='stored summary.json whose rule-A seed value must be reproduced')
    p.add_argument('--eval-seed', type=int, default=0,
                   help='index into the stored 5-seed schedule')
    p.add_argument('--base-seed', type=int, default=0,
                   help='the --seed value the stored runs used')
    p.add_argument('--rules', type=str, default='A',
                   help='comma list from A,B,C,C2 (A alone is the cheap path)')
    p.add_argument('--condition', type=str, default='clean')
    p.add_argument('--eval-resize', type=int, default=256)
    p.add_argument('--num-workers', type=int, default=0)
    p.add_argument('--limit', type=int, default=0, help='smoke-test query cap')
    p.add_argument('--select', type=int, default=3,
                   help='worst/median/best panels per rule set')
    p.add_argument('--support-panels', type=int, default=0,
                   help='also dump this many support-mask panels (block 2)')
    p.add_argument('--tol', type=float, default=0.011,
                   help='max allowed |recomputed - stored| IoU for the control')
    return p.parse_args()


def split_condition(cond):
    if cond == 'clean':
        return None, None
    parts = cond.split('_')
    kind, level = parts[0], (parts[1] if len(parts) > 1 else 'heavy')
    if kind not in ('erode', 'dilate', 'jitter', 'dropout', 'noop'):
        raise ValueError('unknown corruption kind in condition %r' % cond)
    return kind, level


def denormalize(t):
    r = t.cpu().clone()
    for c, (m, s) in enumerate(zip(MEAN, STD)):
        r[c] = r[c] * s + m
    return (torch.clamp(r, 0, 1).numpy() * 255).astype(np.uint8)


def colorize(mask, fg=None):
    """Red for the crack class. LCSD carries two crack classes (1 and 2), so a
    hard-coded ``== 1`` test would silently paint a class-2 query all black."""
    h, w = mask.shape
    c = np.zeros((h, w, 3), dtype=np.uint8)
    if fg is None:
        sel = (mask == 1) | (mask == 2)
    else:
        sel = mask == fg
    c[sel] = [255, 0, 0]
    c[mask == 255] = [128, 128, 128]
    return c


def overlay(rgb, mask, fg=None):
    sel = ((mask == 1) | (mask == 2)) if fg is None else (mask == fg)
    out = rgb.copy()
    out[sel] = (0.55 * out[sel] + 0.45 * np.array([255, 0, 0])).astype(np.uint8)
    return out


def class_iu(hist):
    """Class-wise IoU from a confusion matrix, matching mIOU(3).evaluate()."""
    s = hist.astype(np.float64)
    den = s.sum(axis=1) + s.sum(axis=0) - np.diag(s)
    with np.errstate(divide='ignore', invalid='ignore'):
        iu = np.where(den > 0, np.diag(s) / den, np.nan)
    return iu


def panel(rows, title, path):
    """rows: list of (label, [rgb8, ...]) -> one labelled grid PNG."""
    cell = rows[0][1][0].shape[0]
    ncol = len(rows[0][1])
    head, lab = 26, 18
    W, H = ncol * cell + (ncol + 1) * 6, head + len(rows) * (cell + lab) + 6
    canvas = Image.new('RGB', (W, H), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    d.text((6, 6), title, fill=(0, 0, 0))
    y = head
    for label, ims in rows:
        d.text((6, y + cell + 2), label, fill=(0, 0, 0))
        for j, im in enumerate(ims):
            canvas.paste(Image.fromarray(im), (6 + j * (cell + 6), y))
        y += cell + lab
    canvas.save(path)


def _json_default(o):
    """Last-resort ledger encoder. A stray numpy value used to abort the run
    *after* the panels were written, which lost the ledger describing them.
    Converting with a loud warning keeps the record inspectable instead."""
    print('WARNING: coercing %s to JSON in ledger' % type(o).__name__)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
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
                      eval_resize=args.eval_resize)
    # A corrupted cell also has to show the *same* annotation before
    # perturbation. Re-reading the item is not an option: the support draw
    # consumes the evaluator's `random` stream, so a second read returns a
    # different support set and silently breaks the pairing with the clean cell
    # (it did - the re-read reported DC_0466 where the batch held DC_0487).
    # Instead a recording wrapper is installed *under* the P2 hook, so the hook
    # corrupts the masks after the clean copy has already been captured.
    clean_cache = {}
    true_getitem = FewShot.__getitem__

    def recording_getitem(self, item):
        out = true_getitem(self, item)
        if args.support_panels and item < args.support_panels:
            clean_cache[item] = {'masks': [np.asarray(m) for m in out[2]],
                                 'ids': list(out[7]),
                                 'rgb': [denormalize(t).transpose(1, 2, 0)
                                         for t in out[0]]}
        return out

    FewShot.__getitem__ = recording_getitem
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

    # Identical schedule to the stored cells: set_seed(base + eval_seed).
    set_seed(args.base_seed + args.eval_seed)

    hists = {r: mIOU(3) for r in rules}
    per_query, panels_cache, support_cache = [], {}, {}
    n_done = 0
    for batch in testloader:
        (img_s, hiseq_s, mask_s, img_q, hiseq_q, mask_q,
         cls, ids, id_q) = batch
        img_q, hiseq_q, mask_q = img_q.cuda(), hiseq_q.cuda(), mask_q.cuda()
        img_s = [t.cuda() for t in img_s]
        hiseq_s = [t.cuda() for t in hiseq_s]
        mask_s = [t.cuda() for t in mask_s]
        cls_v = cls[0].item()

        with torch.no_grad():
            out_a = net(img_s, hiseq_s, mask_s, img_q, hiseq_q, mask_q)[0]
            maps = []
            if len(rules) > 1:
                for j in range(len(img_s)):
                    o = net([img_s[j]], [hiseq_s[j]], [mask_s[j]],
                            img_q, hiseq_q, mask_q)[0]
                    maps.append(F.softmax(o, dim=1))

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
        row = {'i': n_done, 'query': id_q[0], 'supports': list(ids), 'cls': cls_v,
               'gt_crack_px': int((mq_np == cls_v).sum())}
        rgb = denormalize(img_q[0]).transpose(1, 2, 0)
        panels_cache[row['query']] = {'rgb': rgb, 'gt': mq_np, 'pred': {},
                                      'cls': cls_v}
        if args.support_panels and n_done < args.support_panels:
            # Raw masks go to a side cache, never into the ledger row: a numpy
            # array inside ``queries`` killed json.dump after the panels were
            # already written, so the whole run exited 1 with no ledger.
            sm = [np.asarray(m.cpu().numpy())[0] for m in mask_s]
            cc = clean_cache.get(n_done)
            if cc is None:
                raise RuntimeError('no clean capture for item %d' % n_done)
            if cc['ids'] != [x[0] if isinstance(x, (list, tuple)) else x
                             for x in ids]:
                raise RuntimeError('clean capture ids %s != batch ids %s'
                                   % (cc['ids'], ids))
            entry = {'corrupted': sm, 'clean': cc['masks'], 'rgb': cc['rgb'],
                     'ids': cc['ids']}
            support_cache[row['query']] = entry
            row['support_ids'] = cc['ids']
            row['support_crack_px'] = [int((s == 1).sum()) for s in sm]
            if kind is not None:
                row['support_crack_px_clean'] = [int((c == 1).sum())
                                                 for c in cc['masks']]
        for r in rules:
            pred = preds[r].clone()
            pred[pred == 1] = cls_v
            # One fresh histogram per query: the cumulative matrix cannot be
            # sliced back into per-query contributions.
            qh = mIOU(3)
            qh.add_batch(pred.cpu().numpy(), mq.cpu().numpy())
            iu = class_iu(qh.hist)
            hists[r].hist += qh.hist
            row['iou_crack_%s' % r] = (None if np.isnan(iu[cls_v])
                                       else round(float(iu[cls_v]), 4))
            row['iou_mean_%s' % r] = (None if np.all(np.isnan(iu)) else
                                      round(float(np.nanmean(iu)), 4))
            panels_cache[row['query']]['pred'][r] = pred.cpu().numpy()[0]
        per_query.append(row)
        n_done += 1
        if args.limit and n_done >= args.limit:
            break

    aggregate, per_query_mean = {}, {}
    for r in rules:
        iu = class_iu(hists[r].hist)
        aggregate[r] = round(float(np.nanmean(iu)) * 100.0, 4)
        vals = [q['iou_mean_%s' % r] for q in per_query if q['iou_mean_%s' % r] is not None]
        per_query_mean[r] = round(float(np.mean(vals)) * 100.0, 4) if vals else None
        print('seed %d rule %s aggregate %.4f  per-query mean %s' %
              (args.eval_seed, r, aggregate[r], per_query_mean[r]))

    # ---- positive control against the stored cell ------------------------------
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
    print('control:', json.dumps(control))

    # ---- declared selection rule ----------------------------------------------
    cand = [q for q in per_query if q.get('iou_crack_A') is not None and q['gt_crack_px'] > 0]
    cand.sort(key=lambda q: q['iou_crack_A'])
    chosen = {}
    if cand:
        lo = cand[0]
        mid = cand[len(cand) // 2]
        hi = cand[-1]
        for tag, q in (('worst', lo), ('median', mid), ('best', hi)):
            chosen[q['query']] = {'role': tag, 'rank': 1 + cand.index(q),
                                   'n_candidates': len(cand)}
        if len(rules) > 1:
            gaps = []
            other = [r for r in rules if r != 'A']
            best_r = other[0]
            for r in other:  # headline lever is the largest |B-A| style gap
                g = [(abs((q.get('iou_crack_%s' % r) or 0) - q['iou_crack_A']), r, q)
                     for q in cand]
                g.sort(key=lambda x: -x[0])
                if not gaps or g[0][0] > gaps[0][0]:
                    best_r, gaps = r, g
            gap, r_used, q = gaps[0]
            if q['query'] not in chosen:
                chosen[q['query']] = {'role': 'max_rule_gap_%s_vs_A' % r_used,
                                      'rank': cand.index(q) + 1,
                                      'n_candidates': len(cand),
                                      'gap': round(float(gap), 4)}
    n_sel = max(args.select, 1) + (1 if len(rules) > 1 else 0)
    keep = list(chosen)[:n_sel]

    panels_dir = os.path.join(args.savepath, 'panels')
    os.makedirs(panels_dir, exist_ok=True)
    # Raw tiles for the composed journal figure. p5_figure.py builds the
    # multi-column panel from these arrays so the figure is generated, not a
    # screenshot of a hand-made montage, and the printed IoU labels are read
    # from the same ledger rows that produced them.
    tiles_dir = os.path.join(args.savepath, 'tiles')
    os.makedirs(tiles_dir, exist_ok=True)
    written = []
    tiles_written = []
    for q in keep:
        pc = panels_cache[q]
        tpath = os.path.join(tiles_dir, '%s_k%d_%s.npz' % (q, args.shot, args.condition))
        payload = {'rgb': pc['rgb'], 'gt': pc['gt'], 'cls': np.int64(pc['cls']),
                   'iou_json': json.dumps({r: next(x for x in per_query
                                                   if x['query'] == q).get('iou_crack_%s' % r)
                                           for r in rules})}
        for r in rules:
            payload['pred_' + r] = pc['pred'][r]
        np.savez_compressed(tpath, **payload)
        tiles_written.append(os.path.relpath(tpath, ROOT).replace(os.sep, '/'))
        title = '%s %s k=%d %s seed%d  (%s)' % (args.dataset, q, args.shot,
                                                args.condition, args.eval_seed,
                                                chosen[q]['role'])
        rows = [('input / ground truth', [pc['rgb'], colorize(pc['gt'], pc['cls'])])]
        for r in rules:
            pr = pc['pred'][r]
            iu = next(x for x in per_query if x['query'] == q).get('iou_crack_%s' % r)
            rows.append(('rule %s  IoU %s' % (r, iu),
                         [colorize(pr, pc['cls']), overlay(pc['rgb'], pr, pc['cls'])]))
        out = os.path.join(panels_dir, '%s_k%d_%s.png' % (q, args.shot, args.condition))
        panel(rows, title, out)
        written.append(os.path.relpath(out, ROOT).replace('\\', '/'))

    if args.support_panels:
        sd = os.path.join(args.savepath, 'supports')
        os.makedirs(sd, exist_ok=True)
        for row in per_query[:args.support_panels]:
            sc = support_cache.get(row['query'])
            if not sc:
                continue
            tpath = os.path.join(tiles_dir, 'support_%s_k%d_%s.npz'
                                 % (row['query'], args.shot, args.condition))
            np.savez_compressed(tpath, ids_json=json.dumps(list(sc['ids'])),
                                rgb=np.stack(sc['rgb']),
                                clean=np.stack([np.asarray(c) for c in sc['clean']]),
                                corrupted=np.stack([np.asarray(m) for m in sc['corrupted']]))
            tiles_written.append(os.path.relpath(tpath, ROOT).replace(os.sep, '/'))
            for j, m in enumerate(sc['corrupted']):
                sid = sc['ids'][j]
                rgb_s = sc['rgb'][j]
                cm = sc['clean'][j].astype(np.uint8)
                mk = m.astype(np.uint8)
                # The loader binarizes SUPPORT masks to {0,1,255}; only the query
                # mask keeps the class value, so fg is pinned to 1 here.
                rows = [('support image / annotation', [rgb_s, colorize(cm, 1)])]
                if kind is not None:
                    b, a = int((cm == 1).sum()), int((mk == 1).sum())
                    rows.append(('corrupted mask / overlay  %d -> %d px (%.1f%%)'
                                 % (b, a, 100.0 * a / max(b, 1)),
                                 [colorize(mk, 1), overlay(rgb_s, mk, 1)]))
                out = os.path.join(sd, '%s_s%d_%s.png' % (sid, j, args.condition))
                panel(rows, '%s k=%d %s support %s (query %s)'
                      % (args.dataset, args.shot, args.condition, sid, row['query']),
                      out)
                written.append(os.path.relpath(out, ROOT).replace(os.sep, '/'))

    ledger = {
        'phase': 'p5',
        'dataset': args.dataset, 'shot': args.shot, 'condition': args.condition,
        'corruption': [kind, level], 'rules': rules,
        'weight': args.path, 'backbone': args.backbone, 'n_class': n_class,
        'eval_resize': args.eval_resize, 'num_workers': args.num_workers,
        'flags': {'no_decomp': True, 'no_aspp': False, 'no_pfm': True, 'no_ssp': False},
        'base_seed': args.base_seed, 'eval_seed': args.eval_seed,
        'n_queries': n_done,
        'aggregate_miou_pct': aggregate,
        'per_query_mean_miou_pct': per_query_mean,
        'control': control,
        'selection_rule': ('worst / median / best by rule A crack IoU among scored '
                           'queries with a non-empty ground-truth crack'
                           + ('; plus the largest |rule-minus-A| crack-IoU gap'
                              if len(rules) > 1 else '')),
        'selected': {q: chosen[q] for q in keep},
        'panels': written,
        'tiles': tiles_written,
        'queries': per_query,
        'env': {'python': platform.python_version(), 'torch': torch.__version__,
                'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0),
                'peak_reserved_gib': round(torch.cuda.max_memory_reserved() / 2**30, 3),
                'wall_s': round(time.time() - t_start, 1)},
        'command': ' '.join(sys.argv),
    }
    lpath = os.path.join(args.savepath, 'ledger.json')
    with open(lpath, 'w', encoding='utf-8') as f:
        json.dump(ledger, f, indent=1, default=_json_default)
    print('wrote %s (%d queries, %d panels)' % (lpath, n_done, len(keep)))

    if args.control and not control['pass']:
        for p in written + tiles_written:
            fp = p if os.path.isabs(p) else os.path.join(ROOT, p)
            if os.path.exists(fp):
                os.remove(fp)
        print('CONTROL FAILED -> panels and tiles removed; no figure data produced')
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
