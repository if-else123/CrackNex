#!/usr/bin/env python
"""Is the k=1 support draw nested inside the k=10 support draw?

This decides the endpoint inference. If the one-support set were always a subset
of the ten-support set for the same query and seed, the k=10 minus k=1 change
would be a paired contrast; if the two draws are effectively independent, the
honest model is two unpaired samples. The manuscript asserted the second without
measuring it, so this script measures it from the recorded support draws.

Sources (read-only):
* DeepCrack, CrackForest: the P0 per-seed support-id dumps, all five seeds.
  ``episodes`` is stored as a python repr, so it is parsed with literal_eval.
* LCSD: the P1 runs did not dump support ids, so the LCSD row uses the P5
  ledgers, which record the same protocol for evaluation seed 0 only. The seed
  coverage is written into the CSV so the prose cannot overstate it.

Usage: python paper2/scripts/p4_nesting.py
"""
import ast
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, 'paper2', 'tables', 'p4_nesting.csv')


def from_p0(ds):
    """[(dataset, seed, query, support), ...] plus the k=10 sets, over 5 seeds."""
    small, big = [], {}
    for kf, sink in (('k1', 'small'), ('k10', 'big')):
        path = os.path.join(ROOT, 'paper2', 'results', 'p0', ds, 'H_shot1',
                            '%s_support_ids.json' % kf)
        d = json.load(open(path, encoding='utf-8'))
        for blk in d['per_seed']:
            seed = str(blk['seed'])
            eps = blk['episodes']
            if isinstance(eps, str):        # older dumps stored a python repr
                eps = ast.literal_eval(eps)
            for ep in eps:
                if sink == 'small':
                    small.append((seed, ep['query'], list(ep['supports'])))
                else:
                    big[(seed, ep['query'])] = set(ep['supports'])
    return small, big


def from_p5(ds):
    led = {}
    for kf in ('k1', 'k10'):
        path = os.path.join(ROOT, 'paper2', 'results', 'p5', ds,
                            'k1' if kf == 'k1' else 'k10', 'ledger.json')
        d = json.load(open(path, encoding='utf-8'))
        if d['condition'] != 'clean':
            raise SystemExit('unexpected P5 ledger condition for %s %s' % (ds, kf))
        led[kf] = {q['query']: [[x for x in s] for s in q['supports']]
                   for q in d['queries']}
    flat = lambda rec: {q: [s[0] for s in sups] for q, sups in rec.items()}
    led = {k: flat(v) for k, v in led.items()}
    small = [('0', q, sups) for q, sups in led['k1'].items()]
    big = {('0', q): set(sups) for q, sups in led['k10'].items()}
    return small, big


def main():
    rows = []
    for ds, loader, seeds in (('DeepCrack', from_p0, '5'),
                              ('CrackForest', from_p0, '5'),
                              ('LCSD', from_p5, '1 (seed 0)')):
        small, big = loader(ds)
        pool = set()
        for s in big.values():
            pool |= s
        n = hit = 0
        for seed, q, sups in small:
            b = big.get((seed, q))
            if b is None:
                continue
            for sup in sups:
                n += 1
                hit += int(sup in b)
        # Under independent draws the containment probability is the fraction of
        # the eligible pool that the large draw occupies. The pool is counted
        # from the recorded draws, and the query itself is never a support, so
        # one is subtracted.
        chance = len(next(iter(big.values()))) / float(len(pool) - 1) if pool and big else float('nan')
        # A query is never its own support, so the pool usable by a given query
        # is one smaller than the union of images seen as supports.
        draw = len(next(iter(big.values()))) if big else 0
        rows.append({'dataset': ds, 'seeds_used': seeds, 'support_pairs': n,
                     'contained': hit, 'containment_share': round(hit / n, 4) if n else '',
                     'eligible_support_pool': len(pool),
                     'k10_draw_size': draw,
                     'chance_share_if_independent': round(chance, 4),
                     'nested_by_construction': bool(draw >= len(pool) - 1)})
    with open(OUT, 'w', encoding='utf-8') as f:
        cols = list(rows[0].keys())
        f.write(','.join(cols) + '\n')
        for r in rows:
            f.write(','.join(str(r[c]) for c in cols) + '\n')
    print('wrote', OUT)
    for r in rows:
        print(json.dumps(r))


if __name__ == '__main__':
    main()
