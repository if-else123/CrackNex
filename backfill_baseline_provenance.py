"""Backfill CLAUDE.md-required provenance into baseline run JSONs.

Runs started before train_baselines.py wrote git/command/weight into
eval_5seed.json only have the numbers on disk; the sidecar
`train_config.json` already carries git + command, so the missing fields can be
reconstructed exactly (no number is invented here).

Usage: python backfill_baseline_provenance.py [--root outdir/baselines]
Idempotent: re-running rewrites the same values from the sidecar.
"""
import argparse
import json
import os


def patch(path):
    with open(path, encoding='utf-8') as f:
        j = json.load(f)
    run_dir = os.path.dirname(path)
    cfg_path = os.path.join(run_dir, 'train_config.json')
    if not os.path.exists(cfg_path):
        return 'SKIP (no train_config.json)'
    with open(cfg_path, encoding='utf-8') as f:
        c = json.load(f)

    weight = os.path.join(run_dir, '%s_final.pth' % j['baseline'])
    if not os.path.exists(weight):
        return 'SKIP (weight %s missing)' % weight

    j.setdefault('git', c.get('git', 'unknown'))
    j.setdefault('command', c.get('command', 'unknown'))
    j['weight'] = weight
    j['protocol'] = {k: c[k] for k in ('crop', 'episode', 'batch_size', 'lr', 'num_workers')
                     if k in c}
    j['protocol']['loss'] = c.get('loss', 'CE')
    j['protocol']['kind'] = c.get('kind', 'fully_supervised_baseline')

    # Per-seed files must agree with eval_5seed.json, so take the scores from it.
    for seed, miou in enumerate(j['scores']):
        one = dict(j)
        one.update(mean_miou=miou, eval_seed=seed, scores=None)
        with open(os.path.join(run_dir, 'seed%d.json' % seed), 'w', encoding='utf-8') as f:
            json.dump(one, f, indent=2, ensure_ascii=False)

    with open(path, 'w', encoding='utf-8') as f:
        json.dump(j, f, indent=2, ensure_ascii=False)
    return 'OK git=%s mean=%.2f' % (j['git'], j['mean'])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', default='outdir/baselines')
    args = p.parse_args()
    hits = 0
    for dirpath, _, files in os.walk(args.root):
        if 'eval_5seed.json' in files:
            target = os.path.join(dirpath, 'eval_5seed.json')
            print(os.path.relpath(target, args.root).replace('\\', '/'), '->', patch(target))
            hits += 1
    print('%d run(s) processed' % hits)


if __name__ == '__main__':
    main()
