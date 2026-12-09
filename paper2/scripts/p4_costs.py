#!/usr/bin/env python
"""Summarize measured compute from existing manifests and logs.

This is a read-only artifact generator: no training or evaluation is launched.
It gives the manuscript a machine-checkable source for its hardware-cost sentence
rather than asking the author to copy timings by hand.

Outputs paper2/results/p4/cost_summary.json.
"""
import glob
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
PAPER2 = os.path.join(ROOT, 'paper2')
RESULTS = os.path.join(PAPER2, 'results')
OUT = os.path.join(RESULTS, 'p4', 'cost_summary.json')


def read(path):
    with open(path, encoding='utf-8', errors='ignore') as f:
        return f.read()


def numbers(values, name):
    if not values:
        raise SystemExit('no %s timings found' % name)
    return {'n': len(values), 'min': round(min(values), 3), 'max': round(max(values), 3)}


def batch_totals(pattern):
    totals = []
    for path in sorted(glob.glob(pattern)):
        for completed, total, minutes in re.findall(
                r'\[ ok \] (\d+)/(\d+) done, ([\d.]+) min elapsed', read(path)):
            if int(completed) == int(total):
                totals.append((int(total), float(minutes)))
    cells = sum(cell for cell, _ in totals)
    minutes = sum(minutes for _, minutes in totals)
    if cells == 0:
        raise SystemExit('no completed batch totals found in %s' % pattern)
    return cells, minutes


def main():
    train_rows = []
    for path in sorted(glob.glob(os.path.join(PAPER2, 'manifest', 'records', '*.train.json'))):
        row = json.load(open(path, encoding='utf-8'))
        if row.get('status') != 'ok':
            raise SystemExit('non-ok training manifest: %s' % row.get('run_id'))
        train_rows.append(row)

    gpus = sorted({row.get('gpu') for row in train_rows})
    if len(gpus) != 1 or not gpus[0]:
        raise SystemExit('expected one hardware label, found %r' % gpus)

    p3_seconds = []
    p3_query_counts = []
    for path in sorted(glob.glob(os.path.join(PAPER2, 'logs', 'p3', '*.log'))):
        if 'batch_' in os.path.basename(path):
            continue
        for queries, seconds in re.findall(r'(\d+) queries in ([\d.]+) s', read(path)):
            p3_query_counts.append(int(queries))
            p3_seconds.append(float(seconds))

    extension_minutes = []
    for path in sorted(glob.glob(os.path.join(PAPER2, 'logs', 'p1', '*ep20*.log'))):
        extension_minutes.extend(
            float(x) for x in re.findall(r'\[done\] ([\d.]+) min', read(path)))

    p2_cells, p2_minutes = batch_totals(os.path.join(PAPER2, 'logs', 'p2', 'batch_*.log'))
    p3_cells, p3_minutes = batch_totals(os.path.join(PAPER2, 'logs', 'p3', 'batch_*.log'))

    summary = {
        'hardware': gpus[0],
        'torch': sorted({row.get('torch') for row in train_rows}),
        'cuda': sorted({row.get('cuda') for row in train_rows}),
        'python': sorted({row.get('python') for row in train_rows}),
        'training_runs': numbers([row['wall_min'] for row in train_rows], 'training wall'),
        'peak_alloc_gib': numbers(
            [row['peak_alloc_gib'] for row in train_rows], 'training allocated memory'),
        'peak_reserved_gib': numbers(
            [row['peak_reserved_gib'] for row in train_rows], 'training reserved memory'),
        'p2_evaluation_cells': {
            'cells': p2_cells,
            'total_min': p2_minutes,
            'mean_min_per_cell': round(p2_minutes / p2_cells, 2),
        },
        'p3_evaluation_cells': {
            'cells': p3_cells,
            'total_min': p3_minutes,
            'mean_min_per_cell': round(p3_minutes / p3_cells, 2),
        },
        'p3_seed_rule_block_s': numbers(p3_seconds, 'P3 seed-rule blocks'),
        'p3_seed_rule_queries': numbers(p3_query_counts, 'P3 seed-rule query counts'),
        'lcsd_twenty_draw_checkpoint_min': numbers(
            extension_minutes, 'LCSD twenty-draw extension checkpoints'),
        'source': {
            'training': 'paper2/manifest/records/*.train.json',
            'p2': 'paper2/logs/p2/batch_*.log',
            'p3': 'paper2/logs/p3/*.log',
            'twenty_draw_extension': 'paper2/logs/p1/*ep20*.log',
        },
    }

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, sort_keys=True)
        f.write('\n')

    print(json.dumps(summary, indent=2, sort_keys=True).encode('ascii', 'backslashreplace').decode())
    print('\nwrote %s' % OUT)


if __name__ == '__main__':
    main()
