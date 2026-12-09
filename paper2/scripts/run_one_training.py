#!/usr/bin/env python
"""Run one training job described by a JSON spec, then record what happened.

Why a wrapper instead of calling train_ablation.py directly: we need the
process-level peak GPU memory, which the training script does not print. We
therefore run it with runpy in this process, then read torch.cuda peaks and
write paper2/manifest/records/<run_id>.train.json next to the log.

The original training script is imported, never modified.

Usage:
    python paper2/scripts/run_one_training.py --spec paper2/manifest/specs/<run_id>.json
    python paper2/scripts/run_one_training.py --spec ... --preflight   (2 iters, throwaway out-dir)
"""
import argparse
import json
import os
import platform
import runpy
import subprocess
import sys
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))


def git_hash():
    try:
        return subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'],
                                       cwd=REPO, stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return 'unknown'


def build_argv(spec, preflight):
    flags = list(spec.get('flags', []))
    out_dir = spec['out_dir']
    episode, snapshot = spec['episode'], spec['snapshot']
    if preflight:
        out_dir = os.path.join(REPO, 'paper2', 'outdir', '_preflight', spec['run_id'])
        episode, snapshot = 2, 2
    argv = [
        'train_ablation.py',
        '--data-root', spec['data_root'],
        '--dataset', spec['dataset'],
        '--backbone', spec['backbone'],
        '--shot', str(spec['shot']),
        '--episode', str(episode),
        '--snapshot', str(snapshot),
        '--n-class', str(spec['n_class']),
        '--crop-size', str(spec['crop']),
        '--batch-size', str(spec['batch']),
        '--num-workers', str(spec['num_workers']),
        '--loss', spec.get('loss', 'CE'),
        '--skip-eval',
        '--seed', str(spec['seed']),
        '--out-dir', out_dir,
    ] + flags
    if spec.get('fp16'):
        argv.append('--fp16')
    return argv, out_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--spec', required=True)
    ap.add_argument('--preflight', action='store_true')
    args = ap.parse_args()

    with open(args.spec) as f:
        spec = json.load(f)
    os.chdir(REPO)

    argv, out_dir = build_argv(spec, args.preflight)
    sys.argv = argv
    # runpy.run_path does not put the repo root on sys.path, so `import dataset`
    # would fail inside train_ablation.py. Match what `python train_ablation.py`
    # does: cwd first.
    if REPO not in sys.path:
        sys.path.insert(0, REPO)

    import torch  # after chdir; same interpreter as training
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.time()
    status, err = 'ok', None
    try:
        runpy.run_path('train_ablation.py', run_name='__main__')
    except SystemExit as e:
        if e.code not in (0, None):
            status, err = 'failed', 'SystemExit %r' % (e.code,)
    except Exception as e:  # noqa: BLE001 - we want the failure recorded, not pretty
        status, err = 'failed', '%s: %s' % (type(e).__name__, e)
    wall_min = (time.time() - t0) / 60

    peak_alloc = peak_res = None
    if torch.cuda.is_available():
        peak_alloc = torch.cuda.max_memory_allocated() / 2 ** 30
        peak_res = torch.cuda.max_memory_reserved() / 2 ** 30

    rec = {
        'run_id': spec['run_id'],
        'preflight': args.preflight,
        'status': status,
        'error': err,
        'argv': argv,
        'cwd': REPO,
        'out_dir': out_dir,
        'wall_min': round(wall_min, 2),
        'peak_alloc_gib': round(peak_alloc, 3) if peak_alloc is not None else None,
        'peak_reserved_gib': round(peak_res, 3) if peak_res is not None else None,
        'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(t0)),
        'finished_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'git': git_hash(),
        'python': platform.python_version(),
        'torch': torch.__version__,
        'cuda': torch.version.cuda,
        'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        'spec': spec,
    }
    outdir = os.path.join(REPO, 'paper2', 'manifest', 'records')
    os.makedirs(outdir, exist_ok=True)
    suffix = '.preflight' if args.preflight else '.train'
    rec_path = os.path.join(outdir, spec['run_id'] + suffix + '.json')
    with open(rec_path, 'w') as f:
        json.dump(rec, f, indent=2)
    print('\n[record] %s  status=%s wall=%.2f min peak_reserved=%s GiB'
          % (rec_path, status, wall_min, rec['peak_reserved_gib']))
    if status != 'ok':
        sys.exit(1)


if __name__ == '__main__':
    main()
