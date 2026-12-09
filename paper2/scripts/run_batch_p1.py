#!/usr/bin/env python
"""P1 batch runner: 5 trainings (2 seed-variance + 3 grid) + k-grid evals.

Everything is recorded twice, on purpose:
  BEFORE  paper2/manifest/p1_plan.json   -- pre-registered parameters, expected
                                            cost, and the decision rules this
                                            batch is meant to test
  AFTER   paper2/manifest/runs.jsonl     -- one line per run: exact argv, wall
          paper2/manifest/runs.csv          time, peak GPU memory, checkpoint
          paper2/manifest/records/*.json    sha256/size, per-k mIoU
          paper2/manifest/checksums.txt

Resumable: a run whose record already says status=ok is skipped, so the batch
can be restarted after a crash without duplicating hours of GPU time.

Usage:
    python paper2/scripts/run_batch_p1.py            # run everything
    python paper2/scripts/run_batch_p1.py --dry-run  # write the plan only
    python paper2/scripts/run_batch_p1.py --addendum \
        --wait-for EVAL_DeepCrack_D_s1 --wait-timeout-min 240
                                                     # queue the 3 seed runs and
                                                     # start only once the batch
                                                     # already running is done
"""
import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
PY = sys.executable
KS = [1, 2, 3, 5, 10]

H_FLAGS = ['--no-decomp', '--no-pfm']
D_FLAGS = []
A_FLAGS = ['--no-decomp', '--no-aspp', '--no-pfm']


def run(run_id, stage, dataset, arm, shot, seed, n_class, flags,
        train=True, ckpt=None, eval_flags=None, note='', extend=None):
    return {
        'run_id': run_id, 'stage': stage, 'dataset': dataset, 'arm': arm,
        'shot': shot, 'seed': seed, 'n_class': n_class,
        'flags': list(flags),
        'train': train,
        'ckpt': ckpt,
        'eval_flags': list(eval_flags if eval_flags is not None else flags),
        'note': note,
        'extend': extend,
    }


# ---- pre-registration -------------------------------------------------------
# CUT BEFORE RUNNING (2026-10-25): the D s=5 architecture control.
# Its 2-iteration pre-flight reserved 3.895 GiB on a 4.00 GiB card, i.e. already
# above the 3.6 GiB rule before any allocator growth (the H 6k long run grew
# 3.207 -> 3.465). Per the plan's own rule we cut the axis instead of lowering
# the crop, which would break comparability. Evidence:
# paper2/manifest/records/P1_DeepCrack_D_s5_seed0.preflight.json
CUTS = [{
    'run_id': 'P1_DeepCrack_D_s5_seed0',
    'stage': 'grid',
    'status': 'cut-vram',
    'reason': 'pre-flight peak reserved 3.895 GiB > 3.6 GiB rule on a 4.00 GiB card; '
              'no crop reduction allowed, so the architecture control is dropped',
    'measured': {'peak_reserved_gib': 3.895, 'iters': 2, 'shot': 5, 'fp32': True},
}]

PLAN = [
    run('SV_DeepCrack_H_s1_seed1', 'seed-variance', 'DeepCrack', 'H', 1, 1, 1, H_FLAGS,
        note='second training seed for the s=1 arm; with P0-A gives training-seed variance'),
    run('SV_DeepCrack_H_s5_seed1', 'seed-variance', 'DeepCrack', 'H', 5, 1, 1, H_FLAGS,
        note='second training seed for the s=5 arm; with P0-B gives training-seed variance'),
    run('P1_CrackForest_H_s5_seed0', 'grid', 'CrackForest', 'H', 5, 0, 1, H_FLAGS,
        note='second dataset for the training-shot axis'),
    run('P1_LCSD_H_s5_seed0', 'grid', 'LCSD', 'H', 5, 0, 2, H_FLAGS,
        note='third dataset, native n_class=2 like the first paper; eval still mIOU(3)+cls reset'),
    run('EVAL_LCSD_H_s1', 'grid-eval-only', 'LCSD', 'H', 1, 0, 2, H_FLAGS, train=False,
        ckpt='outdir/ablation_6k/LCSD/aspp_ssp/seed0/resnet50_1shot_aspp_ssp_final.pth',
        note='existing first-paper weight; k=1 must reproduce 56.40 +/- 0.90'),
    run('EVAL_DeepCrack_D_s1', 'grid-eval-only', 'DeepCrack', 'D', 1, 0, 1, D_FLAGS, train=False,
        ckpt='outdir/ablation_6k/DeepCrack/D/seed0/resnet50_1shot_decomp_aspp_pfm_ssp_final.pth',
        note='existing first-paper weight; k=1 must reproduce 84.24 +/- 0.24'),
]

# ---- addendum (authorised by the user on 2026-10-25, queued to run after the
# ---- batch above) -----------------------------------------------------------
# Motivation, measured before these runs were registered:
#  * CrackForest s=5 (seed 0) sits BELOW s=1 at every k (k=5: 73.38 vs 73.83,
#    -0.45), which fails the dataset_replication rule below. With one training
#    seed per arm the reversal cannot be attributed to the dataset rather than
#    to the seed, so a second seed is added to the s=5 arm.
#  * DeepCrack has n=2 training seeds per arm; a third turns the seed-pairing
#    interval into a usable standard deviation.
ADDENDUM = [
    run('SV_CrackForest_H_s5_seed1', 'seed-variance', 'CrackForest', 'H', 5, 1, 1, H_FLAGS,
        note='second training seed for CrackForest s=5; tests whether the negative '
             'shift survives a change of training seed'),
    run('SV_DeepCrack_H_s1_seed2', 'seed-variance', 'DeepCrack', 'H', 1, 2, 1, H_FLAGS,
        note='third training seed for the s=1 arm (n=3)'),
    run('SV_DeepCrack_H_s5_seed2', 'seed-variance', 'DeepCrack', 'H', 5, 2, 1, H_FLAGS,
        note='third training seed for the s=5 arm (n=3)'),
]
PLAN = PLAN + ADDENDUM
ADDENDUM_RULES = {
    'crackforest_seed_check': 'Attribute the reversal to the dataset only if the '
                              's=5 seed1 value is also below BOTH s=1 seed0 values at '
                              'k=5 (negative in both pairings) AND the two s=5 seeds '
                              'agree within 2x the DeepCrack seed spread at k=5 '
                              '(about 0.2). Otherwise report it as unresolved at one '
                              'training seed per arm.',
    'seed_robust_interaction': 'The DeepCrack k=5 training-shot effect is called '
                               'seed-robust if all 3x3 seed pairings are positive and '
                               'the minimum gap exceeds 2x the larger training-seed std.',
    'unchanged': 'Configs are replicas of the existing runs; only the training seed '
                 'changes. Crop, episodes, flags, splits and eval seeds are identical.',
}

# ---- addendum B (authorised 2026-10-25: "你自己视情况而定 ... 你要训练什么就
# ---- 尽管去做吧") -----------------------------------------------------------
# Two gaps this closes:
#  1. CrackForest s=5 was negative at every k, but s=1 also had one training seed,
#     so "s=5 is worse" and "s=5 seed0 + s=1 seed0 is noise" were indistinguishable.
#     One s=1 seed closes the first of the two pairings.
#  2. The D s=5 architecture control was cut by the VRAM rule, leaving the claim
#     stated only for H. A (SSP branch only) is the cheapest architecture that
#     still differs from H on every module H keeps, and its s=1 weight already
#     exists at 6k (81.46 +/- 0.42, paper Table 1).
#  3. LCSD has one training seed per arm; a second s=1 seed gives the seed spread
#     needed to read the LCSD gap, and s=5 seed1 is queued after it if time allows.
ADDENDUM_B = [
    run('SV_CrackForest_H_s1_seed1', 'seed-variance', 'CrackForest', 'H', 1, 1, 1, H_FLAGS,
        note='second training seed for the CrackForest s=1 arm; completes the 2x2 '
             'seed pairing against the two existing s=5 seeds'),
    run('EVAL_DeepCrack_A_s1', 'arch-eval-only', 'DeepCrack', 'A', 1, 0, 1, A_FLAGS, train=False,
        ckpt='outdir/ablation_6k/DeepCrack/A/seed0/resnet50_1shot_ssp_final.pth',
        note='existing first-paper weight; gate for the A s=5 training below. '
             'k=1 must reproduce 81.46 +/- 0.42'),
    run('P1_DeepCrack_A_s5_seed0', 'arch-control', 'DeepCrack', 'A', 5, 0, 1, A_FLAGS,
        note='substitute architecture control for the D s=5 run cut by the VRAM rule'),
    run('SV_LCSD_H_s1_seed1', 'seed-variance', 'LCSD', 'H', 1, 1, 2, H_FLAGS,
        note='second training seed for the LCSD s=1 arm; gives the seed spread '
             'needed to read the single s=5 run'),
    run('SV_LCSD_H_s5_seed1', 'seed-variance', 'LCSD', 'H', 5, 1, 2, H_FLAGS,
        note='second training seed for the LCSD s=5 arm; runs only if the clock allows'),
]
PLAN = PLAN + ADDENDUM_B
ADDENDUM_B_RULES = {
    'clarify_crackforest_rule': 'The wording "below BOTH s=1 seed0 values" in '
                                'p1_plan_addendum_n3.json meant "below the s=1 seed0 '
                                'value in both s=5 runs". With the s=1 seed1 run added '
                                'here it becomes stricter and unambiguous: the reversal '
                                'counts as dataset-linked only if ALL FOUR (s1 x s5) '
                                'pairings are negative at k=5. This tightening is '
                                'registered before the new runs start.',
    'architecture_control_gate': 'The A s=5 arm is read only if EVAL_DeepCrack_A_s1 '
                                 'reproduces 81.46 within 0.05 pp at k=1. If it does '
                                 'not, stop the arm and treat the protocol as broken.',
    'architecture_control_read': 'Holds if the s=5 minus s=1 shift at k=5 on A has the '
                                 'same sign as on H. The size is not expected to match '
                                 '(A loses 3.3 pp of absolute accuracy at k=1).',
    'lcsd_read': 'With s=1 {seed0, seed1} and s=5 {seed0}, report the minimum of the '
                 'two pairings and compare it with the s=1 seed spread; if the gap is '
                 'smaller than the spread, LCSD is reported as unresolved.',
}

# ---- addendum C: more evaluation episodes on LCSD ---------------------------
# Measured at 00:40 on 2026-10-26, before this addendum was registered:
#   LCSD s=1 vs s=5 differ by +1.5..+1.8 at every k (paired CI excludes 0), the
#   largest training-shot effect of the three datasets, but the k=1 -> k=10 slope
#   is -0.41 [-1.67, +0.86] on s=1 and -0.67 [-1.84, +0.50] on s=5: episode
#   variance on LCSD is an order of magnitude larger than on the other two.
#   Re-evaluating the same checkpoints with 4 x 5 episodes costs minutes and no
#   training, and is the only way to say something about that slope.
# k=1/5/10 only, because those are the slope endpoints and the saturation point.
EXTEND = [
    run('EXT_LCSD_H_s1_ep20', 'episodes', 'LCSD', 'H', 1, 0, 2, H_FLAGS, train=False,
        ckpt='outdir/ablation_6k/LCSD/aspp_ssp/seed0/resnet50_1shot_aspp_ssp_final.pth',
        extend={'src_run_id': 'EVAL_LCSD_H_s1', 'ks': [1, 5, 10],
                'blocks': [5, 10, 15]},
        note='20 episodes at k=1/5/10 for the LCSD s=1 arm'),
    run('EXT_LCSD_H_s5_ep20', 'episodes', 'LCSD', 'H', 5, 0, 2, H_FLAGS, train=False,
        ckpt='paper2/outdir/p1/LCSD/P1_LCSD_H_s5_seed0/resnet50_5shot_aspp_ssp_final.pth',
        extend={'src_run_id': 'P1_LCSD_H_s5_seed0', 'ks': [1, 5, 10],
                'blocks': [5, 10, 15]},
        note='20 episodes at k=1/5/10 for the LCSD s=5 arm'),
]
# Insert after the A gate (so a broken A protocol stops before A s=5 trains) and
# before the A s=5 training, because a ~25 min evaluation is cheaper than 80 min
# of training and answers a currently unresolved claim.
_i = next(i for i, e in enumerate(PLAN) if e['run_id'] == 'P1_DeepCrack_A_s5_seed0')
PLAN[_i:_i] = EXTEND
ADDENDUM_C_RULES = {
    'why_more_episodes': 'Episode sampling depends only on (dataset, k, eval seed), '
                         'so four invocations with --seed 0/5/10/15 give 20 disjoint '
                         'episodes without touching test_ablation.py. No retraining.',
    'lcsd_slope_decision': 'The LCSD s=1 k=1 -> k=10 slope is reported as a real '
                           'decline only if its 95% interval excludes 0 with 20 '
                           'episodes; otherwise LCSD is written as "slope not '
                           'resolved", never as a reversal.',
    'lcsd_shift_decision': 'The +1.5 training-shot shift is reported as the largest '
                           'of the three datasets only if the narrower interval still '
                           'sits above the DeepCrack value.',
    'unchanged': 'Same checkpoints, same evaluator, same crop and resize. Only the '
                 'number of evaluation episodes increases, for LCSD only.',
}

# ---- addendum D: third CrackForest training seed ----------------------------
# Measured before registering this (2026-10-26 06:30):
#   DeepCrack went from "4/4 pairings positive, delta +0.36" at two training
#   seeds to "9 pairings spanning -0.21..+0.46, delta +0.17" at three. Two seeds
#   were not enough to see the collapse there, so two seeds are not enough to
#   certify the CrackForest reversal either, even though all four pairings are
#   negative today. CrackForest is also the cheap dataset: 45-50 min per run.
#   Same config as the existing runs, only the training seed changes (2).
ADDENDUM_D = [
    run('SV_CrackForest_H_s1_seed2', 'seed-variance', 'CrackForest', 'H', 1, 2, 1, H_FLAGS,
        note='third training seed for the CrackForest s=1 arm; makes the reversal '
             'testable with the same 3x3 rule used on DeepCrack'),
    run('SV_CrackForest_H_s5_seed2', 'seed-variance', 'CrackForest', 'H', 5, 2, 1, H_FLAGS,
        note='third training seed for the CrackForest s=5 arm'),
]
PLAN = PLAN + ADDENDUM_D
ADDENDUM_D_RULES = {
    'why_a_third_seed': 'DeepCrack looked seed-robust with two training seeds and '
                        'stopped looking so with three (+0.36 -> +0.17, 2 of 9 '
                        'pairings negative). The CrackForest reversal is currently '
                        '2 seeds per arm, so it gets the same third seed before any '
                        'claim about it is written.',
    'crackforest_seed_robust': 'The CrackForest reversal is called seed-robust only '
                               'if all 3x3 = 9 pairings at k=5 are negative AND the '
                               'minimum gap exceeds 2x the larger training-seed sd.',
    'if_it_fails': 'If any pairing turns positive or the gaps fall inside 2x sd, '
                   'CrackForest joins DeepCrack as an unresolved dataset and the '
                   'paper claim shrinks to "the training-side support budget is not '
                   'a reliable lever, and its sign is dataset-dependent at the '
                   'single-seed level".',
    'unchanged': 'Configs are replicas of the existing runs; only the training seed '
                 'changes to 2.',
}

# ---- addendum E: third LCSD training seed pair ------------------------------
# Registered 2026-10-26 11:25 local, before either run started, on the explicit
# instruction "你觉得哪个合适就做哪个 ... 严谨些".
# Measured before registering: LCSD k=5 (5 draws) s=1 = 56.29 / 59.20,
# s=5 = 57.90 / 58.02; delta +0.22 with pairings +1.61 / +1.73 / -1.30 / -1.18,
# s=1 spread 2.91. R8 therefore failed as "undecidable at two seeds". Two seeds
# cannot say whether 2.91 is a dataset property or one lucky draw, which is the
# softest joint in the paper's main claim, so the s=1 arm gets a third seed and
# the s=5 arm gets a second to keep the 3x3 symmetric (LCSD s=5 is the tight arm:
# the two seeds differ by 0.12, so the extra run there is cheap in risk, not free).
ADDENDUM_E = [
    run('SV_LCSD_H_s1_seed2', 'seed-variance', 'LCSD', 'H', 1, 2, 2, H_FLAGS,
        note='third training seed for the LCSD s=1 arm; turns the 2.91 two-point '
             'spread into a three-point range'),
    run('SV_LCSD_H_s5_seed2', 'seed-variance', 'LCSD', 'H', 5, 2, 2, H_FLAGS,
        note='third training seed for the LCSD s=5 arm; keeps the 3x3 pairing '
             'table symmetric'),
]
PLAN = PLAN + ADDENDUM_E
ADDENDUM_E_RULES = {
    'why_a_third_seed': 'The LCSD training-shot effect is undecidable at two seeds '
                        'because the s=1 arm alone spans 2.91 at k=5. A third s=1 '
                        'seed is the only way to tell a dataset-level training '
                        'instability from one high draw; the s=5 seed keeps the '
                        'pairing table square.',
    'lcsd_seed_robust': 'With 3 s=1 and 3 s=5 seeds the LCSD training-shot effect '
                        'is called decidable only if the smallest |pairing| at k=5 '
                        '(all 9 pairings) exceeds the s=1 spread (max - min over 3 '
                        'seeds). Otherwise report "undecidable at three seeds".',
    'spread_report': 'Report max-min and sd of the s=1 arm over 3 seeds, and say '
                     'explicitly whether seed 2 falls inside [56.29, 59.20]. If the '
                     'spread collapses below 0.5, report that the earlier 2.91 was a '
                     'two-point artefact and re-judge R8 with this registered rule '
                     'only; the test-side slope claim is unaffected either way.',
    'if_it_stays_wide': 'If the third seed lands inside the gap, the s=1 training '
                        'instability is a property of the dataset at 3 seeds and the '
                        'paper states it as a range, not a point.',
    'unchanged': 'Configs are replicas of the existing LCSD runs (n_class=2, 6000 '
                 'episodes, crop 256, same flags); only the training seed changes.',
}


BASE = {
    'episode': 6000, 'snapshot': 1000, 'crop': 256, 'batch': 1,
    'num_workers': 0, 'backbone': 'resnet50', 'fp16': False, 'loss': 'CE',
    'eval_resize': 256, 'eval_seeds': 5,
}
DATA_ROOTS = {
    'DeepCrack': './Datasets_CrackNex/DeepCrack',
    'CrackForest': './Datasets_CrackNex/CrackForest',
    'LCSD': './Datasets_CrackNex/LCSD',
}


def variant_tag(flags):
    parts = []
    if '--no-decomp' not in flags:
        parts.append('decomp')
    if '--no-aspp' not in flags:
        parts.append('aspp')
    if '--no-pfm' not in flags:
        parts.append('pfm')
    if '--no-ssp' not in flags:
        parts.append('ssp')
    return '_'.join(parts) if parts else 'baseline'


def out_dir_for(entry):
    return 'paper2/outdir/p1/%s/%s' % (entry['dataset'], entry['run_id'])


def ckpt_for(entry):
    if not entry['train']:
        return entry['ckpt']
    return os.path.join(out_dir_for(entry),
                        'resnet50_%ishot_%s_final.pth' % (entry['shot'], variant_tag(entry['flags'])))


def spec_for(entry):
    spec = dict(BASE)
    spec.update({
        'run_id': entry['run_id'],
        'dataset': entry['dataset'],
        'data_root': DATA_ROOTS[entry['dataset']],
        'shot': entry['shot'],
        'seed': entry['seed'],
        'n_class': entry['n_class'],
        'flags': entry['flags'],
        'out_dir': out_dir_for(entry),
        'note': entry['note'],
    })
    return spec


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


def git_hash():
    try:
        return subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'],
                                       cwd=REPO, stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return 'unknown'


def env_record():
    try:
        import torch
        return {'python': platform.python_version(), 'torch': torch.__version__,
                'cuda': torch.version.cuda,
                'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                'git': git_hash()}
    except Exception:
        return {'python': platform.python_version(), 'torch': None, 'git': git_hash()}


def write_plan():
    path = os.path.join(REPO, 'paper2', 'manifest', 'p1_plan.json')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # Per-run spec files are written here, before anything runs, so the exact
    # parameters of every job exist on disk even if the batch dies at run 3.
    spec_dir = os.path.join(REPO, 'paper2', 'manifest', 'specs')
    os.makedirs(spec_dir, exist_ok=True)
    for entry in PLAN:
        if entry['train']:
            with open(os.path.join(spec_dir, entry['run_id'] + '.json'), 'w') as f:
                json.dump(spec_for(entry), f, indent=2)
    payload = {
        'preregistered_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'env': env_record(),
        'base_config': BASE,
        'data_roots': DATA_ROOTS,
        'ks': KS,
        'runs': PLAN,
        'cut_runs': CUTS,
        'decision_rules': {
            'seed_variance': 'Report mean and range over 2 training seeds per arm; '
                             'a level shift smaller than the seed spread is not reportable.',
            'architecture_control': 'D s=5 at k=5 vs D s=1 at k=5 should move in the same '
                                    'direction as H; if it does not, the claim is H-specific.',
            'dataset_replication': 'CrackForest and LCSD s=5 must show a non-negative shift at '
                                   'k=5; the sign, not the size, is the replication criterion '
                                   '(CrackForest support pool = 11, LCSD val = 40).',
            'sanity': 'Every k=1 eval of an existing first-paper weight must reproduce the '
                      'published mean within 0.05 pp; deviations are protocol errors, not findings.',
        },
        'excluded': 'No P2 (mask quality) or P3 (fusion rules) runs in this batch; they need new '
                    'code in paper2/ and are launched separately.',
    }
    with open(path, 'w') as f:
        json.dump(payload, f, indent=2)
    print('[plan] preregistered ->', path)
    return path


def write_addendum_b():
    """Register addendum B (CrackForest s=1 seed + A control + LCSD seeds)."""
    path = os.path.join(REPO, 'paper2', 'manifest', 'p1_plan_addendum_b.json')
    if os.path.exists(path):
        print('[addendum-b] already preregistered ->', path)
        return path
    spec_dir = os.path.join(REPO, 'paper2', 'manifest', 'specs')
    os.makedirs(spec_dir, exist_ok=True)
    for entry in ADDENDUM_B:
        with open(os.path.join(spec_dir, entry['run_id'] + '.json'), 'w') as f:
            json.dump(spec_for(entry), f, indent=2)
    payload = {
        'preregistered_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'kind': 'addendum B (does not modify p1_plan.json or addendum_n3)',
        'parent_plan': ['paper2/manifest/p1_plan.json',
                        'paper2/manifest/p1_plan_addendum_n3.json'],
        'authorised_by': 'user instruction 2026-10-25: decide the remaining runs '
                         'myself and use the night',
        'measured_before_registration': {
            'CrackForest_k5': {'s1': [73.83], 's5': [73.38],
                               'note': 's=5 below s=1 at every k; s=1 has one seed'},
            'DeepCrack_k5': {'s1': [85.58, 85.78], 's5': [86.04, 86.04]},
            'D_s5_cut': 'peak reserved 3.895 GiB > 3.6 GiB rule, see p1_plan.json cut_runs',
            'A_s1_published': '81.46 +/- 0.42 (DeepCrack, 6k, paper Table 1)',
        },
        'base_config': BASE,
        'data_roots': DATA_ROOTS,
        'ks': KS,
        'runs': ADDENDUM_B,
        'decision_rules': ADDENDUM_B_RULES,
        'expected_cost_min': {'SV_CrackForest_H_s1_seed1': 45,
                              'EVAL_DeepCrack_A_s1': 20,
                              'P1_DeepCrack_A_s5_seed0': 75,
                              'SV_LCSD_H_s1_seed1': 50,
                              'SV_LCSD_H_s5_seed1': 100},
    }
    with open(path, 'w') as f:
        json.dump(payload, f, indent=2)
    print('[addendum-b] preregistered ->', path)
    return path


def write_addendum_d():
    """Register addendum D (third CrackForest training seed)."""
    path = os.path.join(REPO, 'paper2', 'manifest', 'p1_plan_addendum_d.json')
    if os.path.exists(path):
        print('[addendum-d] already preregistered ->', path)
        return path
    spec_dir = os.path.join(REPO, 'paper2', 'manifest', 'specs')
    os.makedirs(spec_dir, exist_ok=True)
    for entry in ADDENDUM_D:
        with open(os.path.join(spec_dir, entry['run_id'] + '.json'), 'w') as f:
            json.dump(spec_for(entry), f, indent=2)
    payload = {
        'preregistered_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'kind': 'addendum D (does not modify any earlier plan file)',
        'parent_plan': ['paper2/manifest/p1_plan.json',
                        'paper2/manifest/p1_plan_addendum_n3.json',
                        'paper2/manifest/p1_plan_addendum_b.json'],
        'authorised_by': 'user instruction 2026-10-25: decide the remaining runs '
                         'myself and use the night',
        'measured_before_registration': {
            'DeepCrack_n2_k5': {'s1': [85.58, 85.78], 's5': [86.04, 86.04],
                                'delta': 0.36, 'pairings': '4/4 positive'},
            'DeepCrack_n3_k5': {'s1': [85.58, 85.78, 85.90],
                                's5': [86.04, 86.04, 85.69],
                                'delta': 0.17,
                                'pairings': '-0.21..+0.46, 7/9 positive'},
            'CrackForest_n2_k5': {'s1': [73.83, 73.57], 's5': [73.38, 73.24],
                                  'delta': -0.39, 'pairings': '4/4 negative'},
        },
        'base_config': BASE,
        'data_roots': DATA_ROOTS,
        'ks': KS,
        'runs': ADDENDUM_D,
        'decision_rules': ADDENDUM_D_RULES,
        'expected_cost_min': {'SV_CrackForest_H_s1_seed2': 45,
                              'SV_CrackForest_H_s5_seed2': 50},
    }
    with open(path, 'w') as f:
        json.dump(payload, f, indent=2)
    print('[addendum-d] preregistered ->', path)
    return path


def write_addendum_e():
    """Register addendum E (third LCSD training seed pair)."""
    path = os.path.join(REPO, 'paper2', 'manifest', 'p1_plan_addendum_e.json')
    if os.path.exists(path):
        print('[addendum-e] already preregistered ->', path)
        return path
    spec_dir = os.path.join(REPO, 'paper2', 'manifest', 'specs')
    os.makedirs(spec_dir, exist_ok=True)
    for entry in ADDENDUM_E:
        with open(os.path.join(spec_dir, entry['run_id'] + '.json'), 'w') as f:
            json.dump(spec_for(entry), f, indent=2)
    payload = {
        'preregistered_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'kind': 'addendum E (does not modify any earlier plan file)',
        'parent_plan': ['paper2/manifest/p1_plan.json',
                        'paper2/manifest/p1_plan_addendum_n3.json',
                        'paper2/manifest/p1_plan_addendum_b.json',
                        'paper2/manifest/p1_plan_addendum_d.json'],
        'authorised_by': 'user instruction 2026-10-26: "你觉得哪个合适就做哪个，'
                         '现在时间还是比较充裕的，严谨些"',
        'measured_before_registration': {
            'LCSD_n2_k5': {'s1': [56.29, 59.20], 's5': [57.90, 58.02],
                           'delta_mean': 0.22,
                           'pairings': '+1.61 / +1.73 / -1.30 / -1.18',
                           's1_spread': 2.91, 's5_spread': 0.12,
                           'R8': 'FAIL, reported as undecidable at two seeds'},
        },
        'base_config': BASE,
        'data_roots': DATA_ROOTS,
        'ks': KS,
        'runs': ADDENDUM_E,
        'decision_rules': ADDENDUM_E_RULES,
        'expected_cost_min': {'SV_LCSD_H_s1_seed2': 50,
                              'SV_LCSD_H_s5_seed2': 100},
    }
    with open(path, 'w') as f:
        json.dump(payload, f, indent=2)
    print('[addendum-e] preregistered ->', path)
    return path


def write_addendum_c():
    """Register addendum C (20-episode LCSD evaluation)."""
    path = os.path.join(REPO, 'paper2', 'manifest', 'p1_plan_addendum_c.json')
    if os.path.exists(path):
        print('[addendum-c] already preregistered ->', path)
        return path
    payload = {
        'preregistered_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'kind': 'addendum C (evaluation only, no training)',
        'parent_plan': ['paper2/manifest/p1_plan.json',
                        'paper2/manifest/p1_plan_addendum_n3.json',
                        'paper2/manifest/p1_plan_addendum_b.json'],
        'authorised_by': 'user instruction 2026-10-25: decide the remaining runs '
                         'myself and use the night',
        'measured_before_registration': {
            'LCSD_delta_s5_minus_s1': {'k1': 1.78, 'k2': 1.67, 'k3': 1.63,
                                       'k5': 1.61, 'k10': 1.52},
            'LCSD_slope_k1_k10': {'s1': [-0.41, -1.67, 0.86],
                                  's5': [-0.67, -1.84, 0.50],
                                  'interval': 'non-paired 95%, 5 episodes'},
            'note': 'largest training-shot shift of the three datasets, but the '
                    'slope interval spans zero because LCSD episode variance is '
                    'about 0.9 pp versus 0.13 pp on DeepCrack at k=5',
        },
        'method': 'test_ablation.py is unchanged; four invocations with '
                  '--seed 0/5/10/15 (5 episodes each) give 20 disjoint episodes '
                  'because sampling is a function of (dataset, k, eval seed).',
        'runs': EXTEND,
        'ks': [1, 5, 10],
        'blocks': [5, 10, 15],
        'decision_rules': ADDENDUM_C_RULES,
        'expected_cost_min': 25,
    }
    with open(path, 'w') as f:
        json.dump(payload, f, indent=2)
    print('[addendum-c] preregistered ->', path)
    return path


def in_window(stop_after):
    """Whether a new item may start now.

    Night work (>= 20:00) is always allowed; in the morning nothing new may
    start after stop_after, so the card is free again when the user is up.
    """
    if not stop_after:
        return True
    hh, mm = [int(x) for x in stop_after.split(':')]
    now = time.localtime()
    cur = (now.tm_hour, now.tm_min)
    return cur < (hh, mm) or cur >= (20, 0)


def write_addendum():
    """Register the addendum runs without touching the original plan file."""
    path = os.path.join(REPO, 'paper2', 'manifest', 'p1_plan_addendum_n3.json')
    if os.path.exists(path):
        # Keep the registration timestamp from the first write: that is the
        # evidence the rules were fixed before any of these runs started.
        print('[addendum] already preregistered ->', path)
        return path
    spec_dir = os.path.join(REPO, 'paper2', 'manifest', 'specs')
    os.makedirs(spec_dir, exist_ok=True)
    for entry in ADDENDUM:
        with open(os.path.join(spec_dir, entry['run_id'] + '.json'), 'w') as f:
            json.dump(spec_for(entry), f, indent=2)
    payload = {
        'preregistered_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'kind': 'addendum (does not modify p1_plan.json)',
        'parent_plan': 'paper2/manifest/p1_plan.json',
        'authorised_by': 'user instruction 2026-10-25: fill the seed gap overnight '
                         'without asking again',
        'measured_before_registration': {
            'DeepCrack_k1_seed_spread': {'s1': [84.75, 85.27], 's5': [85.10, 85.00],
                                         'delta_range_over_4_pairings': [-0.27, 0.36]},
            'DeepCrack_k5': {'s1': [85.58, 85.78], 's5': [86.04, 86.04],
                             'delta_range_over_4_pairings': [0.26, 0.46]},
            'CrackForest_k5': {'s1': [73.83], 's5': [73.38], 'delta': -0.45},
        },
        'base_config': BASE,
        'data_roots': DATA_ROOTS,
        'ks': KS,
        'runs': ADDENDUM,
        'decision_rules': ADDENDUM_RULES,
    }
    with open(path, 'w') as f:
        json.dump(payload, f, indent=2)
    print('[addendum] preregistered ->', path)
    return path


def recorded_ids():
    jl = os.path.join(REPO, 'paper2', 'manifest', 'runs.jsonl')
    ids = {}
    if not os.path.exists(jl):
        return ids
    with open(jl) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except ValueError:
                continue
            ids.setdefault(d.get('run_id'), set()).add(d.get('status'))
    return ids


def wait_for(run_ids, timeout_min, poll_s=30):
    """Block until every run_id has at least one record, or give up.

    Records are appended only after a run finishes, so their presence is a
    stronger signal than process state: it means the GPU work is done.
    Giving up (rather than starting anyway) avoids two trainings colliding
    on a 4 GiB card.
    """
    t0 = time.time()
    while True:
        ids = recorded_ids()
        missing = [r for r in run_ids if r not in ids]
        if not missing:
            print('[wait] all %d predecessor runs recorded; starting in 45 s'
                  % len(run_ids), flush=True)
            # Grace period: the finishing batch still appends checksums and
            # rewrites runs.csv after its last record. Do not write those same
            # files at the same moment.
            time.sleep(45)
            return True
        if (time.time() - t0) / 60.0 > timeout_min:
            print('[wait] TIMEOUT after %d min; still missing %s -> not starting'
                  % (timeout_min, ','.join(missing)), flush=True)
            return False
        print('[wait] %s still pending (%d min elapsed)'
              % (','.join(missing), int((time.time() - t0) / 60)), flush=True)
        time.sleep(poll_s)


def record_path(run_id, kind):    return os.path.join(REPO, 'paper2', 'manifest', 'records', '%s.%s.json' % (run_id, kind))


def load_record(run_id, kind):
    p = record_path(run_id, kind)
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def run_train(entry, dry=False):
    spec = spec_for(entry)
    spec_path = os.path.join(REPO, 'paper2', 'manifest', 'specs', entry['run_id'] + '.json')
    os.makedirs(os.path.dirname(spec_path), exist_ok=True)
    with open(spec_path, 'w') as f:
        json.dump(spec, f, indent=2)

    log = os.path.join(REPO, 'paper2', 'logs', 'p1', entry['run_id'] + '.log')
    os.makedirs(os.path.dirname(log), exist_ok=True)
    pre_log = log.replace('.log', '.preflight.log')

    if dry:
        print('[dry] would train', entry['run_id'])
        return 'dry'

    # pre-flight: 2 iterations, throwaway out-dir. Catches OOM/config errors in ~30 s.
    pf_rec = load_record(entry['run_id'], 'preflight')
    if not (pf_rec and pf_rec.get('status') == 'ok'):
        print('[pre ]', entry['run_id'])
        with open(pre_log, 'w') as fh:
            subprocess.run([PY, '-u', 'paper2/scripts/run_one_training.py',
                            '--spec', spec_path, '--preflight'],
                           cwd=REPO, stdout=fh, stderr=subprocess.STDOUT)
        pf_rec = load_record(entry['run_id'], 'preflight')
        if not (pf_rec and pf_rec.get('status') == 'ok'):
            print('[FAIL pre]', entry['run_id'], 'see', pre_log)
            return 'failed-preflight'
        peak = pf_rec.get('peak_reserved_gib')
        if peak is not None and peak > 3.6:
            print('[FAIL pre]', entry['run_id'], 'peak reserved %.2f GiB > 3.6' % peak)
            return 'failed-vram'

    print('[train]', entry['run_id'], '->', log, flush=True)
    with open(log, 'w') as fh:
        subprocess.run([PY, '-u', 'paper2/scripts/run_one_training.py', '--spec', spec_path],
                       cwd=REPO, stdout=fh, stderr=subprocess.STDOUT)
    rec = load_record(entry['run_id'], 'train')
    return rec.get('status', 'failed') if rec else 'failed'


def run_extend(entry, dry=False):
    """Extend an existing checkpoint's evaluation to 20 episodes (addendum C)."""
    ext = entry['extend']
    log = os.path.join(REPO, 'paper2', 'logs', 'p1', entry['run_id'] + '.log')
    os.makedirs(os.path.dirname(log), exist_ok=True)
    argv = [PY, '-u', 'paper2/scripts/extend_eval_episodes.py',
            '--ckpt', entry['ckpt'],
            '--dataset', entry['dataset'],
            '--run-id', ext['src_run_id'],
            '--n-class', str(entry['n_class']),
            '--ks', ','.join(str(k) for k in ext['ks']),
            '--blocks', ','.join(str(b) for b in ext['blocks'])] + entry['eval_flags']
    if dry:
        print('[dry]', ' '.join(argv))
        return []
    print('[extend]', entry['run_id'], '->', log, flush=True)
    with open(log, 'w') as fh:
        subprocess.run(argv, cwd=REPO, stdout=fh, stderr=subprocess.STDOUT)
    got = []
    for k in ext['ks']:
        p = os.path.join(REPO, 'paper2', 'results', 'p1',
                         ext['src_run_id'] + '_ep20', 'k%d' % k, 'summary.json')
        if not os.path.exists(p):
            print('[FAIL extend] missing', p)
            continue
        with open(p) as f:
            d = json.load(f)
        got.append({'k': k, 'mean': d['mean_miou'], 'std': d['std_miou'],
                    'per_seed': d['per_seed_miou'],
                    'summary': os.path.relpath(p, REPO).replace('\\', '/')})
    return got


def run_evals(entry, dry=False):
    ckpt = ckpt_for(entry)
    if not os.path.exists(os.path.join(REPO, ckpt)):
        print('[FAIL eval] missing checkpoint', ckpt)
        return []
    got = []
    for k in KS:
        out = 'paper2/results/p1/%s/k%d' % (entry['run_id'], k)
        summary = os.path.join(REPO, out, 'summary.json')
        if os.path.exists(summary):
            with open(summary) as f:
                d = json.load(f)
            got.append({'k': k, 'mean': d['mean_miou'], 'std': d['std_miou'],
                        'per_seed': d['per_seed_miou'], 'summary': out + '/summary.json'})
            print('[skip eval] %s k=%d (exists)' % (entry['run_id'], k))
            continue
        if dry:
            continue
        log = os.path.join(REPO, 'paper2', 'logs', 'p1', '%s_k%d.eval.log' % (entry['run_id'], k))
        argv = [PY, '-u', 'test_ablation.py',
                '--data-root', DATA_ROOTS[entry['dataset']],
                '--dataset', entry['dataset'],
                '--backbone', 'resnet50',
                '--shot', str(k),
                '--seed', '0',
                '--n-class', str(entry['n_class']),
                '--path', ckpt,
                '--savepath', out,
                '--eval-resize', '256',
                '--num-workers', '0'] + entry['eval_flags']
        print('[eval ] %s k=%d' % (entry['run_id'], k), flush=True)
        with open(log, 'w') as fh:
            rc = subprocess.run(argv, cwd=REPO, stdout=fh, stderr=subprocess.STDOUT).returncode
        if rc != 0 or not os.path.exists(summary):
            print('[FAIL eval] %s k=%d rc=%d see %s' % (entry['run_id'], k, rc, log))
            continue
        with open(summary) as f:
            d = json.load(f)
        got.append({'k': k, 'mean': d['mean_miou'], 'std': d['std_miou'],
                    'per_seed': d['per_seed_miou'], 'summary': out + '/summary.json'})
    return got


def append_record(row):
    jl = os.path.join(REPO, 'paper2', 'manifest', 'runs.jsonl')
    # Restarting a batch re-walks runs that are already done; do not append a
    # second identical row for them.
    if os.path.exists(jl):
        with open(jl) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                if all(d.get(k) == row.get(k) for k in
                       ('run_id', 'test_k', 'status', 'mean_miou')):
                    return
    with open(jl, 'a') as f:
        f.write(json.dumps(row, ensure_ascii=False) + '\n')
    rewrite_csv()


def rewrite_csv():
    jl = os.path.join(REPO, 'paper2', 'manifest', 'runs.jsonl')
    if not os.path.exists(jl):
        return
    rows = [json.loads(l) for l in open(jl) if l.strip()]
    keys = ['run_id', 'stage', 'dataset', 'arm', 'train_shot', 'train_seed',
            'test_k', 'mean_miou', 'std_miou', 'wall_min', 'peak_reserved_gib',
            'ckpt_sha256', 'ckpt', 'status', 'recorded_utc']
    with open(os.path.join(REPO, 'paper2', 'manifest', 'runs.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def append_checksums(paths):
    p = os.path.join(REPO, 'paper2', 'manifest', 'checksums.txt')
    with open(p, 'a') as f:
        for path, digest, size in paths:
            f.write('%s  %d  %s\n' % (digest, size, path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--addendum', action='store_true',
                    help='register/run only the seed addendum, leaving p1_plan.json intact')
    ap.add_argument('--addendum2', action='store_true',
                    help='register/run addendum B (CrackForest s=1 seed, A control, LCSD seeds)')
    ap.add_argument('--addendum3', action='store_true',
                    help='register/run addendum C (20-episode LCSD evaluation)')
    ap.add_argument('--addendum4', action='store_true',
                    help='register/run addendum D (third CrackForest training seed)')
    ap.add_argument('--addendum5', action='store_true',
                    help='register/run addendum E (third LCSD training seed pair)')
    ap.add_argument('--stop-after', default=None,
                    help='HH:MM; in the morning, start nothing new after this time')
    ap.add_argument('--wait-for', default=None,
                    help='comma-separated run ids that must have records before starting')
    ap.add_argument('--wait-timeout-min', type=int, default=240)
    ap.add_argument('--only', default=None,
                    help='comma-separated run ids; execute only these, still in plan order. '
                         'Use to run the tail of the queue in a separate process after the '
                         'main batch exits, without re-walking everything.')
    args = ap.parse_args()
    os.chdir(REPO)
    if args.wait_for:
        ids = [x for x in args.wait_for.split(',') if x]
        if not wait_for(ids, args.wait_timeout_min):
            return
    if args.addendum:
        write_addendum()
    elif args.addendum2:
        write_addendum_b()
    elif args.addendum3:
        write_addendum_c()
    elif args.addendum4:
        write_addendum_d()
    elif args.addendum5:
        write_addendum_e()
    else:
        write_plan()
    if args.dry_run:
        for e in PLAN:
            print('[dry]', e['run_id'], 'ckpt=', ckpt_for(e))
        return

    only = set(x for x in (args.only or '').split(',') if x)
    if only:
        missing = only - set(e['run_id'] for e in PLAN)
        if missing:
            print('[FAIL] --only names not in PLAN:', sorted(missing))
            return
        print('[only] %d of %d runs selected' % (len(only), len(PLAN)), flush=True)

    checksums = []
    for entry in PLAN:
        if only and entry['run_id'] not in only:
            continue
        if not in_window(args.stop_after):
            print('\n[defer] %s (clock past --stop-after %s)'
                  % (entry['run_id'], args.stop_after), flush=True)
            continue
        print('\n===== %s (%s) =====' % (entry['run_id'], entry['stage']), flush=True)
        status = 'eval-only'
        wall = peak = None
        if entry['train']:
            rec = load_record(entry['run_id'], 'train')
            if rec and rec.get('status') == 'ok' and os.path.exists(os.path.join(REPO, ckpt_for(entry))):
                print('[skip train] record says ok')
                status, wall, peak = 'ok', rec.get('wall_min'), rec.get('peak_reserved_gib')
            else:
                status = run_train(entry)
                rec = load_record(entry['run_id'], 'train') or {}
                wall, peak = rec.get('wall_min'), rec.get('peak_reserved_gib')
            if status != 'ok':
                append_record({'run_id': entry['run_id'], 'stage': entry['stage'],
                               'dataset': entry['dataset'], 'arm': entry['arm'],
                               'train_shot': entry['shot'], 'train_seed': entry['seed'],
                               'status': status, 'wall_min': wall,
                               'peak_reserved_gib': peak,
                               'recorded_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})
                continue

        ckpt = ckpt_for(entry)
        ckpt_abs = os.path.join(REPO, ckpt)
        digest = size = None
        if os.path.exists(ckpt_abs):
            digest, size = sha256(ckpt_abs), os.path.getsize(ckpt_abs)
            checksums.append((ckpt, digest, size))

        got = run_extend(entry) if entry.get('extend') else run_evals(entry)
        if not got:
            append_record({'run_id': entry['run_id'], 'stage': entry['stage'],
                           'dataset': entry['dataset'], 'arm': entry['arm'],
                           'train_shot': entry['shot'], 'train_seed': entry['seed'],
                           'status': 'eval-missing', 'ckpt': ckpt, 'ckpt_sha256': digest,
                           'wall_min': wall, 'peak_reserved_gib': peak,
                           'recorded_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})
            continue

        for g in got:
            append_record({
                'run_id': entry['run_id'], 'stage': entry['stage'],
                'dataset': entry['dataset'], 'arm': entry['arm'],
                'train_shot': entry['shot'], 'train_seed': entry['seed'],
                'test_k': g['k'], 'mean_miou': g['mean'], 'std_miou': g['std'],
                'per_seed': g['per_seed'], 'summary': g['summary'],
                'wall_min': wall, 'peak_reserved_gib': peak,
                'ckpt': ckpt, 'ckpt_sha256': digest, 'ckpt_bytes': size,
                'status': status,
                'recorded_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            })
        print('[done ] %s: %s' % (entry['run_id'],
                                  ', '.join('k%d=%.2f' % (g['k'], g['mean']) for g in got)))

    if checksums:
        append_checksums(checksums)
    print('\nP1 batch finished. See paper2/manifest/runs.csv')


if __name__ == '__main__':
    main()
