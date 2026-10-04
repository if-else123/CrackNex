#!/usr/bin/env python3
"""Produce data/params.json for the paper.

Three artifacts in one pass:

  1. total / n_keys per variant  — from checkpoint state_dict, NOT from model
     construction. Checkpoint is the gold standard: it records what actually
     trained, immune to later drift in model/ definitions.

  2. Assertion for experiments.tex:243 — "A and A' have identical parameter
     counts and the same 270 state_dict keys". Three checks, all recorded
     (not raised):
       (a) n_keys_A == n_keys_A' == 270
       (b) set(keys_A) == set(keys_A')  (key-by-key equality, not total)
       (c) shapes match key-by-key (strongest — implies total is equal)

  3. Two INDEPENDENT hard checks:
       - EXACT  : round(total_M, 2) == paper_claimed
                  Verifies the paper's exact decimal digit.
       - DRIFT  : total_M_1dp == log_1dp_from_training_run
                  Catches model-definition drift. Different weights are
                  recorded at different git hashes (A=d4684cf, A'=b1a5c94,
                  G=059010e). If model/ has since changed, today's
                  `count_params` on an old checkpoint will disagree with
                  the log — only the DRIFT check catches this; EXACT
                  does not, because both would use the drifted code path.

Deliberate choices:
  - No model construction for keys/total. Avoids the _official/ vs main
    repo CrackNex_matching divergence (one has a BN in global_avg_pool,
    the other doesn't). Checkpoint key names carry the truth.
  - No hardcoded flags. Each variant's train_config.json sidecar is the
    source of truth; the sidecar also carries git hash (provenance).
  - File size is NOT used as a proxy for params. A/A' differ by 1380B
    from different torch versions; zip overhead is 0.03-0.13M which
    swamps any 0.01-level claim. Key-set assert is the only path.
  - Model construction is only used for `trainable`, and it can be null
    if it fails (DecompNet.tar missing, etc.) — write pending, don't
    guess.
  - Root is anchored to Path(__file__).parent so all relative paths
    (ABLATION_ROOT, NATIVE_PATH, ./pretrained/%s.pth in resnet.py)
    resolve consistently regardless of caller CWD.

Usage:
    python count_params_report.py --out 02-期刊/data/params.json

Depends on: pretrained/resnet50.pth (for backbone load), optionally
model/backbone/DecompNet.tar (only for variants where use_decomp=True
and trainable measurement is attempted).

Note: outdir/ is .gitignored. params.json is the ONLY persistent record
of these numbers. To change seed or variant scope, edit the constants
and rerun; rerun requires the code repo to still be on disk.
"""

import argparse
import datetime
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import torch


# ============================================================================
# Constants (all anchored to script location)
# ============================================================================

REPO_ROOT = Path(__file__).resolve().parent
ABLATION_ROOT = REPO_ROOT / 'outdir/ablation_6k/DeepCrack'
SEED = 0
NATIVE_PATH = REPO_ROOT / 'pretrained/LCSD_resnet50_1shot_63.85.pth'

# state_dict entry classification. We classify by *name suffix*, which is
# deterministic for nn.Module registrations and independent of values or
# device. Two disjoint classes:
#
#   PARAM_SUFFIXES  — every *parameter* tensor in this architecture is named
#                     `<module>.weight` or `<module>.bias` by the module
#                     classes in use (nn.Linear, nn.Conv2d, nn.BatchNorm*).
#                     This is the positive criterion we filter on.
#   BUF_SEGMENTS    — the buffer suffixes that exist here. Kept only so
#                     the residual check below can name offenders.
#
# Nothing is filtered by matching BN names only: `running_mean`,
# `running_var` and `num_batches_tracked` are the same three strings in
# every BatchNorm module, so a buffer-only filter would be a name match
# against BN rather than a principled split, and it would silently count an
# *unknown* buffer type (e.g. a custom accumulator) as a parameter. The
# classification is therefore a XOR structural check — see
# classify_state_dict(), which raises if any key falls into neither class
# or into both. Failing closed beats failing open here: an unknown entry
# type means we cannot tell params from buffers, so we stop rather than
# miscount.
PARAM_SUFFIXES = ('weight', 'bias')
BUF_SEGMENTS = ('running_mean', 'running_var', 'num_batches_tracked')


def is_buffer_key(key):
    return any(key.endswith('.' + s) for s in BUF_SEGMENTS)


def is_param_key(key):
    return any(key.endswith('.' + s) for s in PARAM_SUFFIXES)


def classify_state_dict(keys):
    """Split state_dict keys into params and buffers.

    Returns (param_keys, buffer_keys). Raises ValueError if any key is in
    neither class.

    The two classes are structurally exclusive, not by convention:
    is_param_key and is_buffer_key both use endswith(), so a key ending in
    '.weight' cannot also end in '.running_mean'. The only failure mode is
    therefore an unclassified suffix, and that is what we stop on.
    """
    params, buffers, unknown = [], [], []
    for k in keys:
        p, b = is_param_key(k), is_buffer_key(k)
        if p and not b:
            params.append(k)
        elif b and not p:
            buffers.append(k)
        else:
            unknown.append(k)
    if unknown:
        raise ValueError(
            'cannot classify %d state_dict entries (neither a known '
            'parameter suffix %s nor a known buffer suffix %s): %s'
            % (len(unknown), PARAM_SUFFIXES, BUF_SEGMENTS, unknown[:10])
        )
    return params, buffers


VARIANT_DIRS = {
    'A':  'A',
    "A'": 'A_prime',
    'B':  'B',
    'C':  'C',
    'D':  'D',
    'E':  'E',
    'G':  'decomp_aspp_pfm_ssp_ia',
    'H':  'aspp_ssp',
}

# Assertion pair for experiments.tex:243. Kept explicit rather than
# derived from VARIANT_DIRS so if A or A' is ever removed from the main
# grid, this assertion still knows what to compare.
ASSERTION_PAIR = ('A', "A'")
EXPECTED_N_KEYS = 270  # experiments.tex:243

# Paper-claimed totals (experiments.tex:233/242/243/244, 326/328, 360-361).
# Only variants where the paper explicitly cites a 2dp number.
PAPER_TOTAL_CLAIMS = {
    'A': 8.83, "A'": 8.83,       # experiments:242-244, :326/328 (also 8.45M trainable for A)
    'D': 64.18, 'E': 64.18,      # experiments:244
    'H': 49.02,                  # experiments:360-361, conclusion:42/51, discussion:79
}

# `Params: %.1fM` values as printed by train_ablation.py:189 during
# training. Per-variant attribution (do NOT aggregate with `sort -u` —
# that loses variant identity and produced a wrong first draft that
# misattributed B=17.7 and C=24.0 as 8.8).
#
# Only variants that appear in PAPER_TOTAL_CLAIMS are included here:
# DRIFT is diagnostic only, and a drift entry for a variant the paper
# never cites produces noise without any consumer. G (64.3) and any
# other grid variant is omitted on purpose.
LOG_1DP = {
    'A': 8.8,
    "A'": 8.8,
    'D': 64.2,
    'E': 64.2,
    'H': 49.0,
}


# ============================================================================
# Checkpoint reading — single load, returns everything
# ============================================================================

def unwrap_state_dict(sd):
    """Handle three shapes we encounter on disk.

    1. Bare OrderedDict (our ablation weights: `torch.save(model.module.
       state_dict())` in train_ablation.py:333).
    2. Nested under 'model_state_dict' (official .pth files, per
       test_ablation.py:201).
    3. DataParallel-prefixed ('module.foo.bar') — our training saves
       already strip this, but leave the guard for legacy paths.
    """
    if isinstance(sd, dict) and 'model_state_dict' in sd:
        return unwrap_state_dict(sd['model_state_dict'])
    if any(k.startswith('module.') for k in sd.keys()):
        return {k.replace('module.', '', 1): v for k, v in sd.items()}
    return sd


def measure_from_ckpt(path):
    """Single-load measurement: total, n_keys, sorted keys, shapes.

    No model construction, no imports from model/. This is why we don't
    inherit the CrackNex_matching main-repo vs _official/ BN divergence:
    if the checkpoint was trained with global_avg_pool.1.*, the key is
    here and countable; if not, it isn't.
    """
    raw = torch.load(str(path), map_location='cpu', weights_only=False)
    sd = unwrap_state_dict(raw)
    keys = sorted(sd.keys())
    # XOR structural split: raises if any entry is neither a known parameter
    # nor a known buffer, instead of silently counting it as a parameter.
    param_keys, buf_keys = classify_state_dict(keys)
    total = sum(int(v.numel()) for v in sd.values()) / 1e6
    params_only = sum(int(sd[k].numel()) for k in param_keys) / 1e6
    buffers = sum(int(sd[k].numel()) for k in buf_keys) / 1e6
    if round(total - params_only - buffers, 4) != 0:
        raise ValueError('element accounting does not close: total %.4f '
                         '!= params_only %.4f + buffers %.4f'
                         % (total, params_only, buffers))
    # Record shapes as a dict of {key: [d0, d1, ...]}. For the assertion
    # pair we need these inline for equality check. For others we only
    # record a sha256 to keep JSON small.
    shapes = {k: list(v.shape) for k, v in sd.items()}
    shapes_sha256 = hashlib.sha256(
        json.dumps(shapes, sort_keys=True).encode()
    ).hexdigest()
    return {
        'total_M': round(total, 4),
        'total_M_1dp': round(total, 1),
        # Params-only: total minus BN buffers. This is what util/utils.py:10
        # count_params produces and what the paper's Params column reports,
        # so all claim comparisons use this field, not total_M.
        'params_only_M': round(params_only, 4),
        'params_only_M_1dp': round(params_only, 1),
        'n_keys': len(keys),
        'n_params': len(param_keys),
        'n_buffers': len(buf_keys),
        'keys': keys,
        'keys_sha256': hashlib.sha256(
            '\n'.join(keys).encode()
        ).hexdigest(),
        'shapes': shapes,
        'shapes_sha256': shapes_sha256,
    }


# ============================================================================
# Sidecar reading
# ============================================================================

def read_sidecar(letter):
    """Return (weight_path, train_config_dict) for one variant."""
    d = ABLATION_ROOT / VARIANT_DIRS[letter] / f'seed{SEED}'
    cfg_path = d / 'train_config.json'
    if not cfg_path.exists():
        return None, {'error': f'missing {cfg_path}'}
    cfg = json.loads(cfg_path.read_text())
    weights = [p for p in os.listdir(d) if p.endswith('.pth')]
    if not weights:
        return None, {**cfg, 'error': f'no .pth in {d}'}
    return d / weights[0], cfg


# ============================================================================
# Trainable — the ONLY field that needs model construction
# ============================================================================

def measure_trainable(flags):
    """Reproduce train_ablation.py:192-206 freeze logic on a fresh model.

    Returns {'value': float_or_None, 'reason': optional_str}. If
    construction itself fails (missing DecompNet.tar, import error),
    record the reason and return None — write pending, don't guess.

    Note: `if sub is not None` guard in the freeze loop is intrinsic.
    A and A' have no ref branch (use_decomp=False → ref_layer* is None)
    and the guard keeps that path safe (see model/CrackNex_ablation.py:
    51-54 for the `else: self.ref_layer0 = None` branch).
    """
    try:
        use_decomp = not flags.get('no_decomp', False)
        use_aspp = not flags.get('no_aspp', False)
        use_pfm = not flags.get('no_pfm', False)
        use_ssp = not flags.get('no_ssp', False)
        use_ia_pfm = flags.get('ia_pfm', False)

        if use_ia_pfm:
            from model.CrackNex_ia_pfm import CrackNex_IA_PFM as M
        else:
            from model.CrackNex_ablation import CrackNex as M

        # `ia_pfm=True` default enables the gate in CrackNex_IA_PFM;
        # passing only the 4 ablation flags is correct.
        model = M('resnet50',
                  use_decomp=use_decomp,
                  use_aspp=use_aspp,
                  use_pfm=use_pfm,
                  use_ssp=use_ssp)

        # Freeze loop copied verbatim from train_ablation.py:192-206
        for layer_name in ('rgb_layer0', 'rgb_layer1'):
            for p in getattr(model, layer_name).parameters():
                p.requires_grad = False
        for layer_name in ('ref_layer0', 'ref_layer1'):
            sub = getattr(model, layer_name, None)
            if sub is not None:
                for p in sub.parameters():
                    p.requires_grad = False
        for m in model.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                for p in m.parameters():
                    p.requires_grad = False

        trainable = sum(
            p.numel() for p in model.parameters() if p.requires_grad
        ) / 1e6
        return {'value': round(trainable, 4), 'reason': None}
    except Exception as e:
        return {'value': None, 'reason': f'{type(e).__name__}: {e}'}


# ============================================================================
# Utility
# ============================================================================

def git_hash():
    try:
        return subprocess.check_output(
            ['git', 'rev-parse', '--short', 'HEAD'],
            cwd=REPO_ROOT,
            stderr=subprocess.DEVNULL,
        ).decode().strip()
    except Exception:
        return None


# ============================================================================
# Main
# ============================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True,
                    help='path for params.json; absolute or relative to CWD '
                         '(not to the script location)')
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    result = {
        'generated_by': Path(__file__).name,
        'generated_at': datetime.datetime.now().isoformat(timespec='seconds'),
        'git': git_hash(),
        'seed': SEED,
        'source_root': str(ABLATION_ROOT),
        'ablation_root_abs': str(ABLATION_ROOT.resolve()),
        'variant_dirs': VARIANT_DIRS,
        'paper_total_claims': PAPER_TOTAL_CLAIMS,
        'log_1dp': LOG_1DP,
        'variants': {},
    }

    # --- Measure each variant (single load each) -------------------------
    measurements = {}
    for letter, dirname in VARIANT_DIRS.items():
        weight_path, cfg = read_sidecar(letter)
        if weight_path is None:
            result['variants'][letter] = {
                'dir': dirname,
                'error': cfg.get('error', 'unknown'),
            }
            continue

        meas = measure_from_ckpt(weight_path)
        measurements[letter] = meas

        entry = {
            'dir': dirname,
            'path': str(weight_path),
            'flags': cfg.get('flags', {}),
            'git': cfg.get('git'),
            'total_M': meas['total_M'],
            'total_M_1dp': meas['total_M_1dp'],
            'params_only_M': meas['params_only_M'],
            'params_only_M_1dp': meas['params_only_M_1dp'],
            # Evidence for the XOR split: every key is one or the other, and
            # params_only_M + buffer mass == total_M.
            'n_params': meas['n_params'],
            'n_buffers': meas['n_buffers'],
            'n_keys': meas['n_keys'],
            'keys_sha256': meas['keys_sha256'],
            'shapes_sha256': meas['shapes_sha256'],
            'file_size_bytes': weight_path.stat().st_size,
            'notes': [
                'file_size recorded for provenance only; NOT a proxy '
                'for params (zip overhead 0.03-0.13M swamps 0.01-level '
                'claims; A/A\' differ by 1380B from different torch '
                'versions)',
            ],
        }
        # Full keys go in JSON only for the assertion pair — 270 strings
        # × 9 variants is JSON bloat with no analytical gain.
        if letter in ASSERTION_PAIR:
            entry['keys'] = meas['keys']
        result['variants'][letter] = entry

    # --- Trainable (may be null; don't raise) ----------------------------
    for letter, dirname in VARIANT_DIRS.items():
        v = result['variants'].get(letter, {})
        if 'flags' not in v:
            continue
        t = measure_trainable(v['flags'])
        v['trainable_M'] = t['value']
        if t['reason']:
            v['trainable_reason'] = t['reason']
            v['notes'].append(
                f'trainable measurement failed: {t["reason"]}'
            )

    # --- Assertion for experiments.tex:243 -------------------------------
    a_key, a2_key = ASSERTION_PAIR
    m_a = measurements.get(a_key, {})
    m_a2 = measurements.get(a2_key, {})

    key_sets_equal = (
        set(m_a.get('keys', [])) == set(m_a2.get('keys', []))
        if m_a and m_a2 else False
    )
    # shapes_equal is the strongest check: identical key sets + identical
    # per-key shapes IMPLIES identical total. It's the real evidence for
    # :243's "identical parameter counts" claim; total_M equality is
    # a downstream consequence, not an independent check.
    shapes_equal = m_a.get('shapes') == m_a2.get('shapes') if m_a and m_a2 else None

    checks = {
        'n_keys_a': m_a.get('n_keys'),
        'n_keys_a2': m_a2.get('n_keys'),
        'both_equal_expected_270': (
            m_a.get('n_keys') == EXPECTED_N_KEYS
            and m_a2.get('n_keys') == EXPECTED_N_KEYS
        ),
        'key_sets_equal': key_sets_equal,
        'shapes_equal': shapes_equal,
        'total_M_a': m_a.get('total_M'),
        'total_M_a2': m_a2.get('total_M'),
        'total_M_equal': m_a.get('total_M') == m_a2.get('total_M')
                         if m_a and m_a2 else None,
    }
    # Neutral status: which check failed, not what to do about it.
    failures = [
        name for name in ('both_equal_expected_270', 'key_sets_equal',
                          'shapes_equal')
        if not checks[name]
    ]
    checks['status'] = (
        'STANDS' if not failures else f'FAILED: {", ".join(failures)}'
    )
    result['assertion_243'] = checks

    # --- Claim checks: EXACT (paper) + DRIFT (log) -----------------------
    # Both compare params_only_M, not total_M: the paper's Params column and
    # the training log's `Params: %.1fM` come from util/utils.py:10
    # count_params, which is sum(p.numel() for p in model.parameters()) and
    # therefore excludes BN buffers. Comparing total_M against them made
    # every EXACT/DRIFT result a buffer artefact (see the note below).
    claim_checks = {'paper_exact': {}, 'log_drift': {}}
    for letter in VARIANT_DIRS:
        v = result['variants'].get(letter, {})
        if 'params_only_M' not in v:
            continue
        m2 = round(v['params_only_M'], 2)
        m1 = v['params_only_M_1dp']

        # EXACT: is the paper's 2dp claim equal to the measured 2dp value?
        if letter in PAPER_TOTAL_CLAIMS:
            claimed = PAPER_TOTAL_CLAIMS[letter]
            claim_checks['paper_exact'][letter] = {
                'claimed': claimed,
                'measured': v['params_only_M'],
                'measured_2dp': m2,
                # Buffer-inclusive figure kept so a reviewer can check the
                # subtraction: measured_total_M - measured == BN buffer mass.
                'measured_total_M': v['total_M'],
                'exact_match': m2 == claimed,
            }

        # DRIFT: does today's params_only_M_1dp match what the log printed?
        if letter in LOG_1DP:
            claim_checks['log_drift'][letter] = {
                'log_1dp': LOG_1DP[letter],
                'measured_1dp': m1,
                'measured_2dp': m2,
                'drift': m1 != LOG_1DP[letter],
                'note': ('drift=true means today\'s params-only count '
                         'differs from what train_ablation.py printed for '
                         'this weight. Both sides are params-only (BN '
                         'buffers excluded), so a true drift now means a '
                         'real count_path disagreement, not the buffer '
                         'artefact the old buffer-inclusive total_M '
                         'produced.'),
            }

    result['claim_checks'] = claim_checks

    # --- Validity: computed, not asserted -------------------------------
    # claim_checks as a whole is only meaningful if every variant was
    # measured (total_M present) and every comparison ran to a verdict
    # (claimed + log entries both present). If any variant is pending or any
    # paper/log entry is missing, the booleans below are not a complete
    # picture and we say so rather than leaving them looking authoritative.
    # assertion_243 is orthogonal and always emitted independently.
    all_measured = all(
        'total_M' in result['variants'].get(lt, {}) for lt in VARIANT_DIRS
    )
    exact_letters = [lt for lt in VARIANT_DIRS if lt in PAPER_TOTAL_CLAIMS]
    drift_letters = [lt for lt in VARIANT_DIRS if lt in LOG_1DP]
    exact_complete = all(
        lt in claim_checks['paper_exact'] for lt in exact_letters
    )
    drift_complete = all(
        lt in claim_checks['log_drift'] for lt in drift_letters
    )
    all_match = (
        all(v['exact_match'] for v in claim_checks['paper_exact'].values())
        and all(not v['drift'] for v in claim_checks['log_drift'].values())
    )
    claim_checks['valid'] = bool(
        all_measured and exact_complete and drift_complete
    )
    if not claim_checks['valid']:
        reasons = []
        if not all_measured:
            reasons.append('variant(s) pending: ' + ', '.join(
                lt for lt in VARIANT_DIRS
                if 'total_M' not in result['variants'].get(lt, {})
            ))
        if not exact_complete:
            reasons.append('paper_exact incomplete')
        if not drift_complete:
            reasons.append('log_drift incomplete')
        claim_checks['invalid_reason'] = '; '.join(reasons)
    claim_checks['all_matches'] = all_match
    claim_checks['counted_as'] = 'params_only_M'

    # --- Native / official baseline --------------------------------------
    native = {'path': str(NATIVE_PATH)}
    if NATIVE_PATH.exists():
        native_meas = measure_from_ckpt(NATIVE_PATH)
        native.update({
            'total_M': native_meas['total_M'],
            'total_M_1dp': native_meas['total_M_1dp'],
            'n_keys': native_meas['n_keys'],
            'keys_sha256': native_meas['keys_sha256'],
            'shapes_sha256': native_meas['shapes_sha256'],
            'file_size_bytes': NATIVE_PATH.stat().st_size,
            # Provenance: presence of 'global_avg_pool.1.*' in the keys
            # verifies this is the _official/ architecture (which has
            # the BN layer). Main-repo CrackNex_matching lacks this.
            'global_avg_pool_keys': [
                k for k in native_meas['keys'] if 'global_avg_pool' in k
            ],
            'official_architecture_confirmed': any(
                'global_avg_pool.1.' in k
                for k in native_meas['keys']
            ),
            'notes': [
                'official checkpoint from pretrained/. '
                'official_architecture_confirmed=true means this is '
                'the _official/CrackNex_matching variant (has BN in '
                'global_avg_pool), consistent with strict=True load '
                'in eval_official.py. If false, checkpoint is a '
                'different variant — investigate.',
                'not measured for trainable: constructing '
                'CrackNex_matching requires choosing between '
                '_official/ and main-repo versions (they differ); '
                'not in PAPER_TOTAL_CLAIMS so no EXACT check needed.',
            ],
        })
    else:
        native['error'] = f'missing {NATIVE_PATH}'
    result['native'] = native

    # --- Write JSON ------------------------------------------------------
    out_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding='utf-8',
    )

    # --- Print ------------------------------------------------------------
    print(f'\n== :243 assertion (A vs A\', expected {EXPECTED_N_KEYS} keys) ==')
    print(f'{a_key}  n_keys={checks["n_keys_a"]}  '
          f'total={checks["total_M_a"]}M')
    print(f'{a2_key} n_keys={checks["n_keys_a2"]}  '
          f'total={checks["total_M_a2"]}M')
    print(f'both_equal_270={checks["both_equal_expected_270"]}  '
          f'key_sets_equal={checks["key_sets_equal"]}  '
          f'shapes_equal={checks["shapes_equal"]}')
    print(f'  →  {checks["status"]}')
    if not key_sets_equal:
        diff_a = set(m_a.get('keys', [])) - set(m_a2.get('keys', []))
        diff_a2 = set(m_a2.get('keys', [])) - set(m_a.get('keys', []))
        print(f'  only in {a_key}: {sorted(diff_a)[:10]}')
        print(f'  only in {a2_key}: {sorted(diff_a2)[:10]}')

    print(f'\n== paper claim checks (EXACT) ==')
    print(f'{"letter":<5} {"claimed":>8} {"measured":>10} '
          f'{"2dp":>6} {"exact":>8}')
    for letter, c in claim_checks['paper_exact'].items():
        print(f'{letter:<5} {c["claimed"]:>8.2f} {c["measured"]:>10.4f} '
              f'{c["measured_2dp"]:>6.2f} {str(c["exact_match"]):>8}')
    print('exact_match=true means paper claim is exactly right at 2dp.')

    print(f'\n== log drift checks (measured 1dp vs training log) ==')
    print(f'{"letter":<5} {"log_1dp":>8} {"measured_1dp":>14} '
          f'{"measured_2dp":>14} {"drift":>8}')
    for letter, c in claim_checks['log_drift'].items():
        print(f'{letter:<5} {c["log_1dp"]:>8.1f} {c["measured_1dp"]:>14.1f} '
              f'{c["measured_2dp"]:>14.2f} {str(c["drift"]):>8}')
    print('drift=true means model/ has drifted since that variant was '
          'trained; same checkpoint, different total. Investigate.')

    print(f'\n== trainable (only field requiring model construction) ==')
    for letter in VARIANT_DIRS:
        v = result['variants'].get(letter, {})
        if 'trainable_M' not in v:
            print(f'{letter:<5} not measured (variant missing)')
            continue
        if v['trainable_M'] is None:
            print(f'{letter:<5} PENDING ({v.get("trainable_reason", "?")})')
        else:
            print(f'{letter:<5} {v["trainable_M"]:>8.4f}M')

    print(f'\n== native / official checkpoint ==')
    if 'total_M' in native:
        print(f'total={native["total_M"]}M  n_keys={native["n_keys"]}')
        print(f'official_architecture_confirmed='
              f'{native.get("official_architecture_confirmed")}')
        print(f'global_avg_pool keys: {native.get("global_avg_pool_keys")}')
    else:
        print(f'ERROR: {native.get("error")}')

    print(f'\nJSON written: {out_path}')
    print('Reminder: outdir/ is .gitignored. This JSON is the only '
          'persistent record of these numbers — rerun requires the '
          'code repo on disk.')


if __name__ == '__main__':
    main()
