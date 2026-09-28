#!/bin/bash
# A' variant: SSP removed from A (pure-RGB backbone, no modules).
#
# A' = A - SSP = all four modules off.
#   --no-decomp --no-aspp --no-pfm --no-ssp
#
# WHY THIS RUN EXISTS:
#   E-D measures "remove SSP" but within the full architecture, so it
#   entangles SSP with Decomp/PFM/ASPP. A-A' isolates SSP on the
#   leanest possible backbone: only the RGB branch and the base
#   prototype matching, no refinement, no decomposition.
#
# WHAT THIS ANSWERS:
#   A  - A'  = SSP's isolated contribution (6k DeepCrack + CrackForest)
#   Compare with E - D (SSP's contribution within full architecture).
#
#   If A - A' ~= E - D ~= 0, SSP is genuinely ~0 everywhere and the
#   legacy CrackForest +6.74 outlier (E - D) is a training-protocol
#   artifact, not a real effect.
#   If A - A' is large, SSP pays for itself only on the lean backbone,
#   and removing it from D is neutral only because ASPP/Decomp absorb
#   its role.
#
# NAMING GOTCHA (documented in the audit):
#   When all four --no-* flags are set, train_ablation.py builds
#   variant_parts = [] and falls through to variant_tag = 'baseline'
#   (train_ablation.py:145). The directory name would therefore be
#   'baseline', which is unreadable in an ablation grid. This launcher
#   passes --out-dir explicitly to force a name that maps back to A'.
#   A canonical-name mapping for make_deliverables.py is added alongside.
#
# WHAT RUNS (2 serial, ~25 min on RTX 3050 Laptop 4GB):
#   A' x DeepCrack   seed 0   ~12 min
#   A' x CrackForest seed 0   ~12 min
#   [inferred from A (A + SSP): 11.5 / ~12 min; A' removes one module]
#   Output: outdir/ablation_6k/<DS>/A_prime/seed0/
#
# CONFIG (identical to A / D / G / H):
#   --episode 6000, --snapshot 1000, --crop-size 256, fp32, --num-workers 0
#   --n-class 1, --backbone resnet50, --shot 1, --skip-eval
#
# LOSS SHAPE:
#   A' returns 2 loss items (no SSP, no self-similarity extras from
#   SSP_module). train_ablation.py:251-257 handles 2/3/4 items
#   separately, so no IndexError. Not affected by the train.py:200
#   hard-coded pitfall (we run train_ablation.py, not train.py).
#
# LOW-LEVEL FALLBACK:
#   cf5d5c0 assigns s_0_lowlevel = s_0 when use_decomp=False and
#   use_aspp=True. A' has use_aspp=False, so that assignment is
#   skipped; nothing depends on s_0_lowlevel here. No NameError.

set -e
set -o pipefail

mkdir -p ablation_scripts/aprime_run/logs

run_variant() {
    local ds=$1 seed=$2
    local out="outdir/ablation_6k/$ds/A_prime/seed${seed}"
    local log="ablation_scripts/aprime_run/logs/APRIME_${ds}_seed${seed}.txt"
    local root="./Datasets_CrackNex/$ds"

    echo "==================================================================="
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] A' run 6k: variant=A' ds=$ds seed=$seed"
    echo "  Out dir: $out"
    echo "  Flags:   --no-decomp --no-aspp --no-pfm --no-ssp (all modules off)"
    echo "==================================================================="
    date '+%Y-%m-%d %H:%M:%S start' | tee "$log"
    python -W ignore train_ablation.py \
      --dataset "$ds" --data-root "$root" \
      --backbone resnet50 --shot 1 --episode 6000 --snapshot 1000 \
      --n-class 1 --crop-size 256 --num-workers 0 --skip-eval \
      --seed "$seed" \
      --out-dir "$out" \
      --no-decomp \
      --no-aspp \
      --no-pfm \
      --no-ssp \
      2>&1 | tee -a "$log"
    date '+%Y-%m-%d %H:%M:%S done' | tee -a "$log"
}

MODE=${1:-full}
if [ "$MODE" = "list" ]; then
    echo "=== A' run 6k plan ==="
    echo "  Variant: A' = A - SSP (all four modules off)"
    echo "  Out dir: outdir/ablation_6k/<DS>/A_prime/seed0/"
    echo "  Config:  6000ep, crop 256, snapshot 1000, fp32, num_workers 0"
    echo "  Runs:    A' DeepCrack seed0, A' CrackForest seed0"
    echo "  ETA:     ~25 min"
    echo ""
    echo "  Test: A - A' (SSP isolated) vs E - D (SSP within full arch)"
    exit 0
fi

if [ "$MODE" = "smoke" ]; then
    echo "=== A' smoke test (10 episodes, DeepCrack only) ==="
    out_smoke="outdir/ablation_smoke/A_prime_deepcrack"
    log_smoke="ablation_scripts/aprime_run/logs/APRIME_smoke.txt"
    date '+%Y-%m-%d %H:%M:%S start' | tee "$log_smoke"
    python -W ignore train_ablation.py \
      --dataset DeepCrack --data-root ./Datasets_CrackNex/DeepCrack \
      --backbone resnet50 --shot 1 --episode 10 --snapshot 5 \
      --n-class 1 --crop-size 256 --num-workers 0 --skip-eval \
      --seed 0 \
      --out-dir "$out_smoke" \
      --no-decomp --no-aspp --no-pfm --no-ssp \
      2>&1 | tee -a "$log_smoke"
    date '+%Y-%m-%d %H:%M:%S done' | tee -a "$log_smoke"
    echo "If no traceback and loss is finite, run full."
    exit 0
fi

run_variant DeepCrack 0
run_variant CrackForest 0

echo "=== A' run 6k complete ==="
echo "Next: python evaluate_all.py --glob 'outdir/ablation_6k/*/A_prime/**/*.pth' \"\
          --savepath results_b6k --num-workers 0"
echo "      NOTE: evaluate_all.py TAG_TO_MODULES has no A' entry; use"
echo "      test_ablation.py directly or extend evaluate_all.py."
