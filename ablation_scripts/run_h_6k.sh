#!/bin/bash
# H variant: fills the structural hole in the ablation grid.
#
# H = --no-decomp with ASPP/PFM/SSP all ON  →  variant tag `aspp_pfm_ssp`
#     (i.e. "D minus DecompNet", but ASPP still active)
#
# WHY THIS RUN EXISTS:
#   ASPP's low-level input was hardcoded to the DecompNet branch
#   (CrackNex_ablation.py: aspp_block() takes q_0_lowlevel = q_0_ref,
#   which only exists when use_decomp=True). So --no-decomp + ASPP raised
#   NameError and the grid cell "SSP+ASPP+PFM, no Decomp" was un-runnable.
#   Every A-E row therefore measured Decomp confounded with ASPP, and "Decomp
#   is a 6/6 negative contributor" could only mean "adding Decomp while ASPP
#   is OFF is harmful".
#   This run is the only way to attribute those two apart.
#
#   Interpretation:
#     H > B  → DecompNet is NOT independently harmful; "smaller is better" holds
#     H < B  → DecompNet is independently harmful; the "drop Decomp" claim lands
#   Either answer is a publishable result.
#
#   Naming: H. (F was reserved in the v1.5 plan for R-SSP, which was dropped;
#   G is IA-PFM. The auto-generated directory tag is aspp_pfm_ssp.)
#
# WHAT RUNS (2 serial, ~1h on RTX 3050 Laptop 4GB):
#   H × DeepCrack   seed 0   ~30 min
#   H × CrackForest seed 0   ~30 min
#   [inferred from E (same modules minus DecompNet): 34 min / 34 min]
#   Output: outdir/ablation_6k/<DS>/aspp_pfm_ssp/seed0/
#
# CONFIG (identical to D / G):
#   --episode 6000, --snapshot 1000, --crop-size 256, fp32, --num-workers 0
#   --n-class 1, --backbone resnet50, --shot 1, --skip-eval
#
# RESUME: NOT IMPLEMENTED (same limitation as run_b_6k.sh / run_g_6k.sh).
#
# PREREQ: model/CrackNex_ablation.py must contain the --no-decomp low-level
#   fallback (s_0_lowlevel / q_0_lowlevel = rgb branch layer1 output).
#   Smoke-tested before launch — see PROJECT_LOG.

set -e
set -o pipefail

mkdir -p ablation_scripts/h_run/logs

run_variant() {
    local ds=$1 seed=$2
    local out="outdir/ablation_6k/$ds/aspp_pfm_ssp/seed${seed}"
    local log="ablation_scripts/h_run/logs/H_${ds}_seed${seed}.txt"
    local root="./Datasets_CrackNex/$ds"

    echo "==================================================================="
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] H run 6k: variant=H ds=$ds seed=$seed"
    echo "  Out dir: $out"
    echo "  Flags:   --no-decomp  (ASPP/PFM/SSP on)"
    echo "==================================================================="
    date '+%Y-%m-%d %H:%M:%S start' | tee "$log"
    python -W ignore train_ablation.py \
      --dataset "$ds" --data-root "$root" \
      --backbone resnet50 --shot 1 --episode 6000 --snapshot 1000 \
      --n-class 1 --crop-size 256 --num-workers 0 --skip-eval \
      --seed "$seed" \
      --out-dir "$out" \
      --no-decomp \
      2>&1 | tee -a "$log"
    date '+%Y-%m-%d %H:%M:%S done' | tee -a "$log"
}

MODE=${1:-full}
if [ "$MODE" = "list" ]; then
    echo "=== H run 6k plan ==="
    echo "  Variant: H = aspp_pfm_ssp (--no-decomp, ASPP/PFM/SSP on)"
    echo "  Out dir: outdir/ablation_6k/<DS>/aspp_pfm_ssp/seed0/"
    echo "  Config:  6000ep, crop 256, snapshot 1000, fp32, num_workers 0"
    echo "  Runs:    H DeepCrack seed0, H CrackForest seed0"
    echo "  ETA:     ~1 hour"
    exit 0
fi

run_variant DeepCrack 0
run_variant CrackForest 0

echo "=== H run 6k complete ==="
echo "Next: python evaluate_all.py --glob 'outdir/ablation_6k/*/aspp_pfm_ssp/**/*.pth' \\"
echo "          --savepath results_b6k --num-workers 0"
echo "      then python 02-期刊/sync_repro600_6k.py && python 02-期刊/make_deliverables.py"
echo "      NOTE: make_deliverables.py must be extended to map"
echo "            aspp_pfm_ssp -> H before the row appears in the tables."
