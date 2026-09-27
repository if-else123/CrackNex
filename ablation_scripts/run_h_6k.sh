#!/bin/bash
# H variant: fills the structural hole in the ablation grid.
#
# H = A + ASPP  →  --no-decomp --no-pfm, ASPP/SSP ON  →  variant tag `aspp_ssp`
#
# WHY THIS RUN EXISTS:
#   ASPP's low-level input was hardcoded to the DecompNet branch
#   (CrackNex_ablation.py: aspp_block() takes q_0_lowlevel = q_0_ref,
#   which only exists when use_decomp=True). So --no-decomp + ASPP raised
#   NameError, and the cell "SSP+ASPP, no Decomp" was un-runnable.
#
#   Grid hole has TWO faces:
#     --no-decomp + ASPP  → LOUD   (NameError; fixed by the rgb-layer1 fallback)
#     --no-decomp + PFM   → SILENT (proj_weight_FP is Conv2d(2048,1024),
#                              hard-wired for cat(FP, ref_FP); with no
#                              reflectance prototype there is nothing to
#                              fuse, so PFM degrades to the variant-A path
#                              while the variant tag still says "pfm")
#   This run therefore passes --no-pfm EXPLICITLY so the directory name
#   matches the architecture. H is NOT "D minus Decomp" — it is "A plus ASPP".
#
# WHAT THIS ANSWERS:
#   H - A  = ASPP's contribution with Decomp OFF
#   D - C  = ASPP's contribution with Decomp ON  (+2.86 DC / +7.33 CF)
#   Both are single-component deltas, so they are directly comparable.
#
#     H - A ~= D - C  → ASPP is independent of Decomp's reflectance branch.
#                       Then B - A's negativity is a genuine statement about
#                       the reflectance prototype, and "drop Decomp" holds.
#     H - A << D - C  → ASPP's gain is borrowed from Decomp's low-level input.
#                       The coupling is real and now documented.
#     H <= A           → ASPP is fully dependent on Decomp; it cannot pay for
#                        itself without the reflectance scaffolding.
#
#   All three outcomes are publishable. None requires running seed 1
#   (which can only prove a meaningless -0.09pp negative).
#
# WHAT RUNS (2 serial, ~1h on RTX 3050 Laptop 4GB):
#   H × DeepCrack   seed 0   ~30 min
#   H × CrackForest seed 0   ~30 min
#   [inferred from E (same module count, one fewer branch): 34 / 34 min]
#   Output: outdir/ablation_6k/<DS>/aspp_ssp/seed0/
#
# CONFIG (identical to D / G):
#   --episode 6000, --snapshot 1000, --crop-size 256, fp32, --num-workers 0
#   --n-class 1, --backbone resnet50, --shot 1, --skip-eval
#
# RESUME: NOT IMPLEMENTED (same limitation as run_b_6k.sh / run_g_6k.sh).
#
# PREREQ: model/CrackNex_ablation.py must contain the --no-decomp low-level
#   fallback (s_0_lowlevel / q_0_lowlevel = rgb branch layer1 output).
#   Smoke-tested 2026-09-28 before launch — see PROJECT_LOG Day 5.

set -e
set -o pipefail

mkdir -p ablation_scripts/h_run/logs

run_variant() {
    local ds=$1 seed=$2
    local out="outdir/ablation_6k/$ds/aspp_ssp/seed${seed}"
    local log="ablation_scripts/h_run/logs/H_${ds}_seed${seed}.txt"
    local root="./Datasets_CrackNex/$ds"

    echo "==================================================================="
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] H run 6k: variant=H ds=$ds seed=$seed"
    echo "  Out dir: $out"
    echo "  Flags:   --no-decomp --no-pfm  (ASPP/SSP on)"
    echo "==================================================================="
    date '+%Y-%m-%d %H:%M:%S start' | tee "$log"
    python -W ignore train_ablation.py \
      --dataset "$ds" --data-root "$root" \
      --backbone resnet50 --shot 1 --episode 6000 --snapshot 1000 \
      --n-class 1 --crop-size 256 --num-workers 0 --skip-eval \
      --seed "$seed" \
      --out-dir "$out" \
      --no-decomp \
      --no-pfm \
      2>&1 | tee -a "$log"
    date '+%Y-%m-%d %H:%M:%S done' | tee -a "$log"
}

MODE=${1:-full}
if [ "$MODE" = "list" ]; then
    echo "=== H run 6k plan ==="
    echo "  Variant: H = aspp_ssp (--no-decomp --no-pfm, ASPP/SSP on) = A + ASPP"
    echo "  Out dir: outdir/ablation_6k/<DS>/aspp_ssp/seed0/"
    echo "  Config:  6000ep, crop 256, snapshot 1000, fp32, num_workers 0"
    echo "  Runs:    H DeepCrack seed0, H CrackForest seed0"
    echo "  ETA:     ~1 hour"
    echo ""
    echo "  Test: H - A (ASPP, Decomp off)  vs  D - C (ASPP, Decomp on)"
    exit 0
fi

run_variant DeepCrack 0
run_variant CrackForest 0

echo "=== H run 6k complete ==="
echo "Next: python evaluate_all.py --glob 'outdir/ablation_6k/*/aspp_ssp/**/*.pth' \\"
echo "          --savepath results_b6k --num-workers 0"
echo "      then python 02-期刊/sync_repro600_6k.py && python 02-期刊/make_deliverables.py"
echo "      NOTE: make_deliverables.py must map aspp_ssp -> H first"
echo "            (TAG_ORDER_LETTERS, TAG_LABELS, CANON_A_E) or the row"
echo "            syncs in but silently never appears in the tables."
