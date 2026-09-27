#!/bin/bash
# G variant: IA-PFM (ours). Full D + IAFusionGate.
#
# WHY NEW RUN (not touching existing D):
#   G uses model/CrackNex_ia_pfm.py's IAFusionGate, a 3-conv branch that
#   reads img_q (pre-equalization, so illumination variation survives) and
#   modulates feature_q at 64x64. 86.14K params (0.3% of backbone).
#   Adding a module needs a fresh train — can't just add weights to a D ckpt.
#
# WHAT RUNS (2 serial, ~2.9h on RTX 3050 Laptop 4GB):
#   G × DeepCrack   seed 0   ~125 min (D baseline 119 + gate overhead)
#   G × CrackForest seed 0   ~ 52 min (D baseline  49 + gate overhead)
#   Output: outdir/ablation_6k/<DS>/decomp_aspp_pfm_ssp_ia/seed0/
#     ├── resnet50_1shot_decomp_aspp_pfm_ssp_ia_final.pth
#     └── train_config.json  (flags.ia_pfm = true)
#
# CONFIG (identical to run_b_6k.sh D variant):
#   --episode 6000, --snapshot 1000, --crop-size 256, fp32, --num-workers 0
#   --n-class 1, --backbone resnet50, --shot 1, --skip-eval
#
# SEED PLAN:
#   seed 0 only first — get G-vs-D judgement (paper headline requirement).
#   If G beats D on both datasets, add seed 1 (~2.9h more) to match the
#   10-draw std of A and E.
#
# RESUME: NOT IMPLEMENTED (same limitation as run_b_6k.sh).

set -e
set -o pipefail

mkdir -p ablation_scripts/g_run/logs

run_variant() {
    local ds=$1 seed=$2
    local out="outdir/ablation_6k/$ds/decomp_aspp_pfm_ssp_ia/seed${seed}"
    local log="ablation_scripts/g_run/logs/G_${ds}_seed${seed}.txt"
    local root="./Datasets_CrackNex/$ds"

    echo "==================================================================="
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] G run 6k: variant=G ds=$ds seed=$seed"
    echo "  Out dir: $out"
    echo "  Flags:   --ia-pfm"
    echo "==================================================================="
    date '+%Y-%m-%d %H:%M:%S start' | tee "$log"
    python -W ignore train_ablation.py \
      --dataset "$ds" --data-root "$root" \
      --backbone resnet50 --shot 1 --episode 6000 --snapshot 1000 \
      --n-class 1 --crop-size 256 --num-workers 0 --skip-eval \
      --seed "$seed" \
      --out-dir "$out" \
      --ia-pfm \
      2>&1 | tee -a "$log"
    date '+%Y-%m-%d %H:%M:%S done' | tee -a "$log"
}

MODE=${1:-full}
if [ "$MODE" = "list" ]; then
    echo "=== G run 6k plan ==="
    echo "  Variant: G = decomp_aspp_pfm_ssp + --ia-pfm"
    echo "  Out dir: outdir/ablation_6k/<DS>/decomp_aspp_pfm_ssp_ia/seed0/"
    echo "  Config:  6000ep, crop 256, snapshot 1000, fp32, num_workers 0"
    echo "  Runs:    G DeepCrack seed0, G CrackForest seed0"
    echo "  ETA:     ~2.9 hours"
    exit 0
fi

run_variant DeepCrack 0
run_variant CrackForest 0

echo "=== G run 6k complete ==="
echo "Next: python evaluate_all.py --outdir outdir/ablation_6k --savepath results_b6k"
echo "      then python 02-期刊/sync_repro600_6k.py && python 02-期刊/make_deliverables.py"
