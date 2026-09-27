#!/bin/bash
# Re-evaluate 10 ablation_repro (600ep crop 256) weights with --num-workers 0.
#
# WHY: 600ep block in the paper tables needs to be provenance-clean. The
# original 02-期刊/data/ copies are from before today's worker=4 → worker=0
# fix (12:23). Without worker=0, test_ablation.py's set_seed() is bypassed
# by worker-process RNG, so per_seed_miou is noise not 5 controlled seeds.
#
# What this proves:
# - Every summary.json in results_repro600/ has `eval_command` field (added
#   to test_ablation.py today) with --num-workers 0 visible
# - Per-seed Miou are reproducible across reruns
# - ASPP DeepCrack 600ep sign (-0.86 → +2.86 at 6k) is a real flip, not noise
#
# Output: results_repro600/<DS>/<tag>/seed0/summary.json
#
# Note: weights live in outdir/ablation_repro/<DS>/<tag>/seed0/ (all 10)

set -e
set -o pipefail

ROOT="./Datasets_CrackNex"

eval_one() {
    local variant=$1 ds=$2 seed=$3
    local out="results_repro600/$ds/$variant/seed$seed"
    local weights_dir="outdir/ablation_repro/$ds/$variant/seed$seed"
    local flags=""
    case $variant in
        A) flags="--no-decomp --no-aspp --no-pfm" ;;
        B) flags="--no-aspp --no-pfm" ;;
        C) flags="--no-aspp" ;;
        D) flags="" ;;
        E) flags="--no-ssp" ;;
    esac
    local weight
    weight=$(ls "$weights_dir"/resnet50_1shot_*_final.pth | head -1)
    if [ -z "$weight" ]; then
        echo "MISSING weight for $variant $ds seed$seed"
        return 1
    fi
    echo "[$(date +%H:%M:%S)] Eval: $variant $ds seed$seed → $out"
    echo "  weight: $weight"
    mkdir -p "$out"
    python -W ignore test_ablation.py \
      --data-root "$ROOT/$ds" \
      --dataset "$ds" \
      --backbone resnet50 --shot 1 \
      --path "$weight" \
      --savepath "$out" \
      --seed 0 --num-workers 0 \
      $flags \
      > "eval_repro600_${variant}_${ds}_seed${seed}.log" 2>&1
    echo "  → done $(date +%H:%M:%S)"
}

START=$(date +%s)

for ds in DeepCrack CrackForest; do
    for v in A B C D E; do
        eval_one "$v" "$ds" 0
    done
done

END=$(date +%s)
echo ""
echo "=== All 10 repro600 evaluations complete ==="
echo "Elapsed: $(( (END - START) / 60 )) min"
