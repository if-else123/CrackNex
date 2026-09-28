#!/bin/bash
# Evaluate H (aspp_ssp) weights: 2 runs × ~2 min each ≈ 4 min total.
# H = A + ASPP; --no-decomp --no-pfm with ASPP/SSP on.
# Output under results_b6k/<DS>/H/seed0/.
set -e
set -o pipefail

ROOT="./Datasets_CrackNex"

for ds in DeepCrack CrackForest; do
    variant=H
    seed=0
    out="results_b6k/$ds/$variant/seed$seed"
    weights_dir="outdir/ablation_6k/$ds/aspp_ssp/seed$seed"
    weight=$(ls "$weights_dir"/resnet50_1shot_*_final.pth | head -1)
    if [ -z "$weight" ]; then
        echo "MISSING weight for $variant $ds seed$seed"
        exit 1
    fi
    echo "[$(date +%H:%M:%S)] Eval: $variant $ds seed$seed -> $out"
    echo "  weight: $weight"
    mkdir -p "$out"
    python -W ignore test_ablation.py \
      --data-root "$ROOT/$ds" \
      --dataset "$ds" \
      --backbone resnet50 --shot 1 \
      --path "$weight" \
      --savepath "$out" \
      --seed 0 --num-workers 0 \
      --no-decomp --no-pfm \
      > "eval_b6k_${variant}_${ds}_seed${seed}.log" 2>&1
    echo "  -> done $(date +%H:%M:%S)"
done

echo ""
echo "=== H evaluations complete ==="
echo "Summaries under results_b6k/{DeepCrack,CrackForest}/H/seed0/summary.json"
