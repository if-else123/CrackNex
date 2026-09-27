#!/bin/bash
# Evaluate G (IA-PFM) weights: 2 runs × ~2 min each ≈ 4 min total.
# G = decomp_aspp_pfm_ssp + --ia-pfm; output under results_b6k/<DS>/G/seed0/.
set -e
set -o pipefail

ROOT="./Datasets_CrackNex"

for ds in DeepCrack CrackForest; do
    variant=G
    seed=0
    out="results_b6k/$ds/$variant/seed$seed"
    weights_dir="outdir/ablation_6k/$ds/decomp_aspp_pfm_ssp_ia/seed$seed"
    weight=$(ls "$weights_dir"/resnet50_1shot_*_final.pth | head -1)
    if [ -z "$weight" ]; then
        echo "MISSING weight for $variant $ds seed$seed"
        exit 1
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
      --ia-pfm \
      > "eval_b6k_${variant}_${ds}_seed${seed}.log" 2>&1
    echo "  → done $(date +%H:%M:%S)"
done

echo ""
echo "=== G evaluations complete ==="
echo "Summaries under results_b6k/{DeepCrack,CrackForest}/G/seed0/summary.json"
