#!/bin/bash
# Evaluate all 12 ablation_6k weights sequentially, one python subprocess each.
# The batch evaluate_all.py hangs when called from Claude's Bash tool with
# capture_output=True + text=True; calling test_ablation.py directly avoids
# the hang. Each eval is ~1-2 min so total ≈ 15-25 min.
set -e
set -o pipefail

ROOT="./Datasets_CrackNex"

eval_one() {
    local variant=$1 ds=$2 seed=$3
    local out="results_b6k/$ds/$variant/seed$seed"
    local weights_dir="outdir/ablation_6k/$ds/$variant/seed$seed"
    local flags=""
    case $variant in
        A) flags="--no-decomp --no-aspp --no-pfm" ;;
        B) flags="--no-aspp --no-pfm" ;;
        C) flags="--no-aspp" ;;
        D) flags="" ;;
        E) flags="--no-ssp" ;;
    esac
    # Variant-specific weight filenames differ (A=ssp, B=decomp_ssp, ...),
    # so glob instead of hardcoding the name.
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
      > "eval_b6k_${variant}_${ds}_seed${seed}.log" 2>&1
    echo "  → done $(date +%H:%M:%S)"
}

START=$(date +%s)

# Already done: A DeepCrack seed0 (from earlier smoke test).
# 10 seed-0 runs remaining:
for ds in DeepCrack CrackForest; do
    for v in B C D E; do
        eval_one "$v" "$ds" 0
    done
done

# DeepCrack A seed0 was done, so skip; but for completeness:
eval_one A DeepCrack 0

# CrackForest A seed0:
eval_one A CrackForest 0

# 2 seed-1 runs:
eval_one A DeepCrack 1
eval_one E DeepCrack 1

END=$(date +%s)
echo ""
echo "=== All 12 ablation_6k evaluations complete ==="
echo "Elapsed: $(( (END - START) / 60 )) min"
echo ""
echo "Summaries under results_b6k/{DeepCrack,CrackForest}/{A..E}/seed{0,1}/summary.json"
