#!/bin/bash
# Day 2: rerun all 5 ablation variants (A–E) on CrackForest
# Usage: ./ablation_scripts/run_all_crackforest.sh [SEED] [CROP]
set -e
set -o pipefail

cd "$(dirname "$0")/.." || exit 1
SEED=${1:-0}
CROP=${2:-256}
DATASET=CrackForest
OUT_ROOT=outdir/ablation_repro/$DATASET

echo "=========================================="
echo "Ablation A–E on $DATASET, seed=$SEED, crop=$CROP"
echo "=========================================="

for v in A B C D E; do
  bash ablation_scripts/run_variant_${v}.sh "$DATASET" "$SEED" "$CROP" \
       "$OUT_ROOT/$v/seed$SEED"
done

echo "=========================================="
echo "All 5 variants on $DATASET completed."
echo "=========================================="
