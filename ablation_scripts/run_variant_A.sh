#!/bin/bash
# Variant A: ssp only (no DecompNet, no PFM, no ASPP)
# Usage: ./ablation_scripts/run_variant_A.sh [DATASET] [SEED] [CROP] [OUT_DIR]
set -e
set -o pipefail

DATASET=${1:-DeepCrack}
SEED=${2:-0}
CROP=${3:-320}
OUT_DIR=${4:-outdir/ablation_repro/$DATASET/A/seed$SEED}
ROOT=./Datasets_CrackNex/$DATASET

python -W ignore train_ablation.py \
  --dataset $DATASET --data-root $ROOT \
  --backbone resnet50 --shot 1 --episode 600 --snapshot 200 \
  --n-class 1 --crop-size $CROP --num-workers 4 --skip-eval \
  --seed $SEED \
  --out-dir $OUT_DIR \
  --no-decomp --no-aspp --no-pfm \
  2>&1 | tee ablation_scripts/log_variant_A_${DATASET}_seed$SEED.txt
