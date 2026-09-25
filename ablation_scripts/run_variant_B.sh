#!/bin/bash
# Variant B: decomp_ssp (DecompNet on, no PFM, no ASPP)
set -e
set -o pipefail

DATASET=${1:-DeepCrack}
SEED=${2:-0}
CROP=${3:-256}
OUT_DIR=${4:-outdir/ablation_repro/$DATASET/B/seed$SEED}
ROOT=./Datasets_CrackNex/$DATASET

python -W ignore train_ablation.py \
  --dataset $DATASET --data-root $ROOT \
  --backbone resnet50 --shot 1 --episode 600 --snapshot 200 \
  --n-class 1 --crop-size $CROP --num-workers 0 --skip-eval \
  --seed $SEED \
  --out-dir $OUT_DIR \
  --no-aspp --no-pfm \
  2>&1 | tee ablation_scripts/log_variant_B_${DATASET}_seed$SEED.txt
