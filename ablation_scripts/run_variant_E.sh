#!/bin/bash
# Variant E: decomp_aspp_pfm (full minus SSP)
set -e
set -o pipefail

DATASET=${1:-DeepCrack}
SEED=${2:-0}
CROP=${3:-320}
OUT_DIR=${4:-outdir/ablation_repro/$DATASET/E/seed$SEED}
ROOT=./Datasets_CrackNex/$DATASET

python -W ignore train_ablation.py \
  --dataset $DATASET --data-root $ROOT \
  --backbone resnet50 --shot 1 --episode 600 --snapshot 200 \
  --n-class 1 --crop-size $CROP --num-workers 4 --skip-eval \
  --seed $SEED \
  --out-dir $OUT_DIR \
  --no-ssp \
  2>&1 | tee ablation_scripts/log_variant_E_${DATASET}_seed$SEED.txt
