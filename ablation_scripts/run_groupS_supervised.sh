#!/usr/bin/env bash
# Group S: fully-supervised reference runs (plan v1.9 section 2, A+B option).
# 3 models x 2 datasets, sequential, single GPU. Resume-safe: skips a run whose
# eval_5seed.json already exists.
set -u

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

DATA="./Datasets_CrackNex"
DATASETS=(DeepCrack CrackForest)
MODELS=(unet fcn_resnet50 deeplabv3_resnet50)
COMMON=(--crop-size 256 --episode 6000 --snapshot 1000 --batch-size 4
        --lr 0.001 --seed 0 --num-workers 0)

LOGDIR="outdir/baselines/_logs"
mkdir -p "$LOGDIR"

for ds in "${DATASETS[@]}"; do
  for m in "${MODELS[@]}"; do
    out="outdir/baselines/$ds/$m/seed0"
    if [ -f "$out/eval_5seed.json" ]; then
      echo "[skip] $ds/$m already has eval_5seed.json"
      continue
    fi
    echo "=== [$(date '+%H:%M:%S')] START $ds/$m ==="
    python train_baselines.py \
      --data-root "$DATA/$ds" --dataset "$ds" --baseline "$m" \
      --out-dir "$out" "${COMMON[@]}" \
      2>&1 | tee "$LOGDIR/${ds}_${m}.log"
    echo "=== [$(date '+%H:%M:%S')] DONE  $ds/$m (exit ${PIPESTATUS[0]}) ==="
  done
done
echo "ALL GROUP S RUNS FINISHED $(date '+%F %H:%M:%S')"
