#!/usr/bin/env bash
# P0-B eval: the freshly trained DeepCrack H 5-shot weight on the same k grid.
# Read-only w.r.t. the first paper: writes only under paper2/.
set -u

cd "$(dirname "$0")/../.." || exit 1
PY="C:/Python313/python.exe"

DS="DeepCrack"
CKPT="paper2/outdir/p0/DeepCrack/aspp_ssp/seed0/resnet50_5shot_aspp_ssp_final.pth"

if [ ! -f "${CKPT}" ]; then
  echo "[FAIL] checkpoint missing: ${CKPT}"
  exit 1
fi

for k in 1 2 3 5 10; do
  out="paper2/results/p0/${DS}/H_shot5/k${k}"
  log="paper2/logs/p0/${DS}_H_shot5_k${k}.log"
  if [ -f "${out}/summary.json" ]; then
    echo "[skip] H_shot5 k=${k} (summary.json exists)"
    continue
  fi
  mkdir -p "${out}"
  echo "[run ] H_shot5 k=${k} -> ${out}"
  "${PY}" -u test_ablation.py \
    --data-root "./Datasets_CrackNex/${DS}" --dataset "${DS}" \
    --backbone resnet50 --shot "${k}" --seed 0 --n-class 1 \
    --no-decomp --no-pfm \
    --path "${CKPT}" \
    --savepath "${out}" \
    --eval-resize 256 --num-workers 0 \
    > "${log}" 2>&1
  rc=$?
  if [ $rc -ne 0 ]; then
    echo "[FAIL] H_shot5 k=${k} rc=${rc} (see ${log})"
  else
    echo "[ ok ] H_shot5 k=${k}"
  fi
done

echo "P0-B eval finished."
