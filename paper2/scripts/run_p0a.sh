#!/usr/bin/env bash
# P0-A: zero-training k-shot sweep with the first paper's H (1-shot) 6k checkpoints.
# Read-only w.r.t. the first paper: writes only under paper2/.
# Usage: bash paper2/scripts/run_p0a.sh
set -u

cd "$(dirname "$0")/../.." || exit 1
PY="C:/Python313/python.exe"

run_one () {
  local ds="$1" k="$2"
  local root="./Datasets_CrackNex/${ds}"
  local ckpt="outdir/ablation_6k/${ds}/aspp_ssp/seed0/resnet50_1shot_aspp_ssp_final.pth"
  local out="paper2/results/p0/${ds}/H_shot1/k${k}"
  local log="paper2/logs/p0/${ds}_H_shot1_k${k}.log"

  if [ -f "${out}/summary.json" ]; then
    echo "[skip] ${ds} k=${k} (summary.json exists)"
    return 0
  fi

  mkdir -p "${out}" "$(dirname "${log}")"
  echo "[run ] ${ds} k=${k} -> ${out}"
  "${PY}" -u test_ablation.py \
    --data-root "${root}" --dataset "${ds}" \
    --backbone resnet50 --shot "${k}" --seed 0 --n-class 1 \
    --no-decomp --no-pfm \
    --path "${ckpt}" \
    --savepath "${out}" \
    --eval-resize 256 --num-workers 0 \
    > "${log}" 2>&1
  local rc=$?
  if [ $rc -ne 0 ]; then
    echo "[FAIL] ${ds} k=${k} rc=${rc} (see ${log})"
  else
    echo "[ ok ] ${ds} k=${k}"
  fi
}

for ds in DeepCrack CrackForest; do
  for k in 1 2 3 5 10; do
    run_one "${ds}" "${k}"
  done
done

echo "P0-A sweep finished."
