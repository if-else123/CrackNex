#!/usr/bin/env bash
# addendum F: zero-training anchor on the official LCSD resnet50 weights.
#
# For each official weight, evaluate on the k grid of addendum B/F
# (k in 1 2 3 5 10) with the 6k eval protocol (eval-resize 256, 5 eval seeds).
#
# The two cells that correspond to the weight's native training shot were
# already evaluated during the paper-1 work and live under the legacy names
#   results_official/LCSD/LCSD_resnet50_1shot_63.85     (shot at test = 1)
#   results_official/LCSD/LCSD_resnet50_5shot_65.17     (shot at test = 5)
# This script REUSES those two instead of re-running them, and records which
# directory served which cell in the index file. 8 cells are actually run.
#
# Usage:
#   bash paper2/scripts/eval_official_kgrid.sh          # run all missing cells
#   bash paper2/scripts/eval_official_kgrid.sh --dry    # print the plan only
set -euo pipefail

cd "$(dirname "$0")/../.."

DATA_ROOT=./Datasets_CrackNex/LCSD
KS=(1 2 3 5 10)
WEIGHTS=(
  "pretrained/LCSD_resnet50_1shot_63.85.pth"
  "pretrained/LCSD_resnet50_5shot_65.17.pth"
)
ROOT=results_official/LCSD
LOGDIR=paper2/logs/p1
INDEX=paper2/results/p1/official_anchor_index.json
DRY=0
[[ "${1:-}" == "--dry" ]] && DRY=1

mkdir -p "$LOGDIR"

entries=()

for w in "${WEIGHTS[@]}"; do
    tag=$(basename "$w" .pth)
    if [[ "$tag" == *1shot* ]]; then native=1; else native=5; fi

    for k in "${KS[@]}"; do
        if [[ "$k" -eq "$native" && -f "$ROOT/${tag}/summary.json" ]]; then
            dir="$ROOT/${tag}"
            src="reused-legacy"
        else
            dir="$ROOT/${tag}_k${k}"
            src="ran"
        fi

        echo "=== ${tag}  test_shot=${k}  -> ${dir}  (${src}) ==="
        if [[ "$src" == ran && ! -f "$dir/summary.json" ]]; then
            if [[ "$DRY" -eq 1 ]]; then
                echo "    [dry] would run test_shot=${k}"
            else
                python -W ignore eval_official.py \
                    --data-root "$DATA_ROOT" \
                    --dataset LCSD \
                    --backbone resnet50 \
                    --shot "$k" \
                    --n-class 2 \
                    --path "$w" \
                    --savepath "$dir" \
                    --eval-resize 256 \
                    --num-workers 0 \
                    2>&1 | tee "${LOGDIR}/official_${tag}_k${k}.log"
            fi
        fi
        if [[ -f "$dir/summary.json" ]]; then entries+=("{\"weight\": \"${tag}\", \"test_shot\": ${k}, \"dir\": \"${dir}\", \"source\": \"${src}\"}")
        else entries+=("{\"weight\": \"${tag}\", \"test_shot\": ${k}, \"dir\": \"${dir}\", \"source\": \"pending\"}"); fi
    done
done

if [[ "$DRY" -eq 0 ]]; then
    python - "$INDEX" "${entries[@]}" <<'PY'
import json, sys
path, *rows = sys.argv[1:]
obj = {"generated_by": "paper2/scripts/eval_official_kgrid.sh",
       "addendum": "paper2/manifest/p1_plan_addendum_f.json",
       "cells": [json.loads(r) for r in rows]}
with open(path, "w", encoding="utf-8") as f:
    json.dump(obj, f, ensure_ascii=False, indent=1)
print("wrote", path)
PY
fi
