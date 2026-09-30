#!/usr/bin/env bash
# Evaluate the 4 official CrackNex pretrained weights under our 6k eval protocol.
#
# By default runs ONLY resnet50 1-shot — the paper's 63.85 anchor. This is
# the smallest-cost diagnostic: if the resulting mIoU lands in the ~62-65
# range, the protocol is aligned and it's safe to run the other 3.
#
# To run all 4: bash eval_official.sh all
# To run one:   bash eval_official.sh resnet101_1shot
#
# Estimated wall time on RTX 3050 4GB: ~3-5 min per checkpoint.
# Outputs land in results_official/LCSD/<tag>/ (summary.json + seed{0..4}.json).
#
# Prerequisite: bash eval_official_sync.sh (one-time, or after editing
# test_5shot/model/).
set -euo pipefail

cd "$(dirname "$0")"

if [ ! -d _official/model ]; then
    echo "ERROR: _official/model missing. Run: bash eval_official_sync.sh" >&2
    exit 1
fi

DATA_ROOT=./Datasets_CrackNex/LCSD
N_CLASS=2

run_one() {
    local weight="$1"
    local tag=$(basename "$weight" .pth)
    local backbone
    if [[ "$tag" == *resnet50* ]]; then backbone=resnet50; else backbone=resnet101; fi
    local shot
    if [[ "$tag" == *1shot* ]]; then shot=1; else shot=5; fi

    local out="results_official/LCSD/${tag}"
    local log="eval_official_${tag}.log"

    echo "=== ${tag}  backbone=${backbone} shot=${shot} ==="
    python -W ignore eval_official.py \
        --data-root "$DATA_ROOT" \
        --dataset LCSD \
        --backbone "$backbone" \
        --shot "$shot" \
        --n-class "$N_CLASS" \
        --path "$weight" \
        --savepath "$out" \
        --eval-resize 256 \
        --num-workers 0 \
        2>&1 | tee "$log"
}

WEIGHTS=(
    "pretrained/LCSD_resnet50_1shot_63.85.pth"
    "pretrained/LCSD_resnet50_5shot_65.17.pth"
    "pretrained/LCSD_resnet101_1shot_66.10.pth"
    "pretrained/LCSD_resnet101_5shot_68.82.pth"
)
TAGS=(
    "LCSD_resnet50_1shot_63.85"
    "LCSD_resnet50_5shot_65.17"
    "LCSD_resnet101_1shot_66.10"
    "LCSD_resnet101_5shot_68.82"
)

TARGET="${1:-resnet50_1shot}"

case "$TARGET" in
    all)
        for w in "${WEIGHTS[@]}"; do run_one "$w"; done
        ;;
    resnet50_1shot)
        run_one "${WEIGHTS[0]}"
        ;;
    resnet50_5shot)
        run_one "${WEIGHTS[1]}"
        ;;
    resnet101_1shot)
        run_one "${WEIGHTS[2]}"
        ;;
    resnet101_5shot)
        run_one "${WEIGHTS[3]}"
        ;;
    *)
        echo "Usage: bash eval_official.sh [resnet50_1shot|resnet50_5shot|resnet101_1shot|resnet101_5shot|all]"
        echo "Default: resnet50_1shot (smallest-cost diagnostic)"
        exit 1
        ;;
esac
