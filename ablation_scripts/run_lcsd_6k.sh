#!/bin/bash
# LCSD 6k run: A, A', D, E, H variants on the LCSD split.
#
# WHY THIS RUN EXISTS:
#   IJDAR reviewers will ask "is this reproducible outside DeepCrack /
#   CrackForest?" LCSD is the dataset named by the CrackNex paper itself
#   (102 well-illuminated + 41 low-light), so adding it is the cheapest
#   way to respond. Without LCSD the paper only covers one crack-
#   detection paper's split (DeepCrack) plus CrackForest.
#
# CONFIG: identical to the 6k DeepCrack / CrackForest runs.
#   --episode 6000, --snapshot 1000, --crop-size 256, fp32,
#   --num-workers 0, --backbone resnet50, --shot 1, --skip-eval
#
# LOSS: --loss CE is the argparse default (train_ablation.py:28) and is
#   what the 6k DeepCrack/CrackForest runs use. Kept explicit so this
#   script is grep-able and doesn't drift if the default ever changes.
#   The alternative --loss weightedCE calls util/utils.py:calc_crack_
#   pixel_weight which has a class-2 filter bug at :34 (it keeps only
#   masks that do NOT contain class 2, which is inverted for LCSD where
#   class 2 IS a valid class). We never use weightedCE.
#
# CLASS COUNT: --n-class 2 for LCSD (n_class_map at train_ablation.py:152
#   and test_ablation.py:141 already give LCSD -> 2, so this flag is a
#   belt-and-braces guard against someone editing the map). DeepCrack /
#   CrackForest are n_class=1; running LCSD with the wrong value yields
#   0 kept val ids, not a crash — a loud but easy-to-miss failure.
#
# VARIANT TAGS (mirrors DeepCrack/CrackForest outdir layout):
#   A     -> ssp                       (--no-decomp --no-aspp --no-pfm)
#   A'    -> A_prime                   (--no-decomp --no-aspp --no-pfm --no-ssp)
#   D     -> decomp_aspp_pfm_ssp       (all four modules on)
#   E     -> decomp_aspp_pfm           (--no-ssp, four-module chain minus SSP)
#   H     -> aspp_ssp                  (--no-decomp --no-pfm; ASPP+SSP, fills
#                                       the loud-face grid hole)
#   A' needs --out-dir to override the auto-name: train_ablation.py:145
#   builds variant_tag = 'baseline' when all four --no-* flags are on.
#
# KNOWN STATE: train_ablation.py:155 val_episodes_map says LCSD = 41 but
#   ImageSets/val.txt has 40 lines. This map value is a dead parameter —
#   FewShot.__len__ (dataset/fewshot.py:141) returns len(self.ids), so
#   val_episodes never reaches length. DeepCrack's map says 108 but kept
#   is 97; CrackForest's says 24 but kept is 11 — all of them are dead.
#   The --skip-eval flag is what makes the map irrelevant, not the value.
#
# WHAT RUNS (5 serial on RTX 3050 Laptop 4GB, ~150 min estimated by
#   extrapolating from DeepCrack 6k per-iter rates: A ~12 min, A' ~8 min,
#   D ~49 min, E ~34 min, H ~55 min):
#   A   × LCSD seed0   variant tag ssp
#   A'  × LCSD seed0   variant tag A_prime
#   D   × LCSD seed0   variant tag decomp_aspp_pfm_ssp
#   E   × LCSD seed0   variant tag decomp_aspp_pfm
#   H   × LCSD seed0   variant tag aspp_ssp
#   Output: outdir/ablation_6k/LCSD/<tag>/seed0/
#
#   D DeepCrack's 119 min is a GPU-contended outlier (E/G on the same
#   dataset ran in 34/47 min). Extrapolate by ms/iter, not by D's total.
#
# RESUME: NOT IMPLEMENTED (same limitation as run_b_6k.sh / run_g_6k.sh).

set -e
set -o pipefail

mkdir -p ablation_scripts/lcsd_run/logs

SMOKE=${SMOKE:-0}
if [ "$SMOKE" = "1" ]; then
    EPISODE=10
    SNAPSHOT=5
    LABEL="smoke"
else
    EPISODE=6000
    SNAPSHOT=1000
    LABEL="6k"
fi

run_variant() {
    local variant=$1
    local tag=$2
    local flags=$3
    local seed=${4:-0}
    local ds=LCSD
    local out="outdir/ablation_6k/$ds/$tag/seed${seed}"
    local log="ablation_scripts/lcsd_run/logs/${variant}_${ds}_seed${seed}.txt"
    local root="./Datasets_CrackNex/$ds"

    echo "==================================================================="
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] LCSD $LABEL: variant=$variant"
    echo "  Out dir: $out"
    echo "  Flags:   $flags"
    echo "==================================================================="
    date '+%Y-%m-%d %H:%M:%S start' | tee "$log"
    python -W ignore train_ablation.py \
      --dataset "$ds" --data-root "$root" \
      --backbone resnet50 --shot 1 --episode "$EPISODE" --snapshot "$SNAPSHOT" \
      --n-class 2 --crop-size 256 --num-workers 0 --skip-eval --loss CE \
      --seed "$seed" \
      --out-dir "$out" \
      $flags \
      2>&1 | tee -a "$log"
    date '+%Y-%m-%d %H:%M:%S done' | tee -a "$log"
}

MODE=${1:-full}
if [ "$MODE" = "list" ]; then
    echo "=== LCSD $LABEL plan ==="
    echo "  Out dir: outdir/ablation_6k/LCSD/<tag>/seed0/"
    echo "  Config:  episode=$EPISODE, snapshot=$SNAPSHOT, crop 256, fp32,"
    echo "           num_workers 0, --n-class 2, --loss CE, --skip-eval"
    echo ""
    echo "  Runs:"
    echo "    A   -> ssp                   (--no-decomp --no-aspp --no-pfm)"
    echo "    A'  -> A_prime               (--no-decomp --no-aspp --no-pfm --no-ssp)"
    echo "    D   -> decomp_aspp_pfm_ssp   (all modules on)"
    echo "    E   -> decomp_aspp_pfm       (--no-ssp)"
    echo "    H   -> aspp_ssp              (--no-decomp --no-pfm)"
    if [ "$SMOKE" = "1" ]; then
        echo "  Mode:  SMOKE (episode=10, snapshot=5) — launch-path check only"
    else
        echo "  Mode:  FULL  (~150 min estimated across 5 variants)"
    fi
    exit 0
fi

run_variant A    ssp                  "--no-decomp --no-aspp --no-pfm"     0
run_variant "A'" A_prime              "--no-decomp --no-aspp --no-pfm --no-ssp" 0
run_variant D    decomp_aspp_pfm_ssp  ""                                    0
run_variant E    decomp_aspp_pfm      "--no-ssp"                            0
run_variant H    aspp_ssp             "--no-decomp --no-pfm"                 0

echo "=== LCSD $LABEL complete ==="
echo "Next:"
echo "  python evaluate_all.py --glob 'outdir/ablation_6k/LCSD/**/*.pth' \\"
echo "    --table-out results/LCSD_ablation.md"
echo "  GLOB PITFALLS (both verified on this tree):"
echo "    1. Single quotes keep ** intact. Unquoted, bash eats one star and"
echo "       Python sees only '**/*.pth' which drops the direct seed0/ level."
echo "    2. '***' does NOT mean 'three or more'. It means 'exactly 3 path"
echo "       components' — returns 0 on this tree. evaluate_all.py then"
echo "       exits with an empty table and no SKIP messages."
echo "    3. '**/*.pth' (recursive) also works; it picks up any depth."
echo "  evaluate_all.py --tag filters by ONE tag; not needed since"
echo "  TAG_TO_MODULES now covers all 5 tags."
echo "  Then: python 02-期刊/sync_repro600_6k.py && python 02-期刊/make_deliverables.py"
