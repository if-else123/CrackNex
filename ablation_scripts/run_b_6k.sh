#!/bin/bash
# B run: 6000ep crop 256 ablation with seed isolation check.
#
# WHY NEW DIR: outdir/ablation_6k/ — NOT outdir/ablation_repro/.
# The 600ep repro weights live in ablation_repro/ and their summary.json files
# are the canonical Repro block in the paper tables. Naming weights as
# *_final.pth means a 6000ep rerun in the same dir would silently overwrite
# the 600ep weights and erase the 600ep-vs-6000ep comparison. ablation_6k/
# keeps them separate.
#
# WHAT RUNS (12 serial):
#   10: A, B, C, D, E  ×  DeepCrack, CrackForest  ×  seed 0
#   2:  A seed 1 (baseline variance), E seed 1 (SSP contribution variance)
#       → SSP sign flips between datasets and between crop 400/6000ep vs
#         crop 256/600ep; E-vs-D is the direct measure of that sign.
#         Not adding A seed 1: A=74.52±0.79 vs D=73.54±0.23 is already
#         resolved by per-seed std; SSP contribution is the open question.
#
# CONFIG (matches legacy except crop):
#   --episode 6000  (legacy match — paper-grade budget)
#   --crop-size 256 (RTX 3050 Laptop 4GB fit — legacy used 400 which was
#                    too large for the laptop; smallest config change that
#                    keeps a single-crop comparison)
#   --snapshot 1000 (30 snapshots over 6000ep)
#   --num-workers 0 (dataset is small; worker fork overhead eats parallel gain)
#   fp32            (fp16 gave all-NaN on this GPU, Day 1 calibration)
#   --skip-eval     (eval is separate; test_ablation.py handles it)
#
# LR schedule is UNaffected by --snapshot:
#   total_iters = episode // batch_size = 6000
#   lr_decay_iters = [2000, 4000]
#   so 6000ep/1000snap and 6000ep/200snap are the SAME curve — snapshot only
#   changes checkpoint frequency, not optimizer trajectory.
#
# RESUME: NOT IMPLEMENTED (train_ablation.py writes _resume_latest.pth every
# epoch but never torch.load's it). Expected loss if a run crashes:
#   worst case 46 min (D), expected loss across 12 runs ≈ 5% ≈ 18 min.
# Adding resume is deferred to LCSD runs (multi-hour).
#
# ETA (from Day 1 calibration, linear scale 600ep → 6000ep):
#   A: 79s   ×10 ≈ 13 min    D: 4.6min ×10 ≈ 46 min
#   B:  ~2.5min ×10 ≈ 25 min  E:  ~4min  ×10 ≈ 40 min
#   C:  ~3min  ×10 ≈ 30 min
#   DeepCrack ≈ 144 min, CrackForest ≈ 144 min
#   + seed1: A (13 min) + E (40 min) = 53 min
#   TOTAL ≈ 5.7 hours (~6 hours with filesystem overhead)
#
# OUTPUT PATHS (one JSON sidecar per run — no annotate needed after this):
#   outdir/ablation_6k/<DS>/<tag>/seed{0,1}/
#     ├── resnet50_1shot_<variant>_final.pth    (model weights)
#     └── train_config.json                     (crop, episode, seed, git, cmd)
#
# LOGS:
#   ablation_scripts/b_run/logs/<tag>_<DS>_seed<N>.txt
#
# POST-TRAIN:
#   python evaluate_all.py --outdir outdir/ablation_6k --savepath results_b6k
#   # then sync into 02-期刊/data/ and regenerate deliverables
#
# USAGE:
#   cd 01-毕设原始材料/项目代码-CrackNex
#   bash ablation_scripts/run_b_6k.sh          # full 12-run suite
#   bash ablation_scripts/run_b_6k.sh smoke    # just A DeepCrack seed0 (~13 min)
#   bash ablation_scripts/run_b_6k.sh list     # print what would run, then exit

set -e
set -o pipefail

MODE=${1:-full}
if [ "$MODE" = "list" ]; then
    echo "=== B run 6k plan ==="
    echo "  Out dir: outdir/ablation_6k/"
    echo "  Episodes: 6000, crop: 256, snapshot: 1000, fp32, num_workers 0"
    echo "  10 seed-0: A,B,C,D,E × DeepCrack,CrackForest"
    echo "  2 seed-1: A, E (baseline + SSP control)"
    echo "  ETA ≈ 6 hours"
    exit 0
elif [ "$MODE" = "smoke" ]; then
    echo "=== B run 6k SMOKE (A DeepCrack seed 0 only, ~13 min) ==="
    run_variant A DeepCrack 0
    exit 0
elif [ "$MODE" != "full" ]; then
    echo "Unknown mode: $MODE (use: full | smoke | list)"
    exit 1
fi

mkdir -p ablation_scripts/b_run/logs

# Single source of truth for the 6k run so flags don't drift from the
# original run_variant_*.sh defaults (which use --episode 600 --snapshot 200).
# Variant flag layout matches original ablation_scripts/:
#   A: --no-decomp --no-aspp --no-pfm       (SSP only)
#   B: --no-aspp --no-pfm                   (+ Decomp)
#   C: --no-aspp                            (+ Decomp + PFM)
#   D: (all on)                             (full: Decomp + ASPP + PFM + SSP)
#   E: --no-ssp                             (full minus SSP)

run_variant() {
    local variant=$1 ds=$2 seed=$3
    local out="outdir/ablation_6k/$ds/${variant}/seed${seed}"
    local log="ablation_scripts/b_run/logs/${variant}_${ds}_seed${seed}.txt"
    local root="./Datasets_CrackNex/$ds"

    local flags=""
    case $variant in
        A) flags="--no-decomp --no-aspp --no-pfm" ;;
        B) flags="--no-aspp --no-pfm" ;;
        C) flags="--no-aspp" ;;
        D) flags="" ;;
        E) flags="--no-ssp" ;;
    esac

    echo "==================================================================="
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] B run 6k: variant=$variant ds=$ds seed=$seed"
    echo "  Out dir: $out"
    echo "  Flags:   $flags"
    echo "==================================================================="
    date '+%Y-%m-%d %H:%M:%S start' | tee "$log"
    python -W ignore train_ablation.py \
      --dataset "$ds" --data-root "$root" \
      --backbone resnet50 --shot 1 --episode 6000 --snapshot 1000 \
      --n-class 1 --crop-size 256 --num-workers 0 --skip-eval \
      --seed "$seed" \
      --out-dir "$out" \
      $flags \
      2>&1 | tee -a "$log"
    date '+%Y-%m-%d %H:%M:%S done' | tee -a "$log"
}

START=$(date +%s)

echo "=== B run 6k: full 12-run suite ==="
echo "Starting: $(date)"
echo ""

for ds in DeepCrack CrackForest; do
    for v in A B C D E; do
        run_variant "$v" "$ds" 0
    done
done

# Seed-1 pair: A (baseline variance) + E (SSP control variance)
run_variant A DeepCrack 1
run_variant E DeepCrack 1

END=$(date +%s)
echo ""
echo "=== B run 6k complete ==="
echo "Elapsed: $(( (END - START) / 60 )) min"
echo ""
echo "Next steps:"
echo "  python evaluate_all.py --outdir outdir/ablation_6k --savepath results_b6k"
echo "  # then sync into 02-期刊/data/ and regenerate deliverables"
