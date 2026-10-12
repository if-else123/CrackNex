#!/usr/bin/env bash
# Group F (OSLSM re-implementation) + the CPU-side deliverable steps, chained
# behind the Group S queue: this card has 4 GB and one job at a time, so nothing
# here touches the GPU until run_groupS_supervised.sh prints its finish marker.
#
# Every step is independent and non-fatal: a crash in one combo still lets the
# others run, and each writes its own log under outdir/baselines/_logs/.
set -u

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

MASTER="outdir/baselines/_logs/master.log"
LOGDIR="outdir/baselines/_logs"
DATA="./Datasets_CrackNex"
# the journal folder is a cousin, not a sibling: repo lives under 01-*/
JOURNAL="$(cd "$ROOT/../../02-期刊" && pwd)"

echo "[$(date '+%F %H:%M:%S')] waiter start: blocking until Group S finishes"

# ---- 0. wait for the Group S queue ----------------------------------------
# Bail out after 4 h so a dead master loop cannot leave this script spinning.
WAITED=0
while ! grep -aq "ALL GROUP S RUNS FINISHED" "$MASTER" 2>/dev/null; do
  sleep 30
  WAITED=$((WAITED + 30))
  if [ "$WAITED" -ge 14400 ]; then
    echo "[$(date '+%H:%M:%S')] TIMEOUT waiting for Group S (4 h) -- aborting"
    exit 1
  fi
done
echo "[$(date '+%F %H:%M:%S')] Group S marker seen after $((WAITED / 60)) min"

# ---- 1. CPU: provenance + archive + deliverables (Group S rows only) ------
python backfill_baseline_provenance.py 2>&1 | tee "$LOGDIR/provenance.log"
python "$JOURNAL/make_baseline_deliverables.py" 2>&1 | tee "$LOGDIR/deliverables_groupS_only.log"

# ---- 2. GPU: OSLSM, 2 heads x 2 datasets ----------------------------------
# Training-free (frozen ImageNet VGG16), so no episode/crop/lr to sweep: the only
# knobs are the head (paper hashing vs our closed-form ridge substitute) and the
# 5 eval seeds over the same FewShot val ids as the 6k grid.
for head in hash ridge; do
  for ds in DeepCrack CrackForest; do
    out="outdir/baselines/$ds/oslsm_$head/seed0"
    if [ -f "$out/eval_oslsm.json" ]; then
      echo "[skip] $ds/oslsm_$head already has eval_oslsm.json"
      continue
    fi
    echo "=== [$(date '+%H:%M:%S')] START oslsm_$head/$ds ==="
    python eval_oslsm.py \
      --data-root "$DATA/$ds" --dataset "$ds" \
      --head "$head" --shot 1 --crop-size 256 --seed 0 --hash-seed 0 \
      --num-workers 0 --out-dir "$out" \
      2>&1 | tee "$LOGDIR/oslsm_${ds}_${head}.log"
    echo "=== [$(date '+%H:%M:%S')] DONE  oslsm_$head/$ds (exit ${PIPESTATUS[0]}) ==="
  done
done

# ---- 3. CPU: provenance + archive + deliverables (full table) -------------
python "$JOURNAL/make_baseline_deliverables.py" 2>&1 | tee "$LOGDIR/deliverables_full.log"

echo "ALL GROUP F (OSLSM) STEPS FINISHED $(date '+%F %H:%M:%S')"
