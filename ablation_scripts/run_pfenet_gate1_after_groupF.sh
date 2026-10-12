#!/usr/bin/env bash
# PFENet Gate 1 (shape + memory probe) chained behind the Group F OSLSM runs.
# It creates no training artifacts and no accuracy number: it answers only
# "does it fit in 4 GB at our crop". The >3.6 GiB drop rule from plan v1.9 is
# applied by hand after reading the JSON, not enforced here.
set -u

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

LOGDIR="outdir/baselines/_logs"
DONE_MARKER="$LOGDIR/deliverables_full.log"     # last step of the OSLSM chain
BASELINE_JSON="outdir/baselines/CrackForest/oslsm_ridge/seed0/eval_oslsm.json"

echo "[$(date '+%F %H:%M:%S')] Gate 1 waiter: blocking until the OSLSM chain finishes"
WAITED=0
while [ ! -f "$DONE_MARKER" ] && [ ! -f "$BASELINE_JSON" ]; do
  sleep 30
  WAITED=$((WAITED + 30))
  if [ "$WAITED" -ge 10800 ]; then
    echo "[$(date '+%H:%M:%S')] TIMEOUT (3 h) waiting for OSLSM -- not running Gate 1"
    exit 1
  fi
done
sleep 20   # let any trailing CUDA context tear down
echo "[$(date '+%F %H:%M:%S')] OSLSM chain seen done ($((WAITED / 60)) min), running Gate 1"

python pfenet_gate1_probe.py --out "outdir/baselines/_pfenet_gate1.json" \
  2>&1 | tee "$LOGDIR/pfenet_gate1.log"
echo "GATE 1 FINISHED $(date '+%F %H:%M:%S')"
