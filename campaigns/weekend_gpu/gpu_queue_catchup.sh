#!/bin/bash
# C4-07.5 server-side catch-up queue - runs the three P0 experiments
# prepared before the outage. BLOCKS on the campaign flock; each task
# has a marker file so a re-run resumes rather than repeats.
exec 9>/tmp/weekend-gpu.lock
flock 9
set -u
ROOT=~/experiments/inference-optimization-agent
CAMP=weekend-runs/weekend-20261218
cd $ROOT
source .venv/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_CACHE=cache/test-fixtures
export PYTHONHASHSEED=42 OMP_NUM_THREADS=1
T=$CAMP/tasks
mkdir -p $T $CAMP/logs
date -Is > $CAMP/c4-07.5-started_at

run_task() {
  local name=$1; shift
  local marker=$T/$name.exit
  [[ -f $marker && $(cat $marker) == "0" ]] && {
    echo "$(date -Is) SKIP $name" >> $CAMP/events.jsonl; return 0; }
  echo "$(date -Is) START $name" >> $CAMP/events.jsonl
  bash -c "$@" > $CAMP/logs/$name.log 2>&1
  echo $? > $marker
  echo "$(date -Is) END $name exit=$(cat $marker)" >> $CAMP/events.jsonl
  return 0
}

# P0-1: real noop model-output correctness (100-case frozen reference)
run_task p01_model_output "python3 acceptance-runs/c4-07-noop/p0-1/collect_noop.py"
# P0-2: D1-D4 pilots on S1/S2/S4 (CPU8 serial, inside pilot.sh)
run_task p02_dd_pilots "bash acceptance-runs/c4-07-noop/p0-2/pilot.sh"
# P0-3: real GPU serving identity smoke (baseline vs noop, scheduler sha proof)
run_task p03_serving_smoke "bash acceptance-runs/c4-07-noop/p0-3-identity/smoke.sh"

echo "$(date -Is) C4-07.5 CATCHUP COMPLETE" >> $CAMP/events.jsonl
echo CATCHUP COMPLETE
