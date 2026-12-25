#!/bin/bash
exec 9>/tmp/weekend-gpu.lock
flock 9
set -u
ROOT=~/experiments/inference-optimization-agent
CAMP=weekend-runs/weekend-20261218
cd $ROOT
source .venv/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_CACHE=cache/test-fixtures PYTHONHASHSEED=42
T=$CAMP/tasks
date -Is > $CAMP/queue5_started_at
run_task() {
  local name=$1; shift
  local marker=$T/$name.exit
  [[ -f $marker && $(cat $marker) == "0" ]] && { echo "$(date -Is) SKIP $name" >> $CAMP/events.jsonl; return 0; }
  echo "$(date -Is) START $name" >> $CAMP/events.jsonl
  bash -c "$@" > $CAMP/logs/$name.log 2>&1
  echo $? > $marker
  echo "$(date -Is) END $name exit=$(cat $marker)" >> $CAMP/events.jsonl
  return 0
}
run_task load_probe_baseline "python3 scripts/candidate_smoke.py probe baseline"
run_task load_probe_noop "python3 scripts/candidate_smoke.py probe noop"
run_task load_probe_spin111 "python3 scripts/candidate_smoke.py probe spin-111us"
run_task mismatch_reject "python3 scripts/candidate_smoke.py mismatch spin-111us noop"
echo "$(date -Is) QUEUE5 COMPLETE" >> $CAMP/events.jsonl
echo QUEUE5 COMPLETE
