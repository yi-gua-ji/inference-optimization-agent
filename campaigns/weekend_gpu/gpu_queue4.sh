#!/bin/bash
# Weekend GPU Campaign - QUEUE 4: Nsight profiling of representative loads.
exec 9>/tmp/weekend-gpu.lock
echo "$(date -Is) queue4 waiting for lock..." >> weekend-runs/weekend-20261218/events.jsonl
flock 9
set -u
ROOT=~/experiments/inference-optimization-agent
CAMP=weekend-runs/weekend-20261218
cd $ROOT
source .venv/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_CACHE=cache/test-fixtures PYTHONHASHSEED=42
T=$CAMP/tasks
date -Is > $CAMP/queue4_started_at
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
# 4 representative profiling configs (nsys trace -> sqlite export)
run_task prof_g1_128c1 "python3 -m ioa.run_profiler acceptance-runs/weekend-20261218/profiling/g1-128c1 --input-len 128 --concurrency 1"
run_task prof_g2_128c8 "python3 -m ioa.run_profiler acceptance-runs/weekend-20261218/profiling/g2-128c8 --input-len 128 --concurrency 8"
run_task prof_g3_512c4 "python3 -m ioa.run_profiler acceptance-runs/weekend-20261218/profiling/g3-512c4 --input-len 512 --concurrency 4"
run_task prof_g4_2048c1 "python3 -m ioa.run_profiler acceptance-runs/weekend-20261218/profiling/g4-2048c1 --input-len 2048 --max-model-len 4096 --concurrency 1"
echo "$(date -Is) QUEUE4 COMPLETE" >> $CAMP/events.jsonl
echo QUEUE4 COMPLETE
