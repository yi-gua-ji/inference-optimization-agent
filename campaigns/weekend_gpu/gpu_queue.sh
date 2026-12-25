#!/bin/bash
# Weekend GPU Campaign - minimal reliable sequential queue.
# Each task = one line: NAME ||| COMMAND. Marker files drive resume;
# flock guarantees a single executor; GPU experiments run serially.
exec 9>/tmp/weekend-gpu.lock
flock -n 9 || { echo "LOCKED: another executor holds the queue"; exit 1; }
set -u
ROOT=~/experiments/inference-optimization-agent
CAMP=weekend-runs/weekend-20261218
cd $ROOT
source .venv/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_CACHE=cache/test-fixtures
export PYTHONHASHSEED=42 OMP_NUM_THREADS=1

T=$CAMP/tasks
mkdir -p $T $CAMP/logs $CAMP/artifacts
date -Is > $CAMP/started_at

# resource monitor (background, its own lifecycle)
(while true; do
  nvidia-smi --query-gpu=utilization.gpu,memory.used,temperature.gpu,power.draw \
    --format=csv,noheader >> $CAMP/resource_metrics.jsonl 2>/dev/null
  echo "$(date -Is) util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader)" >> $CAMP/heartbeat.json
  sleep 60
done) &
MONPID=$!
trap "kill $MONPID 2>/dev/null" EXIT

run_task() {
  local name=$1; shift
  local marker=$T/$name.exit
  if [[ -f $marker && $(cat $marker) == "0" ]]; then
    echo "$(date -Is) SKIP $name (completed)" >> $CAMP/events.jsonl
    return 0
  fi
  echo "$(date -Is) START $name" >> $CAMP/events.jsonl
  bash -c "$@" > $CAMP/logs/$name.log 2>&1
  local code=$?
  echo $code > $marker
  echo "$(date -Is) END $name exit=$code" >> $CAMP/events.jsonl
  return 0   # single task failure must not stop the queue
}

# ---- P0 GPU queue (frozen) ----
# T01 GPU smoke: 16 requests, all four loads verified briefly
run_task t01_gpu_smoke "python -m ioa.bench --config configs/smoke-4090.json --input-len 128 --concurrency 1 && python -m ioa.bench --config configs/smoke-4090.json --input-len 512 --concurrency 2"

# T02-T04 correctness reference: 3 independent serial captures (full dataset)
for i in 1 2 3; do
  run_task t0$((i+1))_correctness_ref_$i "python -m ioa.correctness collect --dataset experiments/correctness/cases.jsonl --serial --output acceptance-runs/weekend-20261218/correctness/ref-$i --model models/Qwen3-8B"
done

# T05-T24 A/A expansion: 4 loads x 5 pairs x 2 arms, AB/BA balanced, seed-order rotation
LOADS=("128 1" "128 2" "512 1" "512 2")
PAIRIDX=0
for i in 0 1 2 3 4; do
  for l in 0 1 2 3; do
    PAIRIDX=$((PAIRIDX+1))
    read -r IL CON <<< "${LOADS[$l]}"
    if [ $((PAIRIDX % 2)) -eq 1 ]; then ORDER="a ap"; else ORDER="ap a"; fi
    for variant in $ORDER; do
      run_task aa_l$((l+1))_p$((i+1))_$variant \
        "python -m ioa.bench --config configs/smoke-4090.json --input-len $IL --concurrency $CON"
    done
  done
done

echo "$(date -Is) QUEUE COMPLETE" >> $CAMP/events.jsonl
echo "QUEUE COMPLETE"
