#!/bin/bash
# Weekend GPU Campaign - QUEUE 2. flocks the SAME lock as queue 1: it
# BLOCKS here until queue 1 releases, then auto-chains.
exec 9>/tmp/weekend-gpu.lock
echo "$(date -Is) queue2 waiting for queue1 lock..." >> weekend-runs/weekend-20261218/events.jsonl
flock 9   # blocking wait - auto接力
set -u
ROOT=~/experiments/inference-optimization-agent
CAMP=weekend-runs/weekend-20261218
cd $ROOT
source .venv/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_CACHE=cache/test-fixtures
export PYTHONHASHSEED=42 OMP_NUM_THREADS=1
T=$CAMP/tasks
date -Is > $CAMP/queue2_started_at

# enhanced monitor: 10s sampling with SM/memory clocks
(while true; do
  echo "$(date -Is),$(nvidia-smi --query-gpu=utilization.gpu,memory.used,temperature.gpu,power.draw,clocks.sm,clocks.mem --format=csv,noheader)" \
    >> $CAMP/resource_metrics_v2.jsonl 2>/dev/null
  sleep 10
done) &
MONPID=$!
trap "kill $MONPID 2>/dev/null" EXIT

run_task() {
  local name=$1; shift
  local marker=$T/$name.exit
  if [[ -f $marker && $(cat $marker) == "0" ]]; then
    echo "$(date -Is) SKIP $name" >> $CAMP/events.jsonl; return 0
  fi
  echo "$(date -Is) START $name" >> $CAMP/events.jsonl
  bash -c "$@" > $CAMP/logs/$name.log 2>&1
  echo $? > $marker
  echo "$(date -Is) END $name exit=$(cat $marker)" >> $CAMP/events.jsonl
  return 0
}

# Q2-01..Q2-40: A/A reverse-order supplement, 4 loads x 5 pairs
LOADS=("128 1" "128 2" "512 1" "512 2")
IDX=0
for i in 1 2 3 4 5; do
  for l in 0 1 2 3; do
    IDX=$((IDX+1))
    read -r IL CON <<< "${LOADS[$l]}"
    if [ $((IDX % 2)) -eq 1 ]; then ORDER="ap a"; else ORDER="a ap"; fi
    for variant in $ORDER; do
      run_task aa2_l$((l+1))_p$((i+1))_$variant \
        "python -m ioa.bench --config configs/smoke-4090.json --input-len $IL --concurrency $CON"
    done
  done
done

# Q2-41..Q2-44: E3/E4 extra independent repeats (noise study)
for i in 6 7; do
  for spec in "512 1" "512 2"; do
    read -r IL CON <<< "$spec"
    run_task e34_rep_$i\_c$CON \
      "python -m ioa.bench --config configs/smoke-4090.json --input-len $IL --concurrency $CON"
  done
done

# Q2-45..Q2-48: long-input matrix (1024/2048 x c1/c2)
for spec in "1024 1" "1024 2" "2048 1" "2048 2"; do
  read -r IL CON <<< "$spec"
  run_task matrix_in${IL}_c$CON \
    "python -m ioa.bench --config configs/smoke-4090.json --input-len $IL --concurrency $CON"
done

echo "$(date -Is) QUEUE2 COMPLETE" >> $CAMP/events.jsonl
echo "QUEUE2 COMPLETE"
