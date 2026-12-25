#!/bin/bash
# Weekend GPU Campaign - QUEUE 3: long-context pilot + tail latency +
# extended matrix. Blocks on the same flock (chains after queue 2).
exec 9>/tmp/weekend-gpu.lock
echo "$(date -Is) queue3 waiting for lock..." >> weekend-runs/weekend-20261218/events.jsonl
flock 9
set -u
ROOT=~/experiments/inference-optimization-agent
CAMP=weekend-runs/weekend-20261218
cd $ROOT
source .venv/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_CACHE=cache/test-fixtures
export PYTHONHASHSEED=42 OMP_NUM_THREADS=1
T=$CAMP/tasks
date -Is > $CAMP/queue3_started_at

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

# Q3-01: long-context pilot (4096, 16 requests) - gates the long tasks
run_task lc_pilot_4096 \
  "python -m ioa.bench --config configs/smoke-4090.json --input-len 2048 --max-model-len 4096"

# Q3-02..Q3-09: long-context matrix (1024/2048 x c1/c2, 2 reps each)
for rep in 1 2; do
  for spec in "1024 1" "1024 2" "2048 1" "2048 2"; do
    read -r IL CON <<< "$spec"
    run_task lc_in${IL}_c$CON\_r$rep \
      "python -m ioa.bench --config configs/smoke-4090.json --input-len $IL --concurrency $CON --max-model-len 4096"
  done
done

# Q3-10..Q3-17: tail latency - larger request counts (128/256) x key loads
for nr in 128 256; do
  for spec in "128 1" "128 2" "512 1" "512 2"; do
    read -r IL CON <<< "$spec"
    run_task tail_r${nr}_in${IL}_c$CON \
      "python -m ioa.bench --config configs/smoke-4090.json --input-len $IL --concurrency $CON --num-requests $nr"
  done
done

echo "$(date -Is) QUEUE3 COMPLETE" >> $CAMP/events.jsonl
echo "QUEUE3 COMPLETE"
