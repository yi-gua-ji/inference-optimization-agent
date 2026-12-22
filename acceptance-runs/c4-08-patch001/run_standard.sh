#!/bin/bash
# c4-08 standard: baseline (/tmp/micro-src) vs scheduler-patch-001
# attempt-0002. S1-S6 x 2 pairs (pair01 = a->ap AB, pair02 = ap->a BA),
# formal preset (500 samples, 50 warmup), off_timed, one independent
# python process per batch, taskset -c 8, serial under flock.
# A 10s resource monitor samples load/mem/CPU into resources.jsonl.
set -u
cd ~/experiments/inference-optimization-agent
source .venv/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_CACHE=cache/test-fixtures
export PYTHONHASHSEED=42 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
ACC=acceptance-runs/c4-08-patch001
BASE_WT=/tmp/micro-src
PATCH_WT=candidate-workspaces/scheduler-patch-001/attempt-0002/source
STAMP=$(date +%Y%m%d-%H%M%S)
CAMP=experiments/microbenchmark/campaigns/c4-08-standard-$STAMP
mkdir -p $CAMP/batches
echo "campaign: $CAMP"

# ---- 10s resource monitor (whole run, stopped at the end) ----
(
  while true; do
    ts=$(date -Is)
    load=$(cut -d' ' -f1-3 /proc/loadavg | tr ' ' ',')
    mem=$(awk '/MemAvailable/ {print $2}' /proc/meminfo)
    cpu=$(ps -eo pcpu,comm | awk '$2 ~ /python|pytest/ {s+=$1} END {print s+0}')
    echo "{\"ts\": \"$ts\", \"load1\": ${load%%,*}, \"mem_avail_kb\": $mem, \"bench_cpu_pct_sum\": $cpu}" >> $CAMP/resources.jsonl
    sleep 10
  done
) &
MON=$!
cleanup() { kill $MON 2>/dev/null; }
trap cleanup EXIT

exec 9>/tmp/weekend-gpu.lock
flock 9
fail=0
run_batch() {
  local bid=$1 wt=$2
  echo "[$(date -Is)] batch $bid (worktree=$wt)"
  taskset -c 8 python -m microbench.benchmark_scheduler \
    --worktree $wt \
    --golden experiments/microbenchmark/golden --gc-policy off_timed \
    --scenarios S1 S2 S3 S4 S5 S6 --samples 500 --warmup 50 \
    --batch-id $bid \
    --output $CAMP/batches/batch-$bid || fail=1
}
# AB pair: baseline first
run_batch pair01-a $BASE_WT
run_batch pair01-ap $PATCH_WT
# BA pair: patch first
run_batch pair02-ap $PATCH_WT
run_batch pair02-a $BASE_WT
echo "STANDARD-BATCHES-EXIT $fail"
python -m microbench.pair_deltas --campaign $CAMP --pairs 2 || fail=1
echo "STANDARD-DONE $fail CAMP=$CAMP"
