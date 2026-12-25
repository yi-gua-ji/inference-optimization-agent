#!/bin/bash
# gpu_queue7.sh: C4-07 CPU serial injection calibration.
# 4 tiers spin_0us / 7us / 37us / 111us; S4 scenario; a arm = pristine
# /tmp/micro-src; ap arm = the tier's spin worktree; 10 AB/BA pairs per
# tier, taskset -c 8, --samples 500 --warmup 50, pair_deltas after each
# tier. Strictly serial (this script holds the same flock as queue6 and
# blocks until it is released; never runs two microbenchmarks at once).
#
# spin_0us tier: no injection exists for 0us, so the pure-wrapper control
# uses the frozen baseline candidate source (a pristine copy at a
# different path) as the ap arm, per the C4-07 plan.
echo $$ > weekend-runs/weekend-20261218/queue7.pid
exec 9>/tmp/weekend-gpu.lock
flock 9
set -u
ROOT=~/experiments/inference-optimization-agent
CAMP=weekend-runs/weekend-20261218
cd $ROOT
source .venv/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_CACHE=cache/test-fixtures PYTHONHASHSEED=42
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
T=$CAMP/tasks
mkdir -p $CAMP/logs $T
date -Is > $CAMP/queue7_started_at

run_task() {
  local name=$1; shift
  local marker=$T/$name.exit
  if [[ -f $marker && $(cat $marker) == "0" ]]; then
    echo "$(date -Is) SKIP $name" >> $CAMP/events.jsonl
    return 0
  fi
  echo "$(date -Is) START $name" >> $CAMP/events.jsonl
  bash -c "$@" > $CAMP/logs/$name.log 2>&1
  echo $? > $marker
  echo "$(date -Is) END $name exit=$(cat $marker)" >> $CAMP/events.jsonl
  return 0
}

STAMP=$(date +%Y%m%d-%H%M%S)
BASE_WS=$(ls -1d candidate-workspaces/baseline/attempt-* | sort | tail -1)
SPIN111_WS=$(ls -1d candidate-workspaces/spin-111us/attempt-* | sort | tail -1)

spin_tier() {
  # $1 = tier name, $2 = ap-arm worktree (a arm is always /tmp/micro-src)
  local us=$1 APWT=$2
  local camp=experiments/microbenchmark/campaigns/c4-07-spin${us}-$STAMP
  mkdir -p $camp/batches
  local fail=0 pair variant order wt rc
  for pair in 1 2 3 4 5 6 7 8 9 10; do
    if [ $((pair % 2)) -eq 1 ]; then order="a ap"; else order="ap a"; fi
    for variant in $order; do
      wt=/tmp/micro-src
      [ "$variant" = "ap" ] && wt=$APWT
      taskset -c 8 python -m microbench.benchmark_scheduler \
        --worktree $wt \
        --golden experiments/microbenchmark/golden --gc-policy off_timed \
        --scenarios S4 --samples 500 --warmup 50 \
        --batch-id pair$(printf %02d $pair)-$variant \
        --output $camp/batches/batch-pair$(printf %02d $pair)-$variant
      rc=$?
      echo "$(date -Is) q7_spin$us pair$(printf %02d $pair) $variant exit=$rc" >> weekend-runs/weekend-20261218/logs/q7_spin$us.progress.log
      [ $rc -ne 0 ] && fail=1
    done
    python -m microbench.pair_deltas --campaign $camp --pairs $pair || fail=1
  done
  return $fail
}
export -f spin_tier

run_task q7_spin0   "spin_tier 0   $BASE_WS/source"
run_task q7_spin7   "spin_tier 7   /tmp/micro-src-c7"
run_task q7_spin37  "spin_tier 37  /tmp/micro-src-c37"
run_task q7_spin111 "spin_tier 111 $SPIN111_WS/source"

echo "$(date -Is) QUEUE7 COMPLETE" >> $CAMP/events.jsonl
echo QUEUE7 COMPLETE
