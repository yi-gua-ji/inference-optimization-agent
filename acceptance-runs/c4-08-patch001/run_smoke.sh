#!/bin/bash
# c4-08 smoke: baseline (/tmp/micro-src) vs scheduler-patch-001 attempt-0002.
# S1+S4, 40 samples + 10 warmup, taskset -c 8, serial, flock, AB/BA balanced
# (pair01 = a->ap, pair02 = ap->a).
set -u
cd ~/experiments/inference-optimization-agent
source .venv/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_CACHE=cache/test-fixtures
export PYTHONHASHSEED=42 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
ACC=acceptance-runs/c4-08-patch001
BASE_WT=/tmp/micro-src
PATCH_WT=candidate-workspaces/scheduler-patch-001/attempt-0002/source
STAMP=$(date +%Y%m%d-%H%M%S)
CAMP=experiments/microbenchmark/campaigns/c4-08-smoke-$STAMP
mkdir -p $CAMP/batches
echo "campaign: $CAMP"
exec 9>/tmp/weekend-gpu.lock
flock 9
fail=0
run_batch() {
  local bid=$1 wt=$2
  echo "[$(date -Is)] batch $bid (worktree=$wt)"
  taskset -c 8 python -m microbench.benchmark_scheduler \
    --worktree $wt \
    --golden experiments/microbenchmark/golden --gc-policy off_timed \
    --scenarios S1 S4 --samples 40 --warmup 10 \
    --batch-id $bid \
    --output $CAMP/batches/batch-$bid || fail=1
}
# AB pair: baseline first
run_batch pair01-a $BASE_WT
run_batch pair01-ap $PATCH_WT
# BA pair: patch first
run_batch pair02-ap $PATCH_WT
run_batch pair02-a $BASE_WT
echo "SMOKE-BATCHES-EXIT $fail"
python -m microbench.pair_deltas --campaign $CAMP --pairs 2 || fail=1
echo "SMOKE-DONE $fail CAMP=$CAMP"
