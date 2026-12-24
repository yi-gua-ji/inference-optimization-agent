#!/bin/bash
# c4-08-patch002 formal screening:
#   Phase 1: A/A calibration on S7-D/S8-M (5 pairs AB/BA, both sides baseline)
#   Phase 2: paired A/B baseline vs scheduler-patch-002 (S1-S6 + S7-D + S8-M,
#            2 pairs AB/BA)
# CPU8 serial, off_timed, flock /tmp/weekend-gpu.lock, 500 samples/scenario,
# 50 warmup, one independent python process per batch.
set -u
cd ~/experiments/inference-optimization-agent
source .venv/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_CACHE=cache/test-fixtures
export PYTHONHASHSEED=42 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
ACC=acceptance-runs/c4-08-patch002
BASE=/tmp/micro-src
PATCH=candidate-workspaces/scheduler-patch-002/attempt-0001/source
GOLDEN=experiments/microbenchmark/golden
AA=$ACC/aa-s7d-s8m
AB=$ACC/ab-patch002

exec 9>/tmp/weekend-gpu.lock
flock 9

run_batch() {
  local out=$1 bid=$2 wt=$3; shift 3
  echo "[$(date -Is)] batch $bid worktree=$wt scenarios=$*"
  taskset -c 8 python -m microbench.benchmark_scheduler \
    --worktree "$wt" --golden "$GOLDEN" --gc-policy off_timed \
    --scenarios "$@" --samples 500 --warmup 50 \
    --batch-id "$bid" --output "$out/batches/batch-$bid" || exit 1
}

echo "=== PHASE 1: A/A calibration (S7-D,S8-M, 5 pairs) ==="
mkdir -p $AA/batches
for p in 01 02 03 04 05; do
  if [ $((10#$p % 2)) -eq 1 ]; then
    run_batch $AA "pair$p-a" $BASE S7-D S8-M
    run_batch $AA "pair$p-ap" $BASE S7-D S8-M
  else
    run_batch $AA "pair$p-ap" $BASE S7-D S8-M
    run_batch $AA "pair$p-a" $BASE S7-D S8-M
  fi
done
python -m microbench.pair_deltas --campaign $AA --pairs 5 > $ACC/aa-pair-deltas.log 2>&1
echo "AA-DELTA-EXIT $?"
cat $ACC/aa-pair-deltas.log

echo "=== PHASE 2: paired A/B baseline vs patch-002 (S1-S8, 2 pairs) ==="
mkdir -p $AB/batches
for p in 01 02; do
  if [ $((10#$p % 2)) -eq 1 ]; then
    run_batch $AB "pair$p-a" $BASE S1 S2 S3 S4 S5 S6 S7-D S8-M
    run_batch $AB "pair$p-ap" $PATCH S1 S2 S3 S4 S5 S6 S7-D S8-M
  else
    run_batch $AB "pair$p-ap" $PATCH S1 S2 S3 S4 S5 S6 S7-D S8-M
    run_batch $AB "pair$p-a" $BASE S1 S2 S3 S4 S5 S6 S7-D S8-M
  fi
done
python -m microbench.pair_deltas --campaign $AB --pairs 2 > $ACC/ab-pair-deltas.log 2>&1
echo "AB-DELTA-EXIT $?"
cat $ACC/ab-pair-deltas.log
echo "AA-AB-DONE"
