#!/bin/bash
# Fixed C4-05-C rerun: --scenarios is nargs="+" (space separated).
set -u
cd ~/experiments/inference-optimization-agent
source .venv/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONHASHSEED=42 HF_HUB_OFFLINE=1 HF_HUB_CACHE=cache/test-fixtures
export TRANSFORMERS_OFFLINE=1
for us in 7 37 111; do
  for pair in 1 2 3; do
    if [ $((pair % 2)) -eq 1 ]; then order="a ap"; else order="ap a"; fi
    for variant in $order; do
      taskset -c 8 python -m microbench.benchmark_scheduler \
        --worktree /tmp/micro-src-c$us \
        --golden experiments/microbenchmark/golden --gc-policy off_timed \
        --scenarios S1 S2 S3 S4 S5 S6 --samples 500 --warmup 50 \
        --batch-id pair0$pair-$variant \
        --output experiments/microbenchmark/campaigns/c4-05c-$us/batches/batch-pair0$pair-$variant \
        >> c4-05c.log 2>&1
      echo "C us=$us pair0$pair $variant exit=$? $(date -Is)" >> c4-05c.log
    done
  done
  python -m microbench.pair_deltas \
    --campaign experiments/microbenchmark/campaigns/c4-05c-$us --pairs 3 \
    >> c4-05c.log 2>&1
  echo "C us=$us deltas done $(date -Is)" >> c4-05c.log
done
echo "C FIXED DONE $(date -Is)" >> c4-05c.log
