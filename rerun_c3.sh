#!/bin/bash
# C4-05-C rerun 3: a arm = pristine /tmp/micro-src, ap arm = degraded
# candidate. Parallel on cores 8/9/10 (C1 borderline stays on calibrated 8).
set -u
cd ~/experiments/inference-optimization-agent
source .venv/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONHASHSEED=42 HF_HUB_OFFLINE=1 HF_HUB_CACHE=cache/test-fixtures
export TRANSFORMERS_OFFLINE=1

rm -rf experiments/microbenchmark/campaigns/c4-05c-7/batches \
       experiments/microbenchmark/campaigns/c4-05c-37/batches \
       experiments/microbenchmark/campaigns/c4-05c-111/batches

run_campaign() {
  local us=$1 cpu=$2
  for pair in 1 2 3; do
    if [ $((pair % 2)) -eq 1 ]; then order="a ap"; else order="ap a"; fi
    for variant in $order; do
      local wt=/tmp/micro-src
      if [ "$variant" = "ap" ]; then wt=/tmp/micro-src-c$us; fi
      taskset -c $cpu python -m microbench.benchmark_scheduler \
        --worktree $wt \
        --golden experiments/microbenchmark/golden --gc-policy off_timed \
        --scenarios S1 S2 S3 S4 S5 S6 --samples 500 --warmup 50 \
        --batch-id pair0$pair-$variant \
        --output experiments/microbenchmark/campaigns/c4-05c-$us/batches/batch-pair0$pair-$variant \
        >> c4-05c.log 2>&1
      echo "C us=$us cpu=$cpu pair0$pair $variant exit=$? $(date -Is)" >> c4-05c.log
    done
  done
  python -m microbench.pair_deltas \
    --campaign experiments/microbenchmark/campaigns/c4-05c-$us --pairs 3 \
    >> c4-05c.log 2>&1
  echo "C us=$us deltas done $(date -Is)" >> c4-05c.log
}
run_campaign 7 8 &
run_campaign 37 9 &
run_campaign 111 10 &
wait
echo "C FIXED3 DONE $(date -Is)" >> c4-05c.log
