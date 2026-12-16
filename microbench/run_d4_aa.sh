#!/bin/bash
# C3-04.2 D4 + CPU8 off_timed retest; resumable: every step skips if done.
set -u
cd ~/experiments/inference-optimization-agent
source .venv/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONHASHSEED=42 HF_HUB_OFFLINE=1 HF_HUB_CACHE=cache/test-fixtures
export TRANSFORMERS_OFFLINE=1
COMMON="--worktree /tmp/micro-src --golden experiments/microbenchmark/golden"
echo "=== D4 warmup phase (S5, 2 reps per warmup) ==="
for warm in 9 10 11 20 21; do
  for rep in 1 2; do
    out=experiments/microbenchmark/aa-calibration/d4-w${warm}-r${rep}
    if [ -f "$out/summary.json" ]; then
      echo "D4 w$warm r$rep already done, skipping"
    else
      taskset -c 8 python -m microbench.diagnose $COMMON \
        --scenarios S5 --samples 100 --warmup $warm --gc-policy default \
        --batch-id d4-w${warm}-r${rep} --output $out > /dev/null 2>&1 \
        && echo "D4 w$warm r$rep done" \
        || echo "D4 w$warm r$rep FAILED"
    fi
  done
done
echo "=== CPU8 off_timed 2-pair retest (aa_driver, resumable) ==="
taskset -c 8 python -m microbench.aa_driver \
  --worktree /tmp/micro-src --base experiments/microbenchmark/aa-calibration \
  --pairs 2 --samples 100 --warmup 20 --cpu 8 \
  >> aa-driver.log 2>&1
echo "ALL DONE"
