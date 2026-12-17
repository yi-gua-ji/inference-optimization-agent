#!/bin/bash
# Formal calibration: c3-aa-offtimed-v1, 10 pairs x 500 samples x 6 scenarios.
# Resumable: rerun the same command; completed batches are skipped.
set -u
cd ~/experiments/inference-optimization-agent
source .venv/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONHASHSEED=42 HF_HUB_OFFLINE=1 HF_HUB_CACHE=cache/test-fixtures
export TRANSFORMERS_OFFLINE=1
taskset -c 8 python -m microbench.aa_driver \
  --campaign c3-aa-offtimed-v1 --base experiments/microbenchmark \
  --worktree /tmp/micro-src --golden experiments/microbenchmark/golden \
  --gc-policy off_timed --cpu 8 --pairs 10 --samples 500 --warmup 50 \
  >> formal-aa.log 2>&1
echo "FORMAL CAMPAIGN DONE" >> formal-aa.log
