#!/bin/bash
# C4-05-A reference acceptance: L1 (core suite) + L2 (golden) + L3 (5 pairs
# formal micro benchmark, ~1.5h, resumable). No source modification.
set -u
cd ~/experiments/inference-optimization-agent
source .venv/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONHASHSEED=42 HF_HUB_OFFLINE=1 HF_HUB_CACHE=cache/test-fixtures
export TRANSFORMERS_OFFLINE=1
python -m evaluation.pipeline --campaign c4-05a --stages L1,L2 --suite smoke \
  >> c4-05a.log 2>&1
taskset -c 8 python -m microbench.aa_driver \
  --campaign c4-05a-l3 --base experiments/microbenchmark \
  --worktree /tmp/micro-src --golden experiments/microbenchmark/golden \
  --gc-policy off_timed --cpu 8 --pairs 5 --samples 500 --warmup 50 \
  >> c4-05a.log 2>&1
echo "C4-05A DONE" >> c4-05a.log
