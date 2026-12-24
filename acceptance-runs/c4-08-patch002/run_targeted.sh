#!/bin/bash
cd ~/experiments/inference-optimization-agent
source .venv/bin/activate
export PYTHONPATH=.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_CACHE=cache/test-fixtures
export PYTHONHASHSEED=42 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
ACC=acceptance-runs/c4-08-patch002
echo "[$(date -Is)] TARGETED-START" > $ACC/targeted-regression.exit
taskset -c 8 .venv/bin/python $ACC/test_d1_regression.py > $ACC/targeted-regression.log 2>&1
echo "$?" > $ACC/targeted-regression.exit
echo "[$(date -Is)] TARGETED-END" >> $ACC/targeted-regression.exit
