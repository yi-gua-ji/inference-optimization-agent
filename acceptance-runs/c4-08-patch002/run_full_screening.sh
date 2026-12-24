#!/bin/bash
# c4-08-patch002 gated screening pipeline (server-side, nohup-safe):
#   1. 6-item targeted regression (correctness gate)
#   2. Golden L2 S1-S6 + S7-D/S8-M x 100 (0 invalid gate)
#   3. A/A calibration S7-D/S8-M (5 pairs AB/BA, 500 samples)
#   4. Paired A/B baseline vs patch-002 S1-S6 + S7-D/S8-M (2 pairs AB/BA)
# Any correctness failure aborts before performance experiments.
set -u
cd ~/experiments/inference-optimization-agent
source .venv/bin/activate
export PYTHONPATH=.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_CACHE=cache/test-fixtures
export PYTHONHASHSEED=42 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
ACC=acceptance-runs/c4-08-patch002
echo "[$(date -Is)] PIPELINE-START"

echo "[$(date -Is)] STEP 1 targeted regression"
taskset -c 8 .venv/bin/python $ACC/test_d1_regression.py \
  > $ACC/targeted-regression.log 2>&1
RC=$?
echo "TARGETED-EXIT $RC"
if [ "$RC" -ne 0 ]; then
  echo "ABORT: targeted regression failed, no performance experiments"
  echo "[$(date -Is)] PIPELINE-ABORT"
  exit 1
fi

echo "[$(date -Is)] STEP 2 Golden L2"
bash $ACC/run_golden_l2.sh > $ACC/golden-l2.log 2>&1
RC=$?
echo "GOLDEN-L2-EXIT $RC"
if [ "$RC" -ne 0 ]; then
  echo "ABORT: Golden L2 failed"
  echo "[$(date -Is)] PIPELINE-ABORT"
  exit 1
fi

echo "[$(date -Is)] STEP 3+4 A/A + paired A/B"
bash $ACC/run_aa_ab.sh > $ACC/aa-ab.log 2>&1
RC=$?
echo "AA-AB-EXIT $RC"
echo "[$(date -Is)] PIPELINE-END $RC"
