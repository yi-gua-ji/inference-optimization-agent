#!/bin/bash
# c4-08-patch002 complete gated screening (server-side, nohup-safe).
cd ~/experiments/inference-optimization-agent
source .venv/bin/activate
export PYTHONPATH=.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_CACHE=cache/test-fixtures
export PYTHONHASHSEED=42 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
ACC=acceptance-runs/c4-08-patch002
echo "[$(date -Is)] RESUME-START" > $ACC/pipeline-status.log

echo "[$(date -Is)] STEP 1: 6-item targeted regression" | tee -a $ACC/pipeline-status.log
taskset -c 8 .venv/bin/python $ACC/test_d1_regression.py \
  > $ACC/targeted-regression.log 2>&1
RC=$?
echo "TARGETED-EXIT $RC" | tee -a $ACC/pipeline-status.log
echo "$RC" > $ACC/targeted-regression.exit
if [ "$RC" -ne 0 ]; then
  echo "ABORT: correctness failure" | tee -a $ACC/pipeline-status.log
  exit 1
fi

echo "[$(date -Is)] STEP 2: Golden L2 (S1-S6 + S7-D/S8-M x100)" \
  | tee -a $ACC/pipeline-status.log
bash $ACC/run_golden_l2.sh > $ACC/golden-l2.log 2>&1
RC=$?
echo "GOLDEN-L2-EXIT $RC" | tee -a $ACC/pipeline-status.log
if [ "$RC" -ne 0 ]; then
  echo "ABORT: Golden L2 failure" | tee -a $ACC/pipeline-status.log
  exit 1
fi

echo "[$(date -Is)] STEP 3+4: A/A + paired A/B" | tee -a $ACC/pipeline-status.log
bash $ACC/run_aa_ab.sh > $ACC/aa-ab.log 2>&1
RC=$?
echo "AA-AB-EXIT $RC" | tee -a $ACC/pipeline-status.log
if [ "$RC" -ne 0 ]; then
  echo "ABORT: A/A or A/B failure" | tee -a $ACC/pipeline-status.log
  exit 1
fi

echo "[$(date -Is)] STEP 5: summaries + hashes" | tee -a $ACC/pipeline-status.log
.venv/bin/python $ACC/analyze_results.py > $ACC/analysis.log 2>&1
.venv/bin/python $ACC/build_source_identity.py > $ACC/source_identity.log 2>&1
.venv/bin/python $ACC/make_sha256sums.py >> $ACC/source_identity.log 2>&1
echo "[$(date -Is)] PIPELINE-DONE 0" | tee -a $ACC/pipeline-status.log
