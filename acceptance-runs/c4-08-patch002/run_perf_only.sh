#!/bin/bash
# c4-08-patch002 performance phase only (after correctness gates passed).
cd ~/experiments/inference-optimization-agent
source .venv/bin/activate
export PYTHONPATH=.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_CACHE=cache/test-fixtures
export PYTHONHASHSEED=42 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
ACC=acceptance-runs/c4-08-patch002
echo "[$(date -Is)] PERF-START" > $ACC/perf-status.log
# Remove empty campaign dirs left by the earlier output-path bug (no summaries).
for c in aa-s7d-s8m ab-patch002; do
  if [ -d "$ACC/$c" ] && [ -z "$(find "$ACC/$c" -name '*.json' -print -quit)" ]; then
    rm -rf "$ACC/$c"
  fi
done
bash $ACC/run_aa_ab.sh > $ACC/aa-ab.log 2>&1
RC=$?
echo "AA-AB-EXIT $RC" | tee -a $ACC/perf-status.log
if [ "$RC" -ne 0 ]; then
  echo "[$(date -Is)] PERF-FAIL" | tee -a $ACC/perf-status.log
  exit 1
fi
.venv/bin/python $ACC/analyze_results.py > $ACC/analysis.log 2>&1
.venv/bin/python $ACC/build_source_identity.py > $ACC/source_identity.log 2>&1
.venv/bin/python $ACC/make_sha256sums.py >> $ACC/source_identity.log 2>&1
echo "[$(date -Is)] PERF-DONE 0" | tee -a $ACC/perf-status.log
