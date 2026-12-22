#!/bin/bash
# L3 fix-and-reverdict: waits for the current formal campaign (flock),
# then re-runs L3 with the double-mkdir fix and regenerates the verdict.
exec 9>/tmp/weekend-gpu.lock
echo "$(date -Is) l3fix waiting for lock..." >> weekend-runs/weekend-20261218/events.jsonl
flock 9
set -u
ROOT=~/experiments/inference-optimization-agent
C=acceptance-runs/c4-07-noop-formal-v1
cd $ROOT
source .venv/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_CACHE=cache/test-fixtures
export PYTHONHASHSEED=42 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
echo "$(date -Is) L3FIX START" >> $C/events.jsonl

# Clear the failed L3 markers so the campaign's driver re-runs them.
# Preserve the FAILED evidence under a dated subdirectory first.
mkdir -p $C/l3-failed-first-attempt
cp -a $C/l3/logs $C/l3-failed-first-attempt/ 2>/dev/null || true
cp -a $C/l3-pilot/logs $C/l3-failed-first-attempt/pilot-logs 2>/dev/null || true
echo "$(date -Is) preserved first-attempt L3 failure logs" >> $C/events.jsonl

rm -f $C/tasks/l3_pilot.exit $C/tasks/l3_formal.exit
python3 $C/l3_driver.py pilot > $C/logs/l3_pilot.log 2>&1
echo "$(date -Is) l3_pilot rc=$?" >> $C/events.jsonl
python3 $C/l3_driver.py formal > $C/logs/l3_formal.log 2>&1
echo "$(date -Is) l3_formal rc=$?" >> $C/events.jsonl

# Regenerate the verdict with full L3 evidence
python3 $C/build_formal_verdict.py > $C/logs/verdict-regen.log 2>&1
echo "$(date -Is) verdict regenerated rc=$?" >> $C/events.jsonl
echo "$(date -Is) L3FIX COMPLETE" >> $C/events.jsonl
echo L3FIX COMPLETE
