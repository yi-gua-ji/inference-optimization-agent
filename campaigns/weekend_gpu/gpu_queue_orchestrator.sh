#!/bin/bash
# Serial chain after the formal campaign: (1) re-run L3 with the mkdir fix
# and regenerate verdict, (2) F-01 Profiling V2. Single flock, deterministic.
exec 9>/tmp/weekend-gpu.lock
echo "$(date -Is) post-campaign chain waiting for lock..." >> weekend-runs/weekend-20261218/events.jsonl
flock 9
set -u
ROOT=~/experiments/inference-optimization-agent
C=acceptance-runs/c4-07-noop-formal-v1
cd $ROOT
source .venv/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_CACHE=cache/test-fixtures
export PYTHONHASHSEED=42 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
echo "$(date -Is) POST-CHAIN START" >> weekend-runs/weekend-20261218/events.jsonl

# ---- Step 1: L3 fix + verdict regeneration ----
mkdir -p $C/l3-failed-first-attempt
cp -a $C/l3/logs $C/l3-failed-first-attempt/ 2>/dev/null || true
cp -a $C/l3-pilot/logs $C/l3-failed-first-attempt/pilot-logs 2>/dev/null || true
rm -f $C/tasks/l3_pilot.exit $C/tasks/l3_formal.exit
python3 $C/l3_driver.py pilot > $C/logs/l3_pilot.log 2>&1
echo "$(date -Is) l3_pilot rc=$?" >> $C/events.jsonl
python3 $C/l3_driver.py formal > $C/logs/l3_formal.log 2>&1
echo "$(date -Is) l3_formal rc=$?" >> $C/events.jsonl
python3 $C/build_formal_verdict.py > $C/logs/verdict-regen.log 2>&1
echo "$(date -Is) verdict regenerated rc=$?" >> $C/events.jsonl

# ---- Step 2: F-01 Profiling V2 ----
B=experiments/profiling-v2
mkdir -p $B
run_job() {
  local tag=$1; shift
  local marker=$B/$tag.exit
  [[ -f $marker && $(cat $marker) == "0" ]] && return 0
  echo "$(date -Is) F01 START $tag" >> $B/events.jsonl
  python3 -m microbench.profile_v2 "$@" > $B/$tag.log 2>&1
  echo $? > $marker
  echo "$(date -Is) F01 END $tag exit=$(cat $marker)" >> $B/events.jsonl
}
WT=/tmp/micro-src
GOLDEN=experiments/microbenchmark/golden
run_job pilot --worktree $WT --golden $GOLDEN --scenarios prefill,decode,mixed --iterations 20 --warmup 5 --out $B/pilot
for rep in 1 2 3; do
  for sc in prefill decode mixed; do
    run_job ${sc}_r${rep} --worktree $WT --golden $GOLDEN --scenarios $sc --iterations 150 --warmup 10 --out $B/${sc}_r${rep}
  done
done
echo "$(date -Is) F01 PROFILING COMPLETE" >> $B/events.jsonl

echo "$(date -Is) POST-CHAIN COMPLETE" >> weekend-runs/weekend-20261218/events.jsonl
# durable result bundle on disk
{
  echo "# Post-chain result ($(date -Is))"
  echo "## Verdict"
  cat acceptance-runs/c4-07-noop-formal-v1/REPORT.md 2>/dev/null | head -40
  echo "## F-01 hotspots"
  cat experiments/profiling-v2/HOTSPOTS.md 2>/dev/null | head -60
} > experiments/profiling-v2/POST_CHAIN_RESULTS.md 2>&1
echo POST-CHAIN COMPLETE
