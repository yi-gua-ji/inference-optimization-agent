#!/bin/bash
# Final fix chain: regenerate verdict with the corrected golden-summary path,
# then run F-01 Profiling V2 (profile_v2.py now synced to the server).
set -u
ROOT=~/experiments/inference-optimization-agent
C=acceptance-runs/c4-07-noop-formal-v1
cd $ROOT
source .venv/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_CACHE=cache/test-fixtures
export PYTHONHASHSEED=42 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
echo "$(date -Is) FINAL-FIX START" >> weekend-runs/weekend-20261218/events.jsonl

# 1) regenerate verdict with full L1-L4 evidence
python3 $C/build_formal_verdict.py > $C/logs/verdict-regen2.log 2>&1
echo "$(date -Is) verdict-regen2 rc=$?" >> $C/events.jsonl

# 2) F-01 profiling (fresh run; old .exit markers were all failures)
B=experiments/profiling-v2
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

# 3) durable result bundle
{
  echo "# Final result ($(date -Is))"
  echo "## Formal verdict"
  cat $C/REPORT.md 2>/dev/null | head -55
  echo "## F-01 hotspots"
  cat $B/HOTSPOTS.md 2>/dev/null | head -60
} > $B/FINAL_RESULTS.md 2>&1
echo "$(date -Is) FINAL-FIX COMPLETE" >> weekend-runs/weekend-20261218/events.jsonl
echo FINAL-FIX COMPLETE
