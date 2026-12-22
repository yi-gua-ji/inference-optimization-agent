#!/bin/bash
# Phase F-01 Profiling V2 - server-side autonomous queue.
# Blocks on the SAME flock as the P0-4 formal campaign: starts automatically
# after c4-07-noop-formal-v1 releases the lock. CPU profiling only.
exec 9>/tmp/weekend-gpu.lock
echo "$(date -Is) f01-profiling waiting for lock..." >> weekend-runs/weekend-20261218/events.jsonl
flock 9
set -u
ROOT=~/experiments/inference-optimization-agent
cd $ROOT
source .venv/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_CACHE=cache/test-fixtures
export PYTHONHASHSEED=42 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
BASE=experiments/profiling-v2
mkdir -p $BASE
date -Is > $BASE/started_at

run_job() {
  local tag=$1; shift
  local marker=$BASE/$tag.exit
  [[ -f $marker && $(cat $marker) == "0" ]] && { echo "$(date -Is) SKIP $tag" >> $BASE/events.jsonl; return 0; }
  echo "$(date -Is) START $tag" >> $BASE/events.jsonl
  python3 -m microbench.profile_v2 "$@" > $BASE/$tag.log 2>&1
  echo $? > $marker
  echo "$(date -Is) END $tag exit=$(cat $marker)" >> $BASE/events.jsonl
  return 0
}

WT=/tmp/micro-src
GOLDEN=experiments/microbenchmark/golden

# Pilot first (small) to size runtime - single process, all three scenarios
run_job pilot --worktree $WT --golden $GOLDEN --scenarios prefill,decode,mixed \
  --iterations 20 --warmup 5 --out $BASE/pilot

# Three independent processes per scenario (100-200 valid samples each)
for rep in 1 2 3; do
  for sc in prefill decode mixed; do
    run_job ${sc}_r${rep} --worktree $WT --golden $GOLDEN --scenarios $sc \
      --iterations 150 --warmup 10 --out $BASE/${sc}_r${rep}
  done
done

echo "$(date -Is) F01 PROFILING COMPLETE" >> $BASE/events.jsonl
echo F01 COMPLETE
