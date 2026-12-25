#!/bin/bash
# C4-07.5 P0-4: autonomous formal noop acceptance campaign.
# Blocks on the shared GPU flock; every task has a marker for resume.
# Logs/events/artifacts are all kept under the campaign directory.
set -u
exec 9>/tmp/weekend-gpu.lock
flock 9

ROOT=~/experiments/inference-optimization-agent
ACC=$ROOT/acceptance-runs/c4-07-noop-formal-v1
cd "$ROOT" || exit 1
source .venv/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_CACHE=cache/test-fixtures
export PYTHONHASHSEED=42 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
T=$ACC/tasks
mkdir -p "$T" "$ACC/logs"
date -Is > "$ACC/started_at"

event() { echo "$(date -Is) $*" >> "$ACC/events.jsonl"; }

run_task() {
  local name=$1; shift
  local marker=$T/$name.exit
  if [[ -f $marker && $(cat "$marker") == "0" ]]; then
    event "SKIP $name"
    return 0
  fi
  event "START $name"
  bash -c "$@" > "$ACC/logs/$name.log" 2>&1
  local rc=$?
  echo $rc > "$marker"
  event "END $name exit=$rc"
  return 0
}

event "CAMPAIGN START pid=$$"

run_task preflight "python '$ACC/preflight.py'"
run_task l1_probe "python '$ACC/probe_l1.py'"
run_task l1_archive "python '$ACC/build_l1_archive.py'"

mkdir -p "$ACC/l1/scheduler-tests"
run_task l1_tests "python -m ioa.scheduler_tests --source-archive '$ACC/l1/noop-source.tar.gz' --site-packages '$ROOT/.venv/lib/python3.10/site-packages' --fixture-cache '$ROOT/cache/test-fixtures' --suite core --gpu 0 --timeout 900 --output '$ACC/l1/scheduler-tests' > '$ACC/l1/scheduler-tests/runner.log' 2>&1"

run_task l2_golden "python -m microbench.benchmark_scheduler --worktree '$ROOT/candidate-workspaces/noop/attempt-0003/source' --golden '$ACC/golden' --gc-policy off_timed --scenarios S1 S2 S3 S4 S5 S6 --samples 500 --warmup 50 --batch-id l2-golden --output '$ACC/l2-golden'"

run_task l2_model "python '$ACC/l2_model_compare.py'"

run_task l3_pilot "python '$ACC/l3_driver.py' pilot"

# Pilot anomaly gate: a no-semantic noop must not amplify S1/S2 hugely.
if python - "$ACC" <<'PY'
import json, sys
p = sys.argv[1] + "/l3-pilot/pilot_result.json"
try:
    d = json.load(open(p))
except Exception:
    d = {}
sys.exit(0 if d.get("anomaly_detected") else 1)
PY
then
  event "L3 PILOT ANOMALY DETECTED - formal L3 skipped, scene preserved"
  echo anomaly > "$T/l3_formal.skipped"
else
  run_task l3_formal "python '$ACC/l3_driver.py' formal"
fi

run_task l4_arms "python '$ACC/l4_driver.py'"
run_task verdict "python '$ACC/build_formal_verdict.py'"

event "CAMPAIGN COMPLETE"
echo COMPLETE
