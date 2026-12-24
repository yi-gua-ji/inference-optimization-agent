#!/bin/bash
# F-04.5 D1 L3 formal v2: metadata-complete 3-pair AB/BA campaign.
#
# - Writes ab-patch002-v2/config.json from ACTUAL files on disk BEFORE any
#   batch runs (preset, cpu_affinity, gc_policy, samples/warmup, scenarios,
#   workload_table_sha256, golden_manifest_sha256, runner_sha256, worktrees,
#   candidate manifest hashes, fingerprint.config_sha256).
# - Acquires flock /tmp/weekend-gpu.lock so it queues behind the running
#   S7-D/S8-M confirmation experiment (never kills or bypasses that lock).
# - Runs 3 independent AB/BA pairs (6 batches, one python process each),
#   resumable via tasks/<batch_id>.exit markers, appends events.jsonl,
#   preserves failure scenes under logs/failed-<batch_id>/.
# - Never touches the original ab-patch002, ab_summary.json, aa_noise.json
#   or local_verdict.json.
set -u
cd ~/experiments/inference-optimization-agent
source .venv/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_CACHE=cache/test-fixtures
export PYTHONHASHSEED=42 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

ACC=acceptance-runs/c4-08-patch002
CAMPAIGN=$ACC/ab-patch002-v2
BASE=/tmp/micro-src
PATCH=candidate-workspaces/scheduler-patch-002/attempt-0001/source
GOLDEN=experiments/microbenchmark/golden
SCENARIOS="S1 S2 S3 S4 S5 S6 S7-D S8-M"
EVENTS=$ACC/events.jsonl
LOG=$ACC/run_l3_formal_v2.log

mkdir -p "$CAMPAIGN/batches" "$CAMPAIGN/tasks" "$CAMPAIGN/logs" \
         "$ACC/tasks" "$ACC/logs"
touch "$EVENTS"

event() {
  python3 -c '
import json, sys, time
events, name, *rest = sys.argv[1:]
rec = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
       "campaign": "ab-patch002-v2", "event": name}
for item in rest:
    k, v = item.split("=", 1)
    rec[k] = v
with open(events, "a", encoding="utf-8") as f:
    f.write(json.dumps(rec, sort_keys=True) + "\n")
' "$EVENTS" "$@"
}

# --- 1. Write config.json from actual files BEFORE any batch executes ---
CONFIG_PY=$(cat <<'PYEOF'
import hashlib, json, sys, time
from pathlib import Path
from microbench import workloads as workload_table
from microbench.benchmark_scheduler import config_fingerprint
from evaluation.candidate_workspace import load_manifest

root = Path.cwd()
scenarios = ["S1", "S2", "S3", "S4", "S5", "S6", "S7-D", "S8-M"]
golden_manifest = root / "experiments/microbenchmark/golden/manifest.json"
golden_sha = hashlib.sha256(golden_manifest.read_bytes()).hexdigest()
fp = config_fingerprint(500, 50, scenarios, "off_timed", golden_sha)
cm_path = root / "candidate-workspaces/scheduler-patch-002/attempt-0001"
cm, _record = load_manifest(cm_path)
manifest = json.loads((cm_path / "manifest.json").read_text(encoding="utf-8"))
base_sched = Path("/tmp/micro-src/vllm/v1/core/sched/scheduler.py")
cand_sched = cm_path / "source/vllm/v1/core/sched/scheduler.py"
config = dict(fp["config"])
config.update({
    "preset": "formal",
    "cpu_affinity": 8,
    "arm_a_worktree": "/tmp/micro-src",
    "arm_ap_worktree": str(cm_path / "source"),
    "candidate_manifest_path": str(cm_path / "manifest.json"),
    "candidate_identity_sha256": cm.identity_sha256(),
    "candidate_id": manifest["candidate_id"],
    "base_commit": manifest["base_commit"],
    "attempt": manifest["attempt"],
    "patch_sha256": manifest["patch_sha256"],
    "source_sha256": manifest["source_sha256"],
    "base_source_sha256": manifest["base_source_sha256"],
    "resulting_source_sha256": manifest["resulting_source_sha256"],
    "modified_files_sha256": manifest["modified_files_sha256"],
    "baseline_scheduler_sha256": hashlib.sha256(
        base_sched.read_bytes()).hexdigest(),
    "candidate_scheduler_sha256": hashlib.sha256(
        cand_sched.read_bytes()).hexdigest(),
    "fingerprint": fp,
    "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
})
out = root / "acceptance-runs/c4-08-patch002/ab-patch002-v2/config.json"
out.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n",
               encoding="utf-8")
print("CONFIG_WRITTEN", out)
print("CONFIG_SHA256", hashlib.sha256(out.read_bytes()).hexdigest())
print("FINGERPRINT_CONFIG_SHA256", fp["config_sha256"])
print("WORKLOAD_TABLE_SHA256", workload_table.fingerprint())
print("GOLDEN_MANIFEST_SHA256", golden_sha)
print("RUNNER_SHA256", fp["config"]["runner_sha256"])
PYEOF
)
python3 -c "$CONFIG_PY" || exit 1
echo "[$(date -Is)] config.json written before any batch" >> "$LOG"
event CAMPAIGN_START "phase=config_written" "pairs=3" "samples=500" "warmup=50" "cpu_affinity=8"

# --- 2. Queue on the shared GPU/lock until the confirmation experiment ends ---
exec 9>/tmp/weekend-gpu.lock
echo "[$(date -Is)] waiting for flock /tmp/weekend-gpu.lock" >> "$LOG"
event QUEUE_WAIT "lock=/tmp/weekend-gpu.lock"
flock 9 || exit 1
echo "[$(date -Is)] acquired flock /tmp/weekend-gpu.lock" >> "$LOG"
event QUEUE_ACQUIRED "lock=/tmp/weekend-gpu.lock"

run_batch() {
  local bid=$1 wt=$2
  local marker="$CAMPAIGN/tasks/$bid.exit"
  local out="$CAMPAIGN/batches/batch-$bid"
  local blog="$CAMPAIGN/logs/$bid.log"
  if [ -f "$marker" ]; then
    local prev
    prev=$(cat "$marker" 2>/dev/null || echo "unknown")
    if [ "$prev" = "0" ]; then
      echo "[$(date -Is)] skip completed $bid (exit=0)" >> "$LOG"
      event SKIP "batch_id=$bid" "exit=0"
      return 0
    fi
    echo "[$(date -Is)] refusing to rerun $bid: marker exit=$prev" >> "$LOG"
    event REFUSE_RERUN "batch_id=$bid" "exit=$prev"
    return 1
  fi
  echo "[$(date -Is)] START batch $bid worktree=$wt" >> "$LOG"
  event START "batch_id=$bid" "worktree=$wt"
  taskset -c 8 python -m microbench.benchmark_scheduler \
    --worktree "$wt" --golden "$GOLDEN" --gc-policy off_timed \
    --scenarios $SCENARIOS --samples 500 --warmup 50 \
    --batch-id "$bid" --output "$out" > "$blog" 2>&1
  local rc=$?
  echo "$rc" > "$marker"
  cp "$marker" "$ACC/tasks/$bid.exit"
  echo "[$(date -Is)] END batch $bid exit=$rc" >> "$LOG"
  event END "batch_id=$bid" "exit=$rc"
  if [ "$rc" -ne 0 ]; then
    local faildir="$CAMPAIGN/logs/failed-$bid"
    mkdir -p "$faildir"
    cp "$blog" "$faildir/batch.log" 2>/dev/null || true
    cp "$marker" "$faildir/exit" 2>/dev/null || true
    python3 -c '
import json, sys, time
p = sys.argv[1]
json.dump({"batch_id": sys.argv[2], "exit": sys.argv[3],
           "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
          open(p, "w", encoding="utf-8"), indent=2)
' "$faildir/failure.json" "$bid" "$rc"
    echo "[$(date -Is)] failure scene preserved: $faildir" >> "$LOG"
    event FAILURE "batch_id=$bid" "exit=$rc" "scene=$faildir"
    return 1
  fi
  return 0
}

# AB/BA order: pair01 a-first, pair02 ap-first, pair03 a-first
run_batch pair01-a  "$BASE"  || exit 1
run_batch pair01-ap "$PATCH" || exit 1
run_batch pair02-ap "$PATCH" || exit 1
run_batch pair02-a  "$BASE"  || exit 1
run_batch pair03-a  "$BASE"  || exit 1
run_batch pair03-ap "$PATCH" || exit 1

python -m microbench.pair_deltas --campaign "$CAMPAIGN" --pairs 3 \
  > "$CAMPAIGN/pair_deltas.log" 2>&1 || {
    rc=$?
    echo "[$(date -Is)] pair_deltas failed exit=$rc" >> "$LOG"
    event PAIR_DELTAS_FAILED "exit=$rc"
    exit "$rc"
  }
python "$ACC/analyze_results_v2.py" > "$CAMPAIGN/analyze_v2.log" 2>&1 || {
    rc=$?
    echo "[$(date -Is)] analyze_results_v2 failed exit=$rc" >> "$LOG"
    event ANALYZE_FAILED "exit=$rc"
    exit "$rc"
  }
echo "[$(date -Is)] CAMPAIGN_DONE (3 AB/BA pairs)" >> "$LOG"
event CAMPAIGN_DONE "pairs=3"
