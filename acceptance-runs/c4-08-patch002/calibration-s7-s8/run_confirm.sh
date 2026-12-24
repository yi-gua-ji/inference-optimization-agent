#!/bin/bash
# F-04.5 Part 3: S7-D/S8-M formal confirmation calibration (pure CPU8).
#   10 A/A pairs + 10 D1 A/B pairs per scenario = 80 independent arms.
#   Odd pair a->ap, even pair ap->a; taskset -c 8 serial; off_timed;
#   formal preset (500 samples/scenario, 50 warmup); mandatory Golden State
#   verification after every arm; any invalid sample stops immediately and
#   preserves the failure scene.
set -u
ROOT=~/experiments/inference-optimization-agent
ACC=$ROOT/acceptance-runs/c4-08-patch002/calibration-s7-s8
cd "$ROOT" || exit 1

exec 9>/tmp/weekend-gpu.lock
flock 9 || exit 1

source .venv/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_CACHE=cache/test-fixtures
export PYTHONHASHSEED=42 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

BASE=/tmp/micro-src
PATCH=candidate-workspaces/scheduler-patch-002/attempt-0001/source
GOLDEN=experiments/microbenchmark/golden
EXPLORATORY=$ROOT/acceptance-runs/c4-08-patch002
CPU=8
SAMPLES=500
WARMUP=50
GC=off_timed
PRESET=formal
CAMPAIGN_ID="f04-5-confirm-s7d-s8m-$(date -u +%Y%m%dT%H%M%SZ)-$$"

T=$ACC/tasks
L=$ACC/logs
B=$ACC/batches
E=$ACC/env
mkdir -p "$T" "$L" "$B" "$E"
touch "$ACC/events.jsonl"
printf '%s\n' "$CAMPAIGN_ID" > "$ACC/campaign_id"
printf '%s\n' "$$" > "$ACC/runner.pid"
date -Is > "$ACC/started_at"

event() {
  python "$ACC/collect_env.py" event \
    --events "$ACC/events.jsonl" --campaign "$CAMPAIGN_ID" \
    --type "$1" --message "$2" >/dev/null
}

abort() {
  event "ABORT" "$1"
  printf '%s\n' "$1" > "$ACC/CONFIRM_ABORT"
  date -Is > "$ACC/finished_at"
  echo "CONFIRM_ABORT: $1"
  exit 2
}

event "CAMPAIGN_START" "pid=$$ cpu=$CPU preset=$PRESET samples=$SAMPLES warmup=$WARMUP gc=$GC"
python "$ACC/analyze_confirm.py" write-fingerprint \
  --campaign-dir "$ACC" --root "$ROOT" --golden "$GOLDEN" \
  --base "$BASE" --patch "$PATCH" --exploratory-dir "$EXPLORATORY" \
  --campaign-id "$CAMPAIGN_ID" --samples "$SAMPLES" --warmup "$WARMUP" \
  --gc-policy "$GC" --cpu "$CPU" --preset "$PRESET" \
  > "$L/fingerprint.log" 2>&1 || abort "fingerprint generation failed: $L/fingerprint.log"
cat "$L/fingerprint.log"

arm_index=0
arm_total=$(wc -l < "$ACC/task_matrix.tsv")
while IFS=$'\t' read -r tag kind pair scenario side wt order; do
  arm_index=$((arm_index + 1))
  marker=$T/$tag.exit
  out=$B/batch-$tag
  if [[ -f "$marker" && "$(cat "$marker")" == "0" ]]; then
    event "SKIP" "$tag ($arm_index/$arm_total) completed on previous run"
    continue
  fi
  if [[ -f "$marker" ]]; then
    abort "failed marker preserved for $tag (rc=$(cat "$marker")); scene kept"
  fi
  if [[ -e "$out" ]] && [[ -n "$(ls -A "$out" 2>/dev/null)" ]]; then
    abort "existing non-empty batch dir $out preserved; clear manually to resume"
  fi

  event "START" "$tag ($arm_index/$arm_total) kind=$kind pair=$pair scenario=$scenario side=$side order=$order worktree=$wt"
  taskset -c "$CPU" python "$ACC/collect_env.py" probe \
    --tag "$tag" --phase pre --out "$E/$tag.pre.json" --target-cpu "$CPU" \
    > "$L/$tag.env-pre.log" 2>&1
  taskset -c "$CPU" python -m microbench.benchmark_scheduler \
    --worktree "$wt" --golden "$GOLDEN" --gc-policy "$GC" \
    --scenarios "$scenario" --samples "$SAMPLES" --warmup "$WARMUP" \
    --batch-id "$tag" --output "$out" > "$L/$tag.log" 2>&1
  rc=$?
  echo "$rc" > "$marker"
  if [[ $rc -ne 0 ]]; then
    event "FAIL" "$tag benchmark exit=$rc; scene preserved at $out"
    abort "benchmark failed on $tag with exit=$rc; scene preserved at $out"
  fi

  taskset -c "$CPU" python "$ACC/collect_env.py" probe \
    --tag "$tag" --phase post --out "$out/arm_env.json" --target-cpu "$CPU" \
    > "$L/$tag.env-post.log" 2>&1
  cp "$E/$tag.pre.json" "$out/arm_env_pre.json"

  python "$ACC/analyze_confirm.py" verify-arm \
    --campaign-dir "$ACC" --tag "$tag" --batch-dir "$out" \
    --config "$ACC/config_fingerprint.json" --golden "$GOLDEN" \
    --env-pre "$E/$tag.pre.json" --env-post "$out/arm_env.json" \
    > "$L/$tag.verify.log" 2>&1
  vrc=$?
  if [[ $vrc -ne 0 ]]; then
    echo "VERIFY_FAIL:$vrc" > "$marker"
    event "FAIL" "$tag Golden/config verification failed rc=$vrc; scene preserved at $out"
    abort "Golden/config verification failed on $tag; scene preserved at $out"
  fi
  event "END" "$tag ($arm_index/$arm_total) golden_ok=1 samples=$SAMPLES"
done < "$ACC/task_matrix.tsv"

if [[ $arm_index -ne $arm_total ]]; then
  abort "task matrix loop count $arm_index != $arm_total"
fi

python "$ACC/analyze_confirm.py" analyze \
  --campaign-dir "$ACC" --exploratory-dir "$EXPLORATORY" \
  > "$L/analyze.log" 2>&1 || abort "analysis failed: $L/analyze.log"
cat "$L/analyze.log"
event "CAMPAIGN_COMPLETE" "arms=$arm_total results=$ACC/confirm_summary.json"
date -Is > "$ACC/finished_at"
echo "CONFIRM_COMPLETE"
