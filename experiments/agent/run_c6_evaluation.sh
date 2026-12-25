#!/bin/bash
# C-6 formal Flash evaluation + Phase E A/B arms (chunge only, unattended).
# Serialized by /tmp/weekend-gpu.lock; resumable via task evaluation.json files.
set -u
cd ~/experiments/inference-optimization-agent
source .venv/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONIOENCODING=utf-8
export IOA_VLLM_WORKTREE=/tmp/micro-src
OUT=agent-runs/c6-eval
mkdir -p "$OUT"
exec 9>/tmp/weekend-gpu.lock
flock 9

log() {
  echo "{\"ts\": \"$(date -Is)\", \"event\": \"$1\", \"message\": $2}" >> "$OUT/events.jsonl"
}

log CAMPAIGN_START '"arms=[c6-flash-base,phase-e-memory-on,phase-e-skills-on] tasks=15"'
for spec in \
  "c6-flash-base off none" \
  "phase-e-memory-on on none" \
  "phase-e-skills-on on context"; do
  set -- $spec
  arm=$1; mem=$2; sk=$3
  log ARM_START "\"$arm memory=$mem skills=$sk\""
  python3 experiments/agent/run_c6_flash_eval.py \
    --arm "$arm" --memory "$mem" --skills "$sk" \
    --dataset all --resume > "$OUT/$arm.log" 2>&1
  rc=$?
  log ARM_END "\"$arm exit=$rc\""
  if [ "$rc" -ne 0 ]; then
    log ABORT "\"$arm failed with exit=$rc; see $OUT/$arm.log\""
    exit "$rc"
  fi
done
python3 experiments/agent/compare_c6_arms.py > "$OUT/COMPARE.log" 2>&1
rc=$?
log CAMPAIGN_DONE "\"compare_exit=$rc\""
exit "$rc"
