#!/bin/bash
# G-01 Commit 5: DeepSeek Flash 16-run pilot (T02,T03,T07,T12 x 4 arms x 1).
# Does NOT launch the G-02 180-run experiment.
set -u
cd ~/experiments/inference-optimization-agent
source .venv/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONIOENCODING=utf-8
export IOA_VLLM_WORKTREE=/tmp/micro-src
OUT=agent-runs/phase-g-pilot-v2
mkdir -p "$OUT"
exec 9>/tmp/weekend-gpu.lock
flock 9
log() {
  echo "{\"ts\": \"$(date -Is)\", \"event\": \"$1\", \"message\": $2}" >> "$OUT/events.jsonl"
}
log PILOT_START '"tasks=T02,T03,T07,T12 arms=base,memory_only,skills_only,full repeats=1 model=deepseek-flash"'
for arm in base memory_only skills_only full; do
  log ARM_START "\"$arm\""
  python3 experiments/agent/run_c6_flash_eval.py \
    --arm "$arm" --task-ids T02,T03,T07,T12 --repeat 1 \
    --out-root "$OUT" --resume > "$OUT/$arm.log" 2>&1
  rc=$?
  log ARM_END "\"$arm exit=$rc\""
  if [ "$rc" -ne 0 ]; then
    log PILOT_ABORT "\"$arm exit=$rc\""
    exit "$rc"
  fi
done
python3 experiments/agent/compare_c6_arms.py \
  --arms base,memory_only,skills_only,full --repeats 1 \
  --task-ids T02,T03,T07,T12 \
  --out-root "$OUT" --out-name PHASE_G_PILOT_COMPARISON > "$OUT/COMPARE.log" 2>&1
rc=$?
log PILOT_DONE "\"compare_exit=$rc\""
exit "$rc"
