#!/bin/bash
# C4-08 C1 patch-001 formal L4: 4 loads x 3 pairs x 2 arms = 24 arms,
# identity-bound via extended probe (scheduler + kv_cache_coordinator SHA).
exec 9>/tmp/weekend-gpu.lock
echo "$(date -Is) c1-l4 waiting for lock..." >> weekend-runs/weekend-20261218/events.jsonl
flock 9
set -u
ROOT=~/experiments/inference-optimization-agent
cd $ROOT
source .venv/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_CACHE=cache/test-fixtures
export PYTHONHASHSEED=42
echo "$(date -Is) C1-L4 START" >> weekend-runs/weekend-20261218/events.jsonl
python3 acceptance-runs/c4-08-patch001-l4/l4_driver.py \
  > acceptance-runs/c4-08-patch001-l4/driver.log 2>&1
rc=$?
echo "$(date -Is) C1-L4 END rc=$rc" >> weekend-runs/weekend-20261218/events.jsonl

# Durable summary on disk
{
  echo "# C1 patch-001 formal L4 result ($(date -Is))"
  echo "rc=$rc"
  cat acceptance-runs/c4-08-patch001-l4/aggregate.json 2>/dev/null
  echo "## identity_ok counts"
  grep -o '"identity_ok": [a-z]*' acceptance-runs/c4-08-patch001-l4/arms/*/arm_identity.json \
    | sort | uniq -c
} > acceptance-runs/c4-08-patch001-l4/L4_RESULT.md 2>&1
echo C1-L4 COMPLETE
