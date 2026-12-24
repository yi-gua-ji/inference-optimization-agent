#!/bin/bash
# C4-08 D1 patch-002 formal L4: 4 loads x 3 pairs x 2 arms = 24 arms,
# identity-bound via extended probe (scheduler + kv_cache_manager SHA).
exec 9>/tmp/weekend-gpu.lock
echo "$(date -Is) d1-l4 waiting for lock..." >> weekend-runs/weekend-20261218/events.jsonl
flock 9
set -u
ROOT=~/experiments/inference-optimization-agent
cd $ROOT
source .venv/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_CACHE=cache/test-fixtures
export PYTHONHASHSEED=42
echo "$(date -Is) D1-L4 START" >> weekend-runs/weekend-20261218/events.jsonl
python3 acceptance-runs/c4-08-patch002-l4/l4_driver.py \
  > acceptance-runs/c4-08-patch002-l4/driver.log 2>&1
rc=$?
echo "$(date -Is) D1-L4 END rc=$rc" >> weekend-runs/weekend-20261218/events.jsonl
{
  echo "# D1 patch-002 formal L4 result ($(date -Is))"
  echo "rc=$rc"
  cat acceptance-runs/c4-08-patch002-l4/l4/aggregate.json 2>/dev/null
  echo "## identity_ok counts"
  grep -o '"identity_ok": [a-z]*' acceptance-runs/c4-08-patch002-l4/l4/arms/*/arm_identity.json \
    | sort | uniq -c
} > acceptance-runs/c4-08-patch002-l4/L4_RESULT.md 2>&1
echo D1-L4 COMPLETE
