#!/bin/bash
# c4-08-patch002 Golden L2: candidate source, S1-S6 + S7-D/S8-M x 100 samples,
# 0 invalid required. CPU8 serial, off_timed, flock, independent process.
set -u
cd ~/experiments/inference-optimization-agent
source .venv/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_CACHE=cache/test-fixtures
export PYTHONHASHSEED=42 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
ACC=acceptance-runs/c4-08-patch002
CAND=candidate-workspaces/scheduler-patch-002/attempt-0001/source
GOLDEN=experiments/microbenchmark/golden

exec 9>/tmp/weekend-gpu.lock
flock 9

echo "[$(date -Is)] Golden L2 start"
taskset -c 8 python -m microbench.benchmark_scheduler \
  --worktree $CAND --golden $GOLDEN --gc-policy off_timed \
  --scenarios S1 S2 S3 S4 S5 S6 S7-D S8-M \
  --samples 100 --warmup 50 --batch-id golden-l2 \
  --output $ACC/golden-l2
RC=$?
echo "GOLDEN-L2-RUN-EXIT $RC"
python3 - <<'PY'
import json, sys
acc = "acceptance-runs/c4-08-patch002"
s = json.load(open(f"{acc}/golden-l2/summary-golden-l2.json"))
bad = 0
for k, v in sorted(s["correctness"].items()):
    n = len(v["invalid_sample_ids"])
    bad += n
    print(k, "reference", v["reference_sha256"][:12], "invalid", n)
ok = (bad == 0 and len(s["correctness"]) == 8)
print("GOLDEN-L2-" + ("PASS" if ok else "FAIL"))
sys.exit(0 if ok else 1)
PY
echo "GOLDEN-L2-FINAL-EXIT $?"
