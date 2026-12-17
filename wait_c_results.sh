#!/bin/bash
# Server-side waiter: when C FIXED4 appears, compute and store the three
# degradation reports into c-results.md
cd ~/experiments/inference-optimization-agent
source .venv/bin/activate
for i in $(seq 1 100); do
  grep -q 'C FIXED4' c4-05c.log && break
  sleep 60
done
{
  echo "# C4-05-C degradation results ($(date -Is))"
  grep 'C FIXED4' c4-05c.log
  for us in 7 37 111; do
    d=$(ls -d experiments/microbenchmark/campaigns/c4-05c-??????-$us 2>/dev/null | tail -1)
    echo "== $d"
    python3 -m microbench.pair_deltas --campaign $d --pairs 3 2>&1 | tail -6
  done
} > c-results.md 2>&1
echo "RESULTS READY $(date -Is)" >> c-results.md
