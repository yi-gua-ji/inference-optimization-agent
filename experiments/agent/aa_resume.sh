#!/bin/bash
# Resume the A/A stability experiment: count completed runs per config (a run
# counts only if its runs/<dir>/median.json exists), then run the missing ones.
set -u
cd ~/experiments/inference-optimization-agent
source .venv/bin/activate
for spec in "128 1" "128 2" "512 1" "512 2"; do
  set -- $spec
  input=$1
  conc=$2
  ok=0
  for f in aa-${input}-${conc}-*.log; do
    [ -e "$f" ] || continue
    dir=$(head -1 "$f")
    [ -f "$dir/median.json" ] && ok=$((ok + 1))
  done
  need=$((12 - ok))
  echo "=== config input=$input concurrency=$conc has $ok ok runs, needs $need more ==="
  i=0
  while [ $i -lt $need ]; do
    i=$((i + 1))
    stamp=$(date +%Y%m%dT%H%M%S)
    echo "=== resume input=$input concurrency=$conc run=$i start=$(date -Is) ==="
    if python -m ioa.bench --config configs/smoke-4090.json --input-len "$input" \
        --concurrency "$conc" > "aa-${input}-${conc}-${stamp}.log" 2>&1; then
      echo "=== ok input=$input concurrency=$conc run=$i done=$(date -Is) ==="
    else
      echo "=== RUN FAILED input=$input concurrency=$conc run=$i done=$(date -Is) ==="
    fi
  done
done
echo "AA_RESUME_DONE $(date -Is)"
