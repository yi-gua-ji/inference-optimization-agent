#!/bin/bash
# A/A stability experiment: repeated identical benchmarks with no code changes,
# fixed vLLM 0.10.2 and the frozen smoke-4090 workload, for per-metric noise
# calibration. Each run keeps its full raw record under runs/<UTCtimestamp>/.
set -u
cd ~/experiments/inference-optimization-agent
source .venv/bin/activate
for spec in "128 1" "128 2" "512 1" "512 2"; do
  set -- $spec
  input=$1
  conc=$2
  for i in $(seq 1 12); do
    stamp=$(date +%Y%m%dT%H%M%S)
    echo "=== input=$input concurrency=$conc run=$i start=$(date -Is) ==="
    if python -m ioa.bench --config configs/smoke-4090.json --input-len "$input" \
        --concurrency "$conc" > "aa-${input}-${conc}-${stamp}.log" 2>&1; then
      echo "=== ok input=$input concurrency=$conc run=$i done=$(date -Is) ==="
    else
      echo "=== RUN FAILED input=$input concurrency=$conc run=$i done=$(date -Is) ==="
    fi
  done
done
echo "AA_EXPERIMENT_ALL_DONE $(date -Is)"
