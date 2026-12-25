#!/bin/bash
# C4-05-A GPU block: L2 model-output A/A collection + comparison, then L4
# four loads x 2 pairs, AB/BA order (run dirs are auto-timestamped; the log
# records the mapping).
set -u
cd ~/experiments/inference-optimization-agent
source .venv/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONHASHSEED=42 HF_HUB_OFFLINE=1 HF_HUB_CACHE=cache/test-fixtures
export TRANSFORMERS_OFFLINE=1

python -m ioa.correctness collect \
  --dataset experiments/correctness/cases.jsonl --pilot \
  --output acceptance-runs/c4-05a/L2/collect-a --model models/Qwen3-8B \
  >> c4-05a-gpu.log 2>&1
echo "L2 collect-a done $(date -Is)" >> c4-05a-gpu.log
python -m ioa.correctness collect \
  --dataset experiments/correctness/cases.jsonl --pilot \
  --output acceptance-runs/c4-05a/L2/collect-ap --model models/Qwen3-8B \
  >> c4-05a-gpu.log 2>&1
echo "L2 collect-ap done $(date -Is)" >> c4-05a-gpu.log
python -m ioa.correctness compare acceptance-runs/c4-05a/L2/collect-a \
  acceptance-runs/c4-05a/L2/collect-ap --max-logprob-delta 1e-4 \
  >> c4-05a-gpu.log 2>&1
echo "L2 COMPARE DONE" >> c4-05a-gpu.log

for load in "E1 128 1" "E2 128 2" "E3 512 1" "E4 512 2"; do
  set -- $load
  name=$1; input_len=$2; conc=$3
  for pair in 1 2; do
    if [ $((pair % 2)) -eq 1 ]; then order="a ap"; else order="ap a"; fi
    for variant in $order; do
      echo "L4 $name pair$pair $variant start $(date -Is)" >> c4-05a-gpu.log
      python -m ioa.bench --config configs/smoke-4090.json \
        --input-len $input_len --concurrency $conc \
        >> c4-05a-gpu.log 2>&1
      echo "L4 $name pair$pair $variant done $(date -Is)" >> c4-05a-gpu.log
    done
  done
done
echo "C4-05A GPU DONE" >> c4-05a-gpu.log
