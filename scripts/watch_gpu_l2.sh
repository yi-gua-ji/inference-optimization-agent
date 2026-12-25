#!/bin/bash
# After the main GPU block finishes, redo the L2 model-output A/A with the
# correct collect arguments.
cd ~/experiments/inference-optimization-agent
source .venv/bin/activate
export PYTHONHASHSEED=42 HF_HUB_OFFLINE=1 HF_HUB_CACHE=cache/test-fixtures
export TRANSFORMERS_OFFLINE=1
while ! grep -q "C4-05A GPU DONE" c4-05a-gpu.log 2>/dev/null; do
  sleep 60
done
python -m ioa.correctness collect --dataset experiments/correctness/cases.jsonl \
  --limit 20 --serial \
  --output acceptance-runs/c4-05a/L2/collect-a --model models/Qwen3-8B \
  >> c4-05a-gpu.log 2>&1
echo "L2 collect-a done $(date -Is)" >> c4-05a-gpu.log
python -m ioa.correctness collect --dataset experiments/correctness/cases.jsonl \
  --limit 20 --serial \
  --output acceptance-runs/c4-05a/L2/collect-ap --model models/Qwen3-8B \
  >> c4-05a-gpu.log 2>&1
echo "L2 collect-ap done $(date -Is)" >> c4-05a-gpu.log
python -m ioa.correctness compare acceptance-runs/c4-05a/L2/collect-a \
  acceptance-runs/c4-05a/L2/collect-ap --max-logprob-delta 1e-4 \
  >> c4-05a-gpu.log 2>&1
echo "L2 RETRY DONE $(date -Is)" >> c4-05a-gpu.log
