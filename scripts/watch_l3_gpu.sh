#!/bin/bash
# Watch for c4-05a-l3 completion, then launch the GPU block.
cd ~/experiments/inference-optimization-agent
while ! grep -q "all pairs complete" c4-05a.log 2>/dev/null; do
  sleep 60
done
nohup bash scripts/run_c4_05a_gpu.sh > /dev/null 2>&1 &
echo "GPU BLOCK LAUNCHED $(date -Is)" >> c4-05a-gpu.log
