#!/bin/bash
# Helper (run on Windows host via git-bash/CI only if needed): sync patch002
# artifacts from server to local repository. Not executed on Windows directly.
set -eu
ROOT="d:/BME/codex_CV_project/Inference Optimization Agent"
ACC="acceptance-runs/c4-08-patch002"
scp -r chunge:~/experiments/inference-optimization-agent/$ACC/* "$ROOT/$ACC/"
scp chunge:~/experiments/inference-optimization-agent/experiments/microbenchmark/golden/manifest.json \
  "$ROOT/experiments/microbenchmark/golden/manifest.json"
