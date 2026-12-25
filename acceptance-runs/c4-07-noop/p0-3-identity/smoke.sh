#!/bin/bash
# C4-07.5 P0-3: real GPU smoke (128/32/c1), baseline once + noop once, using
# the identity-bound serving wrapper so both arms record the scheduler that
# the ACTUAL vllm serve / EngineCore process imported (path + SHA-256).
# NOTE: called from gpu_queue_catchup.sh which ALREADY holds the flock.
# Do NOT flock again here - flock on the same fd from a child would deadlock.
set -u
ROOT=~/experiments/inference-optimization-agent
cd $ROOT
source .venv/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_CACHE=cache/test-fixtures
export IOA_REAL_VLLM=$(realpath .venv/bin/vllm)
export IOA_SITECUSTOMIZE_DIR=$ROOT/acceptance-runs/c4-07-noop/p0-3-identity
export PATH="$IOA_SITECUSTOMIZE_DIR:$PATH"
chmod +x "$IOA_SITECUSTOMIZE_DIR/vllm"
ADIR=$ROOT/acceptance-runs/c4-07-noop/p0-3-identity/smoke
mkdir -p "$ADIR"

for arm in baseline noop; do
  export IOA_ARM=$arm
  export IOA_RUN_ID="smoke128x32c1-$arm"
  export IOA_IDENTITY_PROBE_DIR="$ADIR/probes-$arm"
  rm -rf "$IOA_IDENTITY_PROBE_DIR"
  if [ "$arm" = "noop" ]; then
    export IOA_CANDIDATE_SOURCE="$ROOT/candidate-workspaces/noop/attempt-0003/source"
  else
    export IOA_CANDIDATE_SOURCE=""
  fi
  python -m ioa.bench --config configs/smoke-4090.json --input-len 128 --concurrency 1 \
    > "$ADIR/bench-$arm.log" 2>&1
  echo "$arm bench rc=$?" | tee -a "$ADIR/smoke.log"
done

python - "$ADIR" <<'PY'
import glob, hashlib, json, os, sys
adir = sys.argv[1]
out = {}
for arm in ("baseline", "noop"):
    probes = []
    for p in sorted(glob.glob(os.path.join(adir, "probes-" + arm, "probe-*.json"))):
        probes.append(json.load(open(p)))
    out[arm] = {"probes": probes,
                "scheduler_shas": sorted({p.get("scheduler_sha256") for p in probes}),
                "scheduler_files": sorted({p.get("scheduler_file") for p in probes}),
                "errors": [p for p in probes if "error" in p]}
b = set(out["baseline"]["scheduler_shas"])
c = set(out["noop"]["scheduler_shas"])
out["sha_sets_differ"] = bool(b and c and b != c)
out["expected"] = {
    "baseline": "2bd28fc32cea71370298bb8da0d9a0bbd163ab315b2c6428540131e3999a255f",
    "noop": "3041a6e3a25902141063cdd3157523844d4eab8d9a235f03a50805dcd2c02744",
}
with open(os.path.join(adir, "identity_summary.json"), "w") as fh:
    fh.write(json.dumps(out, indent=2, allow_nan=False) + "\n")
print(json.dumps({k: {"shas": out[k]["scheduler_shas"],
                      "n_probes": len(out[k]["probes"])}
                  for k in ("baseline", "noop")}, indent=2))
PY
