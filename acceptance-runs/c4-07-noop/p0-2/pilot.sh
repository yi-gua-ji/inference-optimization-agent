#!/bin/bash
# C4-07.5 P0-2: small-scale D1-D4 pilot on CPU8 single core, serial,
# holding the same /tmp/weekend-gpu.lock so CPU microbench never overlaps
# GPU bench. Scenarios S1,S2,S4, 40 samples + 10 warmup per arm.
#   D1 baseline vs baseline (same /tmp/micro-src)
#   D2 independent same-source copy vs original (/tmp/micro-src copy)
#   D3 baseline vs noop
#   D4 noop vs baseline (reverse order)
# NOTE: called from gpu_queue_catchup.sh which ALREADY holds the flock.
# Do NOT flock again here - flock on the same fd from a child would deadlock.
set -u
ROOT=~/experiments/inference-optimization-agent
cd $ROOT
source .venv/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_CACHE=cache/test-fixtures
export PYTHONHASHSEED=42 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
OUT=$ROOT/acceptance-runs/c4-07-noop/p0-2/pilot
BASE=/tmp/micro-src
NOOP=$ROOT/candidate-workspaces/noop/attempt-0003/source
COPY=$OUT/src-copy-base
mkdir -p "$OUT"
if [ ! -d "$COPY" ]; then
  cp -a "$BASE" "$COPY"
  echo "created independent copy: $COPY"
fi

run_batch() {
  local tag=$1 wt=$2
  local dir=$OUT/batch-$tag
  if [ -f "$dir/summary-$tag.json" ]; then echo "SKIP $tag"; return 0; fi
  # CPU8 + SMT sibling core state before the batch
  {
    echo "tag=$tag worktree=$wt timestamp=$(date -Is)"
    echo "taskset_cpu8=$(taskset -cp 8 2>/dev/null)"
    echo "cpu8_smt_siblings=$(cat /sys/devices/system/cpu/cpu8/topology/thread_siblings_list 2>/dev/null)"
    echo "cpu8_online=$(cat /sys/devices/system/cpu/cpu8/online 2>/dev/null)"
    echo "cpu8_scaling_governor=$(cat /sys/devices/system/cpu/cpufreq/policy8/scaling_governor 2>/dev/null)"
    echo "cpu8_scaling_cur_freq=$(cat /sys/devices/system/cpu/cpufreq/policy8/scaling_cur_freq 2>/dev/null)"
    echo "loadavg=$(cat /proc/loadavg)"
    echo "top_cpu=$(ps -eo pid,pcpu,stat,comm --sort=-pcpu | head -6)"
  } > "$OUT/env-$tag.txt" 2>&1
  { time taskset -c 8 python -m microbench.benchmark_scheduler \
      --worktree "$wt" \
      --golden experiments/microbenchmark/golden \
      --gc-policy off_timed --scenarios S1 S2 S4 \
      --samples 40 --warmup 10 --batch-id "$tag" --output "$dir" ; } \
      > "$OUT/log-$tag.txt" 2>&1
  local rc=$?
  echo "BATCH $tag rc=$rc" | tee -a "$OUT/pilot.log"
  grep -E '^(real|user|sys)' "$OUT/log-$tag.txt" >> "$OUT/env-$tag.txt" 2>/dev/null || true
  return $rc
}

# D1: baseline vs baseline
run_batch D1-a "$BASE"; run_batch D1-ap "$BASE"
# D2: independent same-source copy vs original
run_batch D2-a "$BASE"; run_batch D2-ap "$COPY"
# D3: baseline vs noop
run_batch D3-a "$BASE"; run_batch D3-ap "$NOOP"
# D4: noop vs baseline (reverse)
run_batch D4-a "$NOOP"; run_batch D4-ap "$BASE"

python - "$OUT" <<'PY'
import json, os, sys, statistics
out = sys.argv[1]
s = {}
for tag in ("D1", "D2", "D3", "D4"):
    for arm in ("a", "ap"):
        p = os.path.join(out, "batch-%s-%s" % (tag, arm),
                         "summary-%s-%s.json" % (tag, arm))
        if os.path.isfile(p):
            s[(tag, arm)] = json.load(open(p))
res = {}
for tag in ("D1", "D2", "D3", "D4"):
    if (tag, "a") not in s or (tag, "ap") not in s:
        continue
    per = {}
    for sc in ("S1", "S2", "S4"):
        a = s[(tag, "a")]["results"][sc]["stats"]
        c = s[(tag, "ap")]["results"][sc]["stats"]
        if not a["median_ns"] or not c["median_ns"]:
            per[sc] = {"error": "no valid samples"}
            continue
        imp = (a["median_ns"] - c["median_ns"]) / a["median_ns"] * 100
        per[sc] = {"baseline_median_us": round(a["median_ns"]/1000, 2),
                   "candidate_median_us": round(c["median_ns"]/1000, 2),
                   "improvement_pct": round(imp, 3),
                   "baseline_mad_us": round(a["mad_ns"]/1000, 2),
                   "candidate_mad_us": round(c["mad_ns"]/1000, 2),
                   "baseline_p95_us": round(a["p95_ns"]/1000, 2),
                   "candidate_p95_us": round(c["p95_ns"]/1000, 2),
                   "baseline_p99_us": round(a["p99_ns"]/1000, 2),
                   "candidate_p99_us": round(c["p99_ns"]/1000, 2),
                   "valid_samples_a": a["valid_samples"],
                   "valid_samples_ap": c["valid_samples"],
                   "golden_sha256": s[(tag, "a")]["results"][sc]["output_sha256"],
                   "golden_sha256_matches": (
                       s[(tag, "a")]["results"][sc]["output_sha256"] ==
                       s[(tag, "ap")]["results"][sc]["output_sha256"]),
                   "config_sha256_a": s[(tag, "a")]["config_sha256"],
                   "config_sha256_ap": s[(tag, "ap")]["config_sha256"],
                   "runner_sha256": s[(tag, "a")]["config"]["runner_sha256"]}
    res[tag] = per
with open(os.path.join(out, "pilot_deltas.json"), "w") as fh:
    fh.write(json.dumps(res, indent=2, allow_nan=False) + "\n")
print(json.dumps(res, indent=2))
PY
