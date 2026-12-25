#!/bin/bash
# gpu_queue6.sh: C4-07 noop candidate full four-level acceptance (unattended).
# Same flock as queue5/queue7 (/tmp/weekend-gpu.lock). Resumable: each task
# records $T/<name>.exit and is skipped when exit=0 (breakpoint mode).
exec 9>/tmp/weekend-gpu.lock
flock 9
set -u
ROOT=~/experiments/inference-optimization-agent
CAMP=weekend-runs/weekend-20261218
cd $ROOT
source .venv/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_CACHE=cache/test-fixtures PYTHONHASHSEED=42
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
T=$CAMP/tasks
ACC=acceptance-runs/c4-07-noop
export ACC
mkdir -p $ACC $CAMP/logs $T
echo $$ > $CAMP/queue6.pid
date -Is > $CAMP/queue6_started_at

run_task() {
  local name=$1; shift
  local marker=$T/$name.exit
  if [[ -f $marker && $(cat $marker) == "0" ]]; then
    echo "$(date -Is) SKIP $name" >> $CAMP/events.jsonl
    return 0
  fi
  echo "$(date -Is) START $name" >> $CAMP/events.jsonl
  bash -c "$@" > $CAMP/logs/$name.log 2>&1
  echo $? > $marker
  echo "$(date -Is) END $name exit=$(cat $marker)" >> $CAMP/events.jsonl
  return 0
}

NOOP_WS=$(ls -1d candidate-workspaces/noop/attempt-* | sort | tail -1)
NOOP_WT=$NOOP_WS/source
STAMP=$(date +%Y%m%d-%H%M%S)
CAMP3=experiments/microbenchmark/campaigns/c4-07-noop-$STAMP
export NOOP_WT CAMP3

# ---------------------------------------------------------------- helpers
bench_l4() {
  # One GPU E2E arm: log L4 line, run bench.py, append the new run dir.
  local IL=$1 CON=$2 PAIR=$3 VARIANT=$4
  echo "L4 ${IL}x${CON} pair${PAIR} ${VARIANT} start $(date -Is)" >> $ACC/gpu.log
  local BEFORE AFTER RD
  BEFORE=$(find runs -maxdepth 1 -type d 2>/dev/null | sort)
  python -m ioa.bench --config configs/smoke-4090.json --input-len $IL --concurrency $CON
  local rc=$?
  if [ $rc -ne 0 ]; then
    echo "L4 ${IL}x${CON} pair${PAIR} ${VARIANT} FAILED rc=$rc" >> $ACC/gpu.log
    return $rc
  fi
  AFTER=$(find runs -maxdepth 1 -type d 2>/dev/null | sort)
  RD=$(comm -13 <(echo "$BEFORE") <(echo "$AFTER") | head -1)
  echo "runs/${RD#runs/}" >> $ACC/gpu.log
  return 0
}
export -f bench_l4

q6_l3_run() {
  # Formal paired microbench: a=/tmp/micro-src pristine vs ap=noop source.
  # S1..S6, 500 samples, warmup 50, 3 AB/BA pairs, taskset -c 8, serial.
  local APWT=$1 CAMP3=$2
  mkdir -p $CAMP3/batches
  local fail=0 pair variant order wt rc
  for pair in 1 2 3; do
    if [ $((pair % 2)) -eq 1 ]; then order="a ap"; else order="ap a"; fi
    for variant in $order; do
      wt=/tmp/micro-src
      [ "$variant" = "ap" ] && wt=$APWT
      taskset -c 8 python -m microbench.benchmark_scheduler \
        --worktree $wt \
        --golden experiments/microbenchmark/golden --gc-policy off_timed \
        --scenarios S1 S2 S3 S4 S5 S6 --samples 500 --warmup 50 \
        --batch-id pair0$pair-$variant \
        --output $CAMP3/batches/batch-pair0$pair-$variant
      rc=$?
      echo "$(date -Is) q6_l3 pair0$pair $variant exit=$rc" >> weekend-runs/weekend-20261218/logs/q6_l3.progress.log
      [ $rc -ne 0 ] && fail=1
    done
    python -m microbench.pair_deltas --campaign $CAMP3 --pairs $pair || fail=1
  done
  return $fail
}
export -f q6_l3_run

# --------------------------------------------------- write helper py files
cat > $ACC/build_probe.py <<'PYEOF'
"""q6_build: probe the actual noop candidate import and verify identity."""
import glob
import json
import os
import sys

sys.path.insert(0, os.getcwd())
from evaluation.candidate_workspace import load_manifest, source_root_of
from evaluation.source_identity import (
    SourceIdentityMismatch,
    probe_source_identity,
    verify_identity,
)

ACC = "acceptance-runs/c4-07-noop"
attempts = sorted(glob.glob("candidate-workspaces/noop/attempt-*"))
if not attempts:
    raise SystemExit("no noop attempt dir")
ws = attempts[-1]
manifest, record = load_manifest(ws)
probe = probe_source_identity(worktree=str(source_root_of(ws)),
                              role="q6-build")
verify_identity(probe, manifest, "q6-build")
out = {
    "workspace": ws,
    "candidate_id": manifest.candidate_id,
    "attempt": manifest.attempt,
    "identity_sha256": manifest.identity_sha256(),
    "resulting_source_sha256": manifest.resulting_source_sha256,
    "probe": probe,
}
with open(os.path.join(ACC, "source_identity.json"), "w",
          encoding="utf-8") as fh:
    fh.write(json.dumps(out, indent=2, sort_keys=True, default=str) + "\n")
print("Q6-BUILD IDENTITY-OK", manifest.candidate_id, manifest.attempt)
PYEOF

cat > $ACC/build_verdict.py <<'PYEOF'
"""q6_finish: simplified combined verdict for c4-07-noop.

Honest evidence mapping (what each level actually used):
- build        : q6_build source_identity.json (real import probe +
                 verify_identity against the frozen noop manifest)
- unit_tests   : q6_l1 exit marker from scheduler_tests.py --suite core
                 (junit artifacts under acceptance-runs/c4-07-noop/l1)
- L2 golden    : exploratory microbench batch noop-l2 summary
- microbenchmark: formal L3 campaign c4-07-noop-* pair deltas (median of
                 3 independent AB/BA pairs)
- e2e          : L4 GPU bench.py runs parsed from acceptance-runs/c4-07-
                 noop/gpu.log (4 loads x 3 pairs, per-load medians)
- correctness (model output): NOT RUN in this acceptance (outside queue6
  scope). judge() therefore cannot reach SUCCESS; that limitation is
  stated explicitly in REPORT.md instead of being fabricated.
"""
import glob
import hashlib
import json
import os
import statistics
import sys

sys.path.insert(0, os.getcwd())
from evaluation.acceptance_evidence import sanitize
from evaluation.acceptance_engine import judge_with_reason
from evaluation.acceptance_policy import AcceptancePolicy
from evaluation.acceptance_report import build_report
from evaluation.build_combined_evidence import parse_l4_log
from evaluation.candidate_workspace import load_manifest

ROOT = os.getcwd()
ACC = "acceptance-runs/c4-07-noop"
METRICS = ("output_throughput", "p99_ttft_ms", "p99_e2el_ms",
           "p50_tpot_ms")
HIGHER = {"output_throughput", "request_throughput"}


def sha256_file(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


attempts = sorted(glob.glob("candidate-workspaces/noop/attempt-*"))
ws = attempts[-1]
manifest, _record = load_manifest(ws)
identity = manifest.identity_sha256()


def level(name, payload, status="succeeded", workload=None):
    rec = {"candidate_identity_sha256": identity,
           "attempt": manifest.attempt, "level": name,
           "execution_status": status}
    if workload:
        rec["workload_sha256"] = workload
    rec.update(payload)
    return rec


# --- build (identity probe) ---
si = json.load(open(os.path.join(ACC, "source_identity.json")))
build_ok = si.get("identity_sha256") == identity
build = level("L1", {"passed": build_ok, "import_verified": True,
                     "workspace": si.get("workspace"),
                     "loaded_scheduler_sha256":
                         (si.get("probe") or {}).get("scheduler_sha256")},
              status="succeeded" if build_ok else "failed")

# --- unit tests (scheduler_tests core suite exit marker) ---
unit_exit = open("weekend-runs/weekend-20261218/tasks/q6_l1.exit"
                 ).read().strip()
unit = level("L1", {"passed": unit_exit == "0", "suite": "core",
                    "driver": "scheduler_tests.py"},
             status="succeeded" if unit_exit == "0" else "failed")

# --- L2 exploratory batch (golden check) ---
l2_files = sorted(glob.glob(os.path.join(ACC, "l2", "summary-*.json")))
golden_passed = False
if l2_files:
    s = json.load(open(l2_files[0]))
    cor = s.get("correctness") or {}
    golden_passed = len(cor) == 6 and all(
        not r.get("invalid_sample_ids") for r in cor.values())
l2 = level("L2", {"golden_passed": golden_passed, "batch": "noop-l2"})

# --- L3 formal campaign ---
camp_dirs = sorted(glob.glob(
    "experiments/microbenchmark/campaigns/c4-07-noop-*"))
camp = camp_dirs[-1] if camp_dirs else None
micro_results = {}
if camp:
    summaries = {}
    for path in sorted(glob.glob(os.path.join(
            camp, "batches", "batch-*", "summary-*.json"))):
        s = json.load(open(path))
        summaries[s["batch_id"]] = s
    for pair_id in range(1, 4):
        dp = os.path.join(camp, "pairs", "pair%02d-delta.json" % pair_id)
        if not os.path.isfile(dp):
            continue
        delta = json.load(open(dp))
        for scenario, rec in delta["per_scenario"].items():
            e = micro_results.setdefault(
                scenario, {"b": [], "c": [], "imp": []})
            e["b"].append(summaries["pair%02d-a" % pair_id]
                          ["results"][scenario]["stats"]["median_ns"])
            e["c"].append(summaries["pair%02d-ap" % pair_id]
                          ["results"][scenario]["stats"]["median_ns"])
            e["imp"].append(rec["improvement_pct"])
l3_results = {sc: {
    "improvement_pct": round(statistics.median(e["imp"]), 3),
    "median_ns": round(statistics.median(e["c"]), 1),
    "baseline_median_ns": round(statistics.median(e["b"]), 1),
    "independent_pairs": len(e["imp"]),
    "pair_improvements": e["imp"]}
    for sc, e in micro_results.items()}
micro = level("L3", {"preset": "formal", "results": l3_results},
              workload=sha256_file(os.path.join(ROOT, "microbench",
                                                "workloads.py")))

# --- L4 GPU E2E ---
entries = parse_l4_log(os.path.join(ACC, "gpu.log"))
runs, rwl = {}, {}
for ent in entries:
    rd = os.path.join(ROOT, "runs", ent["run_dir"])
    med = json.load(open(os.path.join(rd, "median.json")))
    wl = os.path.join(rd, "workload.jsonl")
    if os.path.isfile(wl):
        rwl[ent["run_dir"]] = sha256_file(wl)
    runs.setdefault((ent["load"], ent["pair"]), {})[ent["variant"]] = med
loads = {}
for load in sorted({l for l, _p in runs}):
    a_runs = [r for r in entries if r["load"] == load
              and r["variant"] == "a"]
    ap_runs = [r for r in entries if r["load"] == load
               and r["variant"] == "ap"]
    if not a_runs or not ap_runs:
        continue
    sha_a = rwl.get(a_runs[0]["run_dir"])
    sha_ap = rwl.get(ap_runs[0]["run_dir"])
    if not sha_a or sha_a != sha_ap:
        loads[load] = {"workload_mismatch": True,
                       "baseline_workload_sha256": sha_a,
                       "candidate_workload_sha256": sha_ap}
        continue
    loads[load] = {
        "baseline": {m: round(statistics.median(
            [runs[(load, p)]["a"][m] for p in (1, 2, 3)
             if (load, p) in runs and "a" in runs[(load, p)]]), 6)
            for m in METRICS},
        "candidate": {m: round(statistics.median(
            [runs[(load, p)]["ap"][m] for p in (1, 2, 3)
             if (load, p) in runs and "ap" in runs[(load, p)]]), 6)
            for m in METRICS},
        "baseline_workload_sha256": sha_a,
        "candidate_workload_sha256": sha_ap}
e2e = level("L4", {"loads": loads, "runs": len(entries)})

evidence = {
    "candidate_identity_sha256": identity,
    "attempt": manifest.attempt,
    "build": build,
    "unit_tests": unit,
    "microbenchmark": micro,
    "e2e": e2e,
    # model-output correctness intentionally absent (not in queue6 scope)
}
policy = AcceptancePolicy.from_files(os.path.join(
    ROOT, "experiments", "microbenchmark", "calibration.json"))
reason = judge_with_reason(evidence, manifest, policy)
verdict = reason["verdict"]
report = build_report(sanitize(evidence), manifest, policy)

# --- supplementary no-regression check (explicitly labeled, NOT judge) ---
worst = None
for _load, rec in sorted(loads.items()):
    if "baseline" not in rec:
        continue
    for m in policy.hard_regression_metrics:
        if m not in rec["candidate"]:
            continue
        d = (rec["candidate"][m] - rec["baseline"][m]) \
            / rec["baseline"][m] * 100
        if m in HIGHER:
            d = -d
        worst = d if worst is None else min(worst, d)
micro_reg = [s for s, r in l3_results.items()
             if r["improvement_pct"]
             <= -policy.micro_thresholds.get(s, 3.5)]
no_regression = (build_ok and unit_exit == "0" and not micro_reg
                 and worst is not None
                 and worst > -policy.e2e_regression_tolerance_pct)
supp = {
    "no_regression_verdict": ("PASS_NO_REGRESSION_OBSERVED"
                              if no_regression
                              else "REGRESSION_OR_INCOMPLETE"),
    "worst_l4_hard_metric_delta_pct": (None if worst is None
                                       else round(worst, 3)),
    "micro_regressions": micro_reg,
    "correctness_model_output_level": "NOT_RUN_IN_THIS_ACCEPTANCE",
}

with open(os.path.join(ACC, "combined_evidence.json"), "w",
          encoding="utf-8") as fh:
    fh.write(json.dumps(sanitize(evidence), indent=2,
                        allow_nan=False) + "\n")
with open(os.path.join(ACC, "verdict.json"), "w",
          encoding="utf-8") as fh:
    fh.write(json.dumps({
        "judge_verdict": verdict,
        "decision_reason": reason,
        "supplementary_no_regression": supp,
        "report": report,
    }, indent=2, allow_nan=False) + "\n")

lines = ["# C4-07 noop Acceptance Report", "",
         "judge verdict: %s" % verdict.upper(),
         "supplementary (no-regression check, NOT the formal judge): %s"
         % supp["no_regression_verdict"], "",
         "## Evidence provenance per level", ""]
lines.append("- build: real import probe via source_identity.py, "
             "verified against frozen noop manifest (%s) -> %s"
             % (si.get("workspace"),
                "PASSED" if build_ok else "FAILED"))
lines.append("- unit_tests (L1): scheduler_tests.py --suite core exit=%s "
             "-> %s" % (unit_exit,
                        "PASSED" if unit_exit == "0" else "FAILED"))
lines.append("- L2 golden: exploratory batch noop-l2 -> %s"
             % ("PASSED" if golden_passed else "FAILED/NOT VERIFIED"))
lines.append("- L3: formal campaign %s (3 AB/BA pairs, S1-S6, "
             "500 samples)" % (camp or "MISSING"))
lines.append("  " + ", ".join(
    "%s %+0.3f%% (n=%d)" % (s, r["improvement_pct"],
                            r["independent_pairs"])
    for s, r in sorted(l3_results.items())))
lines.append("- L4: %d GPU bench runs from %s/gpu.log; worst hard-metric "
             "delta across loads: %s%%"
             % (len(entries), ACC, supp["worst_l4_hard_metric_delta_pct"]))
lines.append("- correctness (model output): NOT RUN in this acceptance "
             "(outside queue6 scope); formal SUCCESS requires it.")
lines.append("")
lines.append("## Structured decision reason (C4-07.5 P0-1)")
lines.append("")
lines.append("- decision_stage: %s" % reason["decision_stage"])
lines.append("- reason_code: %s" % reason["reason_code"])
lines.append("- reason_detail: %s" % reason["reason_detail"])
lines.append("- consumed_evidence: %s" % ", ".join(
    reason["consumed_evidence"]))
lines.append("- missing_evidence: %s" % ", ".join(
    reason["missing_evidence"]))
lines.append("- skipped_stages: %s" % ", ".join(reason["skipped_stages"]))
lines.append("")
if verdict == "INCONCLUSIVE" and reason["decision_stage"] == "correctness":
    lines.append(
        "Interpretation: this INCONCLUSIVE means acceptance could NOT be "
        "concluded because the model-output correctness evidence (the L2 "
        "golden/model_output_passed record) is ABSENT. It does NOT mean a "
        "performance 'no gain' has been verified — that claim cannot be "
        "made without a completed model-output correctness comparison and "
        "the formal E2E judgment is short-circuited before the e2e stage.")
else:
    lines.append("Interpretation: verdict %s; reason_code %s."
                 % (verdict.upper(), reason["reason_code"]))
lines.append("")
lines.append("The L3 S1 +55.57% figure is a separate anomaly (see P0-2 "
             "diagnosis); it is NOT a validated performance gain.")
with open(os.path.join(ACC, "REPORT.md"), "w",
          encoding="utf-8") as fh:
    fh.write("\n".join(lines) + "\n")
print("judge verdict:", verdict)
print("supplementary:", supp["no_regression_verdict"])
PYEOF

# ------------------------------------------------------------------ tasks
run_task q6_build "python3 $ACC/build_probe.py"
run_task q6_l1 "python3 -m ioa.scheduler_tests --source-archive cache/source/scheduler-source.tar.gz --site-packages .venv/lib/python3.10/site-packages --fixture-cache cache/test-fixtures --suite core --output $ACC/l1"
run_task q6_l2 "taskset -c 8 python -m microbench.benchmark_scheduler --worktree $NOOP_WT --golden experiments/microbenchmark/golden --gc-policy off_timed --scenarios S1 S2 S3 S4 S5 S6 --samples 500 --warmup 50 --batch-id noop-l2 --output $ACC/l2"
run_task q6_l3 "q6_l3_run $NOOP_WT $CAMP3"

# L4: 4 loads x 3 pairs x 2 arms = 24 bench.py runs, AB/BA balanced
LOADS=("128 1" "128 2" "512 1" "512 2")
PAIRIDX=0
for p in 1 2 3; do
  for l in 0 1 2 3; do
    PAIRIDX=$((PAIRIDX+1))
    read -r IL CON <<< "${LOADS[$l]}"
    if [ $((PAIRIDX % 2)) -eq 1 ]; then ORDER="a ap"; else ORDER="ap a"; fi
    for variant in $ORDER; do
      run_task q6_l4_l$((l+1))_p${p}_$variant "bench_l4 $IL $CON $p $variant"
    done
  done
done

run_task q6_finish "python3 $ACC/build_verdict.py"

echo "$(date -Is) QUEUE6 COMPLETE" >> $CAMP/events.jsonl
echo QUEUE6 COMPLETE
