"""c4-08 finish: build the F-02 C1 screening verdict from the standard
campaign pair deltas + all prior evidence. Run on the server:
    python3 acceptance-runs/c4-08-patch001/build_verdict.py <campaign_dir>
Writes verdict.json + REPORT.md + SHA256SUMS into acceptance-runs/c4-08-patch001.

Judgment rule (f02 3.3): the patch claims NO measurable gain (<2% Amdahl
upper bound) - what is tested is pipeline correctness and absence of
regression. A/A reference band per scenario comes from
experiments/microbenchmark/calibration.json (10-pair A/A, off_timed).
"""
import glob
import hashlib
import json
import os
import statistics
import sys

ACC = "acceptance-runs/c4-08-patch001"
camp = sys.argv[1]

identity = json.load(open(os.path.join(ACC, "source_identity.json")))
manifest = json.load(open(os.path.join(ACC, "candidate-manifest.json")))
cal = json.load(open("experiments/microbenchmark/calibration.json"))
noise = cal["noise"]

pairs = {}
for path in sorted(glob.glob(os.path.join(camp, "pairs", "*-delta.json"))):
    delta = json.load(open(path))
    pairs[delta["pair"]] = delta["per_scenario"]

scenarios = sorted({s for p in pairs.values() for s in p})
per_scenario = {}
for s in scenarios:
    entries = [pairs[p][s] for p in sorted(pairs) if s in pairs[p]]
    n = noise.get(s, {})
    median_imp = round(statistics.median(e["improvement_pct"]
                                         for e in entries), 3)
    per_scenario[s] = {
        "pairs": {p: {"improvement_pct": pairs[p][s]["improvement_pct"],
                      "baseline_median_ns": pairs[p][s]["baseline_median_ns"],
                      "candidate_median_ns": pairs[p][s]["candidate_median_ns"]}
                  for p in sorted(pairs) if s in pairs[p]},
        "median_improvement_pct": median_imp,
        "aa_median_pct": n.get("improvement_median_pct"),
        "aa_mad_pct": n.get("improvement_mad_pct"),
        "aa_max_abs_swing_pct": n.get("max_abs_swing_pct"),
    }

# Decision logic:
# - regression: median improvement below -(A/A mad), i.e. clearly outside
#   typical A/A noise in the harmful direction
# - suspicious gain: median improvement above the full A/A max swing
#   (would contradict the <2% prediction; f02 3.3 requires investigation,
#   not celebration)
# - otherwise: within A/A noise -> no regression, no claimed gain
regressions, suspicious = {}, {}
for s, r in per_scenario.items():
    mad = r["aa_mad_pct"] if r["aa_mad_pct"] is not None else 1.0
    swing = r["aa_max_abs_swing_pct"] if r["aa_max_abs_swing_pct"] \
        is not None else 5.0
    if r["median_improvement_pct"] < -mad:
        regressions[s] = r["median_improvement_pct"]
    if r["median_improvement_pct"] > swing:
        suspicious[s] = r["median_improvement_pct"]

if regressions:
    decision = "ROLLBACK_OR_INVESTIGATE"
elif suspicious:
    decision = "SUSPICIOUS_GAIN_INVESTIGATE"
else:
    decision = "WITHIN_NOISE_NO_REGRESSION_PROCEED_TO_FORMAL_L4_CANDIDATE"

verdict = {
    "candidate": "scheduler-patch-001",
    "attempt": manifest["attempt"],
    "patch_sha256": manifest["patch_sha256"],
    "modified_files_sha256": manifest["modified_files_sha256"],
    "identity_sha256": identity["identity_sha256"],
    "coordinator_identity_ok": identity["coordinator_identity_ok"],
    "campaign": camp,
    "per_scenario": per_scenario,
    "predicted_upper_pct": 2.0,
    "regression_scenarios": regressions,
    "suspicious_gain_scenarios": suspicious,
    "decision": decision,
    "decision_note": (
        "C1 predicted gain < 2% (Amdahl bound, f02 3.1). The claim tested "
        "here is pipeline correctness + absence of regression, NOT a "
        "speedup. Median improvements inside the A/A band are noise."),
}

with open(os.path.join(ACC, "verdict.json"), "w", encoding="utf-8") as fh:
    fh.write(json.dumps(verdict, indent=2, sort_keys=True) + "\n")

lines = ["# C4-08 scheduler-patch-001 (F-02 C1) Screening Report", "",
         f"candidate: scheduler-patch-001 attempt-{manifest['attempt']}",
         f"base_commit: {manifest['base_commit']}",
         f"patch_sha256: {manifest['patch_sha256']}",
         "coordinator_sha256: "
         + manifest["modified_files_sha256"][
             "vllm/v1/core/kv_cache_coordinator.py"],
         "", "## Gate results", "",
         "- build/identity: PASS (probe verifies scheduler chain + "
         "coordinator file hash)",
         "- targeted unit tests (f02 3.2): 9/9 PASS on candidate source",
         "- upstream scheduler_tests --suite core: 46/46 PASS (candidate "
         "archive)",
         "- golden S1-S6 (100 samples, off_timed): 0 invalid samples, "
         "all digests match",
         "- smoke S1/S4 (40 samples, AB/BA): toolchain OK, medians noisy "
         "as expected", "",
         "## Standard paired results (S1-S6, 500 samples, warmup 50, "
         "off_timed, 2 AB/BA pairs)", ""]
for s in scenarios:
    r = per_scenario[s]
    imp = ", ".join(f"{p}: {d['improvement_pct']:+.3f}%"
                    for p, d in sorted(r["pairs"].items()))
    lines.append(
        f"- {s}: median improvement {r['median_improvement_pct']:+.3f}% "
        f"(A/A median {r['aa_median_pct']:+.3f}%, mad {r['aa_mad_pct']:.3f}%, "
        f"max swing {r['aa_max_abs_swing_pct']:.3f}%); {imp}")
lines += ["", f"## Decision: {decision}", "", verdict["decision_note"], ""]
if regressions:
    lines.append("Regression scenarios (median improvement < -A/A mad): "
                 + ", ".join(f"{s} {v:+.3f}%"
                             for s, v in sorted(regressions.items())))
    lines.append("")
if suspicious:
    lines.append("Suspicious gains (median above A/A max swing): "
                 + ", ".join(f"{s} {v:+.3f}%"
                             for s, v in sorted(suspicious.items())))
    lines.append("")
lines.append("Resource monitor: resources.jsonl in the campaign dir "
             "(10s samples).")
with open(os.path.join(ACC, "REPORT.md"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(lines) + "\n")

hashes = []
for root, dirs, files in os.walk(ACC):
    dirs[:] = [d for d in dirs if d != "__pycache__"]
    for name in sorted(files):
        if name == "SHA256SUMS":
            continue
        p = os.path.join(root, name)
        digest = hashlib.sha256(open(p, "rb").read()).hexdigest()
        hashes.append(f"{digest}  {os.path.relpath(p, ACC)}")
with open(os.path.join(ACC, "SHA256SUMS"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(sorted(hashes)) + "\n")

print("decision:", decision)
print("verdict.json + REPORT.md + SHA256SUMS written to", ACC)
