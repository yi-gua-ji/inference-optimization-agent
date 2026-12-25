"""Unified AcceptanceEngine verdict for c4-07-noop-formal-v1.

Consumes ALL real L1/L2-Golden/L2-Model/L3/L4 evidence from this campaign and
produces verdict.json / combined_evidence.json / decision_trace.json /
REPORT.md / SHA256SUMS. The verdict is whatever judge_with_reason() returns;
it is NEVER forced to INCONCLUSIVE by hand.
"""
import glob
import hashlib
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path("/home/ycg/experiments/inference-optimization-agent")
os.chdir(str(ROOT))
sys.path.insert(0, str(ROOT))

from evaluation.acceptance_evidence import sanitize  # noqa: E402
from evaluation.acceptance_engine import judge_with_reason  # noqa: E402
from evaluation.acceptance_policy import AcceptancePolicy  # noqa: E402
from evaluation.acceptance_report import build_report  # noqa: E402
from evaluation.candidate_workspace import load_manifest  # noqa: E402
from ioa.correctness import run_correctness  # noqa: E402

ACC = ROOT / "acceptance-runs" / "c4-07-noop-formal-v1"
NOOP = ROOT / "candidate-workspaces" / "noop" / "attempt-0003"
METRICS = ("output_throughput", "request_throughput", "p50_ttft_ms",
           "p95_ttft_ms", "p99_ttft_ms", "p50_tpot_ms", "p95_tpot_ms",
           "p99_tpot_ms", "p50_e2el_ms", "p95_e2el_ms", "p99_e2el_ms")
E2E_METRICS = ("output_throughput", "request_throughput", "p99_ttft_ms",
               "p99_e2el_ms")
HIGHER = {"output_throughput", "request_throughput"}
SCENARIOS = ["S1", "S2", "S3", "S4", "S5", "S6"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def jload(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def level(manifest, identity, name, payload, status="succeeded", workload=None):
    rec = {"candidate_identity_sha256": identity,
           "attempt": manifest.attempt,
           "level": name,
           "execution_status": status}
    if workload:
        rec["workload_sha256"] = workload
    rec.update(payload)
    return rec


def marker(name):
    path = ACC / "tasks" / (name + ".exit")
    if not path.is_file():
        return {"executed": False, "exit_code": None}
    return {"executed": True, "exit_code": path.read_text(encoding="utf-8").strip()}


def parse_runner_result(log_path):
    path = Path(log_path)
    if not path.is_file():
        return None
    for line in reversed(path.read_text(encoding="utf-8").splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                obj = json.loads(line)
                if "counts" in obj or "status" in obj:
                    return obj
            except (ValueError, TypeError):
                continue
    return None


def main():
    manifest, _rec = load_manifest(NOOP)
    identity = manifest.identity_sha256()
    frozen = jload(ACC / "frozen.json", {})
    # P0-4.1: the manifest's base_commit field was recorded as "unknown" at
    # workspace-creation time (the base worktree /tmp/micro-src is a git
    # ARCHIVE extraction, no .git). The real pinned commit IS recoverable:
    # scheduler_tests.REVISION + the pax comment of the original
    # cache/source/scheduler-source.tar.gz both pin it, and frozen.json now
    # records the resolved commit with its provenance chain. It is carried
    # as INFORMATIONAL evidence only - rewriting the identity-bearing
    # base_commit field would change candidate identity and invalidate the
    # hash-bound evidence of all four levels.
    source_commit = frozen.get("source_commit") or {}
    base_commit_resolved = source_commit.get("base_commit_resolved")
    base_commit_provenance = source_commit.get("base_commit_provenance")
    policy = AcceptancePolicy.from_files(
        ROOT / "experiments" / "microbenchmark" / "calibration.json")

    marks = {name: marker(name) for name in (
        "preflight", "l1_probe", "l1_archive", "l1_tests", "l2_golden",
        "l2_model", "l3_pilot", "l3_formal", "l4_arms", "verdict")}
    skipped_l3 = (ACC / "tasks" / "l3_formal.skipped").is_file()

    unconsumed = []
    contamination = []

    # ---------------- build (L1 identity probe) ----------------
    probe = jload(ACC / "l1" / "probe_identity.json", {})
    build_ok = bool(probe.get("passed") is True)
    build = level(manifest, identity, "L1", {
        "passed": build_ok,
        "import_verified": bool(probe.get("probe", {}).get("vllm_available")),
        "workspace": probe.get("workspace"),
        "loaded_scheduler_path": probe.get("scheduler_file"),
        "loaded_scheduler_sha256": probe.get("scheduler_sha256"),
        "expected_scheduler_sha256": probe.get("expected_scheduler_sha256"),
        "verify_identity": probe.get("verify_identity"),
        "probe_role": probe.get("probe", {}).get("role"),
    }, status="succeeded" if build_ok else "failed")
    if not build_ok:
        contamination.append("L1 identity probe did not prove noop source load")

    # ---------------- unit tests (L1 upstream 46) ----------------
    runner = parse_runner_result(ACC / "l1" / "scheduler-tests" / "runner.log")
    junit_paths = sorted((ACC / "l1" / "scheduler-tests").glob("*/artifacts/junit.xml"))
    counts = (runner or {}).get("counts") or {}
    unit_ok = bool(runner and runner.get("status") == "succeeded"
                   and counts.get("tests") == 46
                   and counts.get("passed") == 46
                   and counts.get("failures") == 0
                   and counts.get("errors") == 0
                   and junit_paths)
    fresh_archive = jload(ACC / "l1" / "fresh_archive.json", {})
    unit = level(manifest, identity, "L1", {
        "passed": unit_ok,
        "suite": "core",
        "driver": "scheduler_tests.py",
        "counts": counts,
        "junit_xml": str(junit_paths[-1]) if junit_paths else None,
        "fresh_source_archive": fresh_archive.get("archive"),
        "archive_sha256": fresh_archive.get("archive_sha256"),
        "old_cached_archive_used": fresh_archive.get("old_cached_archive_used"),
        "revision_ok": fresh_archive.get("revision_ok"),
    }, status="succeeded" if unit_ok else "failed")

    # ---------------- L2 golden ----------------
    golden_sum = jload(ACC / "l2-golden" / "summary-l2-golden.json", {})
    cor = golden_sum.get("correctness") or {}
    golden_invalid = {s: r.get("invalid_sample_ids") for s, r in cor.items()
                      if r.get("invalid_sample_ids")}
    valid_counts = {s: (golden_sum.get("results", {}).get(s, {})
                        .get("stats", {}).get("valid_samples"))
                    for s in SCENARIOS}
    golden_ok = bool(len(cor) == 6 and not golden_invalid
                     and all(valid_counts.get(s) == 500 for s in SCENARIOS))
    if golden_invalid:
        contamination.append("L2 golden invalid samples: %s" % golden_invalid)

    # ---------------- L2 model output ----------------
    # compare reports live in the NEW campaign; collected data stays read-only.
    cmp_formal = jload(ACC / "l2-model" / "compare_formal.json", {})
    cmp_reports = {}
    for n in (1, 2, 3):
        r = jload(ACC / "l2-model" / ("compare-ref%d-formal.json" % n), {})
        cmp_reports["ref%d" % n] = {
            "passed": r.get("passed"),
            "computed_by": r.get("computed_by"),
            "samples": (r.get("result") or {}).get("samples"),
            "token_mismatch_requests": (r.get("result") or {}).get(
                "token_mismatch_requests"),
            "max_matched_logprob_delta": (r.get("result") or {}).get(
                "max_matched_logprob_delta"),
            "error": r.get("error"),
        }
    compat = cmp_formal.get("identity_compatibility") or {}
    model_ok = bool(
        cmp_formal.get("all_passed") is True
        and compat.get("overall_compatible") is True
        and all(v.get("passed") is True for v in cmp_reports.values()))
    if not model_ok:
        contamination.append("L2 model-output compare did not pass all 3 refs")

    correctness = level(manifest, identity, "L2", {
        "golden_passed": golden_ok,
        "model_output_passed": model_ok,
        "golden_samples_per_scenario": 500,
        "golden_valid_samples": valid_counts,
        "golden_invalid_samples": golden_invalid,
        "model_samples": (cmp_formal.get("comparisons", {})
                          .get("ref1", {}).get("samples")),
        "max_matched_logprob_delta": (cmp_formal.get("comparisons", {})
                                      .get("ref1", {}).get(
                                          "max_matched_logprob_delta")),
        "model_compare_reports": cmp_reports,
        "model_identity_compatibility": compat,
        "model_compared_by": "correctness.run_correctness",
        "model_policy": cmp_formal.get("policy"),
    }, status="succeeded" if (golden_ok or model_ok) else "failed")

    # ---------------- L3 microbenchmark ----------------
    # P0-4.1 schema fix: the REAL l3 aggregate.json provides
    # baseline_median_ns / candidate_median_ns / pair_improvements /
    # independent_pairs per scenario - there is NO single median_ns field.
    # improvement_pct is the MEDIAN of the per-pair AB/BA improvements
    # (user rule: formal conclusions use the per-pair improvement median;
    # a ratio of the two arm medians is never substituted).
    l3_agg = jload(ACC / "l3" / "aggregate.json", {})
    l3_config = jload(ACC / "l3" / "config.json", {})
    l3_results = l3_agg.get("results") or {}

    def _scn_ok(rec):
        imp = rec.get("improvement_pct")
        base, cand = (rec.get("baseline_median_ns"),
                      rec.get("candidate_median_ns"))
        pairs = rec.get("pair_improvements")
        if not isinstance(imp, (int, float)) or isinstance(imp, bool) \
                or not math.isfinite(imp):
            return False
        for arm_median in (base, cand):
            if not isinstance(arm_median, (int, float)) \
                    or isinstance(arm_median, bool) \
                    or not math.isfinite(arm_median) or arm_median <= 0:
                return False
        if not isinstance(pairs, list) or not pairs \
                or any(not isinstance(p, (int, float)) or isinstance(p, bool)
                       or not math.isfinite(p) for p in pairs):
            return False
        if rec.get("independent_pairs") != len(pairs) \
                or rec.get("independent_pairs") != l3_config.get("pairs"):
            return False
        # improvement_pct must be the median of the per-pair improvements.
        return abs(imp - statistics.median(pairs)) <= 0.01

    l3_ok = bool(l3_config.get("preset") == "formal"
                 and len(l3_results) == 6
                 and l3_agg.get("all_batches_golden_valid") is True
                 and all(_scn_ok(r) for r in l3_results.values()))
    micro = level(manifest, identity, "L3", {
        "preset": l3_config.get("preset", "formal"),
        "results": l3_results,
        "pairs": l3_config.get("pairs"),
        "samples": l3_config.get("samples"),
        "warmup": l3_config.get("warmup"),
        "gc_policy": l3_config.get("gc_policy"),
        "cpu_affinity": l3_config.get("cpu_affinity"),
        "metric_semantics": (
            "improvement_pct is the median of the per-pair AB/BA "
            "improvements (pair_improvements, independent_pairs=%s); "
            "baseline_median_ns/candidate_median_ns are informational "
            "two-arm medians and are NEVER ratioed into a verdict metric"
            % l3_config.get("pairs")),
        "raw_samples_preserved": l3_agg.get("raw_samples_preserved"),
        "all_batches_golden_valid": l3_agg.get("all_batches_golden_valid"),
        "pilot_anomaly_detected": (jload(ACC / "l3-pilot" / "pilot_result.json", {})
                                   or {}).get("anomaly_detected"),
        "l3_formal_skipped": skipped_l3,
    }, status="succeeded" if l3_ok else "failed",
        workload=sha(ROOT / "microbench" / "workloads.py"))
    if skipped_l3 or not l3_ok:
        contamination.append("L3 formal microbenchmark not fully executed")

    # ---------------- L4 e2e ----------------
    arm_records = []
    for path in sorted((ACC / "l4" / "arms").glob("*/arm_identity.json")):
        arm_records.append(jload(path, {}))
    runs = {}
    for rec in arm_records:
        if rec.get("medians") and rec.get("workload_sha256"):
            runs[(rec.get("load"), rec.get("pair"), rec.get("variant"))] = rec
    failed_arms = [r for r in arm_records
                   if r.get("returncode") != 0 or not r.get("identity_ok")]
    for r in failed_arms:
        contamination.append("L4 failed arm %s (rc=%s identity_ok=%s)" % (
            r.get("arm_id"), r.get("returncode"), r.get("identity_ok")))

    loads = {}
    load_ids = ["E1", "E2", "E3", "E4"]
    for load in load_ids:
        a = [r for (l, p, v), r in runs.items() if l == load and v == "a"]
        ap = [r for (l, p, v), r in runs.items() if l == load and v == "ap"]
        if not a or not ap:
            continue
        wl_a = sorted({r["workload_sha256"] for r in a})
        wl_ap = sorted({r["workload_sha256"] for r in ap})
        if len(wl_a) != 1 or len(wl_ap) != 1 or wl_a[0] != wl_ap[0]:
            loads[load] = {"workload_mismatch": True,
                           "baseline_workload_sha256": wl_a,
                           "candidate_workload_sha256": wl_ap}
            continue
        metrics = [m for m in E2E_METRICS if m in a[0]["medians"]]
        loads[load] = {
            "baseline": {m: round(statistics.median([r["medians"][m] for r in a]), 6)
                         for m in metrics},
            "candidate": {m: round(statistics.median([r["medians"][m] for r in ap]), 6)
                          for m in metrics},
            "baseline_workload_sha256": wl_a[0],
            "candidate_workload_sha256": wl_ap[0],
            "pairs": len(a),
        }
    l4_ok = bool(len(loads) == 4 and all("baseline" in r for r in loads.values())
                 and not failed_arms)
    e2e = level(manifest, identity, "L4", {
        "loads": loads,
        "paired_deltas": jload(ACC / "l4" / "pair_deltas.json", {}),
        "aggregate": jload(ACC / "l4" / "aggregate.json", {}),
        "runs": len(runs),
        "failed_arms": [{"arm_id": r.get("arm_id"),
                         "returncode": r.get("returncode"),
                         "identity_ok": r.get("identity_ok")}
                        for r in failed_arms],
        "arm_identity": [{
            "arm_id": r.get("arm_id"), "variant": r.get("variant"),
            "pair_id": r.get("pair_id"), "run_id": r.get("run_id"),
            "candidate_source_env": r.get("candidate_source_env"),
            "loaded_scheduler_files": r.get("loaded_scheduler_files"),
            "loaded_scheduler_sha256s": r.get("loaded_scheduler_sha256s"),
            "expected_scheduler_sha256": r.get("expected_scheduler_sha256"),
            "engine_core_probes": r.get("engine_core_probes"),
            "model_identity": r.get("model_identity"),
            "workload_sha256": r.get("workload_sha256"),
            "identity_ok": r.get("identity_ok"),
        } for r in arm_records],
    }, status="succeeded" if l4_ok else "failed")

    evidence = {
        "candidate_identity_sha256": identity,
        "attempt": manifest.attempt,
        "reference_run": False,
        "base_commit_resolved": base_commit_resolved,
        "base_commit_provenance": base_commit_provenance,
        "build": build,
        "unit_tests": unit,
        "correctness": correctness,
        "microbenchmark": micro,
        "e2e": e2e,
    }
    clean = sanitize(evidence)
    reason = judge_with_reason(clean, manifest, policy)
    verdict = reason["verdict"]
    report = build_report(clean, manifest, policy)

    # ---------------- decision trace ----------------
    # P0-4.1: the L3 formal run was launched outside run_campaign.sh, so
    # its task exit marker was never written. Execution is proven by the
    # artifacts themselves (aggregate + 5 pair-delta files + raw samples
    # preserved); the marker state is kept alongside for honesty.
    l3_pair_files = sorted((ACC / "l3" / "pairs").glob("pair*-delta.json"))
    l3_artifacts_present = bool(l3_results) \
        and l3_agg.get("raw_samples_preserved") is True \
        and len(l3_pair_files) == 5
    l3_executed = marks["l3_formal"]["executed"] or l3_artifacts_present
    trace = {
        "campaign_id": "c4-07-noop-formal-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "candidate_identity_sha256": identity,
        "attempt": manifest.attempt,
        "base_commit_manifest": manifest.base_commit,
        "base_commit_resolved": base_commit_resolved,
        "base_commit_provenance": base_commit_provenance,
        "task_markers": marks,
        "stage_execution": {
            "L1_build_probe": {"executed": marks["l1_probe"]["executed"],
                               "pass": build_ok,
                               "identity": identity},
            "L1_upstream_46_tests": {"executed": marks["l1_tests"]["executed"],
                                     "pass": unit_ok, "identity": identity,
                                     "counts": counts},
            "L2_golden": {"executed": marks["l2_golden"]["executed"],
                          "pass": golden_ok, "identity": identity},
            "L2_model": {"executed": marks["l2_model"]["executed"],
                         "pass": model_ok, "identity": identity},
            "L3_formal": {"executed": l3_executed,
                          "marker_written": marks["l3_formal"]["executed"],
                          "execution_provenance": (
                              "task-exit marker" if marks["l3_formal"]["executed"]
                              else "aggregate + %d pair-delta artifacts; "
                                   "marker missing because the stage was "
                                   "launched outside run_campaign.sh"
                                   % len(l3_pair_files)),
                          "skipped": skipped_l3, "pass": l3_ok,
                          "identity": identity},
            "L4_e2e": {"executed": marks["l4_arms"]["executed"],
                       "pass": l4_ok, "identity": identity},
        },
        "consumed_evidence": reason["consumed_evidence"],
        "missing_evidence": reason["missing_evidence"],
        "skipped_stages": reason["skipped_stages"],
        "judge_reason": reason,
        "verdict": verdict,
        "contamination_or_missing": contamination,
    }
    # Evidence that the judge intentionally does not consume, with reasons.
    unconsumed = [
        {"artifact": "acceptance-runs/c4-07-noop/* (old campaign)",
         "reason": "historical, explicitly not overwritten/consumed"},
        {"artifact": "cache/source/scheduler-source.tar.gz",
         "reason": "old cached archive deliberately NOT used for L1"},
        {"artifact": "acceptance-runs/weekend-20261218/correctness/ref-1/2/3",
         "reason": "consumed indirectly via L2-Model compare reports"},
        {"artifact": "preflight.json",
         "reason": "informational machine state, not an acceptance level"},
        {"artifact": "l3-pilot/*",
         "reason": "anomaly gate only; not a formal L3 measurement"},
        {"artifact": "experiments/microbenchmark/campaigns/c4-07-noop-*",
         "reason": "old campaign L3, not consumed by this new campaign"},
    ]
    trace["unconsumed_evidence"] = unconsumed
    trace["frozen_sha256"] = sha(ACC / "frozen.json")

    # ---------------- files ----------------
    (ACC / "combined_evidence.json").write_text(
        json.dumps(clean, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (ACC / "verdict.json").write_text(
        json.dumps({"judge_verdict": verdict, "decision_reason": reason,
                    "report": report}, indent=2, allow_nan=False) + "\n",
        encoding="utf-8")
    (ACC / "decision_trace.json").write_text(
        json.dumps(trace, indent=2, allow_nan=False, default=str) + "\n",
        encoding="utf-8")

    # ---------------- REPORT.md ----------------
    L = ["# C4-07.5 P0-4 Formal noop Acceptance Report", ""]
    L.append("campaign: `acceptance-runs/c4-07-noop-formal-v1`")
    L.append("candidate identity: `%s` (attempt %d, noop workspace "
             "candidate-workspaces/noop/attempt-0003)" % (identity, manifest.attempt))
    L.append("generated: %s" % trace["generated_utc"])
    L.append("")
    L.append("## verdict")
    L.append("")
    L.append("**%s**" % verdict.upper())
    L.append("")
    L.append("- decision_stage: %s" % reason["decision_stage"])
    L.append("- reason_code: %s" % reason["reason_code"])
    L.append("- reason_detail: %s" % reason["reason_detail"])
    L.append("- consumed_evidence: %s" % ", ".join(reason["consumed_evidence"]))
    L.append("- missing_evidence: %s" % ", ".join(reason["missing_evidence"]))
    L.append("- skipped_stages: %s" % ", ".join(reason["skipped_stages"]))
    L.append("")
    L.append("The verdict above is the direct output of "
             "evaluation.acceptance_engine.judge_with_reason(); it was NOT "
             "forced to INCONCLUSIVE by hand.")
    L.append("")
    L.append("## Stage execution, candidate identity and evidence consumed")
    L.append("")
    for stage, info in trace["stage_execution"].items():
        L.append("- %s: executed=%s, pass=%s, candidate_identity=%s" % (
            stage, info["executed"], info["pass"],
            info["identity"][:16] + "..."))
    L.append("")
    L.append("Actual judge-consumed evidence stages: %s." %
             ", ".join(reason["consumed_evidence"]))
    L.append("")
    L.append("## base_commit provenance (P0-4.1)")
    L.append("")
    L.append("- manifest base_commit field: `%s` (recorded at workspace "
             "creation; the base worktree /tmp/micro-src is a git archive "
             "extraction without .git)" % manifest.base_commit)
    L.append("- resolved base_commit: `%s`" % base_commit_resolved)
    L.append("- provenance: %s" % base_commit_provenance)
    L.append("- the identity-bearing base_commit field was NOT rewritten: "
             "candidate identity `%s` binds all four evidence levels; an "
             "identity change would invalidate every recorded artifact. The "
             "resolved commit is carried as informational evidence only."
             % identity)
    L.append("")
    L.append("## Unconsumed evidence and why")
    L.append("")
    for item in unconsumed:
        L.append("- `%s`: %s" % (item["artifact"], item["reason"]))
    L.append("")
    L.append("## L3 per-scenario improvement (formal, 5 AB/BA pairs)")
    L.append("")
    if l3_results:
        for sc in SCENARIOS:
            r = l3_results.get(sc, {})
            L.append("- %s: %+.3f%% (pairs=%s, baseline median=%s ns, "
                     "candidate median=%s ns, pair values=%s)" % (
                         sc, r.get("improvement_pct", 0),
                         r.get("independent_pairs"),
                         r.get("baseline_median_ns"),
                         r.get("candidate_median_ns"),
                         r.get("pair_improvements")))
    else:
        L.append("- L3 formal results MISSING (see contamination below).")
    L.append("")
    L.append("## L4 per-load improvement (4 loads x 3 pairs x 2 arms)")
    L.append("")
    l4_agg = jload(ACC / "l4" / "aggregate.json", {}).get("per_load", {})
    if l4_agg:
        for load, rec in l4_agg.items():
            imp = rec.get("improvement_pct", {})
            L.append("- %s (%s): %s" % (
                load, rec.get("load_label"),
                ", ".join("%s %+.3f%%" % (m, v) for m, v in sorted(imp.items()))))
    else:
        L.append("- L4 aggregate MISSING (see contamination below).")
    L.append("")
    L.append("## Evidence gaps / contaminated samples")
    L.append("")
    if contamination:
        for item in contamination:
            L.append("- %s" % item)
    else:
        L.append("- none recorded")
    L.append("")
    # Anomaly analysis: a no-semantic noop must not show a huge gain.
    huge = []
    for sc, r in l3_results.items():
        if isinstance(r.get("improvement_pct"), (int, float)) \
                and r["improvement_pct"] > 20:
            huge.append("L3/%s %+.3f%%" % (sc, r["improvement_pct"]))
    for load, rec in (l4_agg or {}).items():
        for m, v in rec.get("improvement_pct", {}).items():
            if isinstance(v, (int, float)) and v > 20:
                huge.append("L4/%s/%s %+.3f%%" % (load, m, v))
    L.append("## Abnormally large gain analysis")
    L.append("")
    if huge:
        L.append("- Observed huge gains: %s" % ", ".join(huge))
        L.append("- A no-semantic noop candidate (one comment line) cannot "
                 "produce a real performance gain. These magnitudes are "
                 "treated as suspected contamination / measurement anomaly; "
                 "raw samples and arm identities are preserved for inspection. "
                 "The judge verdict is NOT overridden by this analysis.")
    else:
        L.append("- none: no >20%% improvement was observed on L3/L4, "
                 "consistent with a no-semantic noop candidate.")
    L.append("")
    L.append("## Interpretation")
    L.append("")
    L.append("Verdict `%s` at stage `%s` (reason `%s`)." % (
        verdict.upper(), reason["decision_stage"], reason["reason_code"]))
    if verdict.upper() == "INCONCLUSIVE" and reason["decision_stage"] == "correctness":
        L.append("This INCONCLUSIVE means acceptance could NOT be concluded "
                 "because correctness evidence is missing/invalid; it is not "
                 "a verified 'no gain' claim.")
    (ACC / "REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    # ---------------- SHA256SUMS ----------------
    lines = []
    for path in sorted(ACC.rglob("*")):
        if not path.is_file() or path.name == "SHA256SUMS":
            continue
        lines.append("%s  %s" % (sha(path), path.relative_to(ACC).as_posix()))
    (ACC / "SHA256SUMS").write_text("\n".join(lines) + "\n",
                                    encoding="utf-8", newline="\n")

    print("judge verdict:", verdict)
    print("decision_stage:", reason["decision_stage"],
          "reason_code:", reason["reason_code"])
    print("verdict.json / combined_evidence.json / decision_trace.json / "
          "REPORT.md / SHA256SUMS written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
