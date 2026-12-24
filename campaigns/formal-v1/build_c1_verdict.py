"""C4-08 C1 formal acceptance verdict, driven ONLY by the unified
AcceptanceEngine and real artifacts (no hardcoded verdict/reason/evidence).

Consumes real L1 logs/JUnit + build identity probe, L2 Golden 6x100 summary
and L2 Model 100-sample Ref1/Ref2/Ref3 comparisons, L3 standard microbenchmark
(explicitly downgraded to invalid because of the confirmed pair02 baseline-arm
stall), and L4 24-arm identity + 12 pair deltas + aggregate.

Writes verdict.json / combined_evidence.json / REPORT.md under
acceptance-runs/c4-08-patch001-l4/. The optimization verdict, decision_reason,
consumed_evidence, missing_evidence and skipped_stages are verbatim outputs of
evaluation.acceptance_engine.judge_with_reason(). `rollback_action` is a
clearly-labelled policy action derived from that verdict, NOT an engine
judgment.
"""
import hashlib
import json
import os
import re
import statistics
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path("/home/ycg/experiments/inference-optimization-agent")
os.chdir(str(ROOT))
sys.path.insert(0, str(ROOT))

from evaluation.acceptance_evidence import sanitize  # noqa: E402
from evaluation.acceptance_engine import judge_with_reason  # noqa: E402
from evaluation.acceptance_policy import AcceptancePolicy  # noqa: E402
from evaluation.acceptance_report import build_report  # noqa: E402
from evaluation.candidate_workspace import load_manifest, source_root_of  # noqa: E402

ACC = ROOT / "acceptance-runs" / "c4-08-patch001-l4"
C1 = ROOT / "acceptance-runs" / "c4-08-patch001"
L4 = ACC / "l4"
CAND = ROOT / "candidate-workspaces" / "scheduler-patch-001" / "attempt-0002"
STD_L3 = ROOT / "experiments" / "microbenchmark" / "campaigns" / \
    "c4-08-standard-20261222-151520"
SCENARIOS = ("S1", "S2", "S3", "S4", "S5", "S6")
LOADS = ("E1", "E2", "E3", "E4")
E2E_METRICS = ("output_throughput", "request_throughput", "p50_ttft_ms",
               "p95_ttft_ms", "p99_ttft_ms", "p50_tpot_ms", "p95_tpot_ms",
               "p99_tpot_ms", "p50_e2el_ms", "p95_e2el_ms", "p99_e2el_ms")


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


def direction_of(metric, policy):
    return "higher_better" if metric in policy.higher_better_metrics \
        else "lower_better"


def signed_improvement(metric, baseline, candidate, policy):
    """Signed improvement %: + means candidate better, - means worse."""
    if direction_of(metric, policy) == "higher_better":
        return (candidate - baseline) / baseline * 100.0
    return (baseline - candidate) / baseline * 100.0


def main():
    manifest, _record = load_manifest(CAND)
    identity = manifest.identity_sha256()
    policy = AcceptancePolicy.from_files(
        ROOT / "experiments" / "microbenchmark" / "calibration.json")
    contamination = []

    # ---------------- L1 build identity ----------------
    src_id = jload(C1 / "source_identity.json", {})
    arch_id = jload(C1 / "archive_identity.json", {})
    probe = src_id.get("probe") or {}
    build_checks = {
        "probe_vllm_available": bool(probe.get("vllm_available")),
        "probe_scheduler_sha256_match": (
            probe.get("scheduler_sha256") == manifest.resulting_source_sha256),
        "probe_source_root_match": (
            Path(probe.get("source_root") or "").resolve()
            == source_root_of(CAND).resolve()),
        "coordinator_sha256_match": (
            src_id.get("coordinator_sha256")
            == manifest.modified_files_sha256.get(
                "vllm/v1/core/kv_cache_coordinator.py")),
        "source_identity_manifest_match": (
            src_id.get("identity_sha256") == identity),
        "archive_pax_comment_match": (
            arch_id.get("pax_comment") == manifest.base_commit),
        "archive_scheduler_sha256_match": (
            arch_id.get("scheduler_sha256") == manifest.resulting_source_sha256),
        "archive_coordinator_sha256_match": (
            arch_id.get("coordinator_sha256")
            == manifest.modified_files_sha256.get(
                "vllm/v1/core/kv_cache_coordinator.py")),
    }
    build_ok = bool(build_checks and all(build_checks.values()))
    if not build_ok:
        contamination.append("L1 build/source identity checks failed: %s" % [
            k for k, v in build_checks.items() if not v])
    build = level(manifest, identity, "L1", {
        "passed": build_ok,
        "identity_checks": build_checks,
        "workspace": src_id.get("workspace"),
        "loaded_scheduler_path": probe.get("scheduler_file"),
        "loaded_scheduler_sha256": probe.get("scheduler_sha256"),
        "expected_scheduler_sha256": manifest.resulting_source_sha256,
        "coordinator_file": src_id.get("coordinator_file"),
        "coordinator_sha256": src_id.get("coordinator_sha256"),
        "expected_coordinator_sha256": src_id.get(
            "coordinator_expected_sha256"),
        "scheduler_unchanged_note": src_id.get("scheduler_unchanged_note"),
        "fresh_source_archive": arch_id.get("archive"),
        "archive_sha256": arch_id.get("archive_sha256"),
        "archive_pax_comment": arch_id.get("pax_comment"),
    }, status="succeeded" if build_ok else "failed")

    # ---------------- L1 unit tests (upstream 46 + targeted 9) ----------------
    junit_paths = sorted((C1 / "l1").glob("*/artifacts/junit.xml"))
    junit_counts = {}
    junit_testcases = 0
    if junit_paths:
        root = ET.parse(junit_paths[-1]).getroot()
        suites = root.findall("testsuite") if root.tag == "testsuites" else [root]
        for suite in suites:
            for key in ("tests", "failures", "errors", "skipped"):
                junit_counts[key] = junit_counts.get(key, 0) \
                    + int(suite.attrib.get(key, "0"))
        junit_testcases = len(root.findall(".//testcase"))
    pytest_log = (C1 / "l1" / "ba5841c3c53646f993d461c5353ed840"
                  / "pytest.log")
    pytest_text = pytest_log.read_text(encoding="utf-8") \
        if pytest_log.is_file() else ""
    pytest_passed = [int(m) for m in
                     re.findall(r"(\d+)\s+passed", pytest_text)]
    pytest_failed = [int(m) for m in
                     re.findall(r"(\d+)\s+failed", pytest_text)]
    pytest_errors = [int(m) for m in
                     re.findall(r"(\d+)\s+error", pytest_text)]
    targeted_text = (C1 / "targeted-unittests.log").read_text(
        encoding="utf-8") if (C1 / "targeted-unittests.log").is_file() else ""
    ran_match = re.search(r"Ran\s+(\d+)\s+tests?", targeted_text)
    targeted_ok = bool(ran_match and re.search(r"^OK$", targeted_text,
                                               re.MULTILINE))
    counts = {
        "junit": junit_counts,
        "junit_testcases": junit_testcases,
        "pytest_passed": pytest_passed[-1] if pytest_passed else None,
        "pytest_failed": pytest_failed[-1] if pytest_failed else 0,
        "pytest_errors": pytest_errors[-1] if pytest_errors else 0,
        "targeted_ran": int(ran_match.group(1)) if ran_match else None,
        "targeted_ok": targeted_ok,
    }
    unit_ok = bool(
        junit_paths and junit_counts.get("tests") == pytest_passed[-1]
        and junit_counts.get("failures", 0) == 0
        and junit_counts.get("errors", 0) == 0
        and junit_testcases == junit_counts.get("tests")
        and not pytest_failed and not pytest_errors
        and counts["targeted_ran"] == 9 and targeted_ok)
    if not unit_ok:
        contamination.append("L1 unit test evidence incomplete/failed: %s"
                             % counts)
    unit = level(manifest, identity, "L1", {
        "passed": unit_ok,
        "suite": "upstream scheduler tests + C1 targeted tests",
        "counts": counts,
        "junit_xml": str(junit_paths[-1]) if junit_paths else None,
        "pytest_log": str(pytest_log),
        "targeted_log": str(C1 / "targeted-unittests.log"),
    }, status="succeeded" if unit_ok else "failed")

    # ---------------- L2 golden ----------------
    golden_sum = jload(C1 / "l2" / "summary-c1-golden.json", {})
    golden_results = golden_sum.get("results") or {}
    golden_cor = golden_sum.get("correctness") or {}
    valid_counts = {s: (golden_results.get(s, {}).get("stats") or {})
                    .get("valid_samples") for s in SCENARIOS}
    golden_invalid = {s: (golden_cor.get(s, {}).get("invalid_sample_ids"))
                      for s in SCENARIOS
                      if (golden_cor.get(s, {}).get("invalid_sample_ids")
                          or (golden_results.get(s, {}).get("stats") or {})
                          .get("invalid_sample_ids"))}
    golden_ref_match = {
        s: golden_cor.get(s, {}).get("reference_sha256")
        == golden_results.get(s, {}).get("output_sha256")
        for s in SCENARIOS}
    golden_ok = bool(
        len(golden_cor) == len(SCENARIOS)
        and len(golden_results) == len(SCENARIOS)
        and all(valid_counts.get(s) == 100 for s in SCENARIOS)
        and not golden_invalid
        and all(golden_ref_match.values()))
    if not golden_ok:
        contamination.append("L2 golden mismatch/invalid: %s" % golden_invalid)

    # ---------------- L2 model output ----------------
    cmp_formal = jload(ACC / "l2-model" / "compare_formal.json", {})
    cmp_reports = {}
    for n in (1, 2, 3):
        r = jload(ACC / "l2-model" / ("compare-ref%d-formal.json" % n), {})
        res = r.get("result") or {}
        cmp_reports["ref%d" % n] = {
            "passed": r.get("passed"),
            "computed_by": r.get("computed_by"),
            "samples": res.get("samples"),
            "token_mismatch_requests": res.get("token_mismatch_requests"),
            "max_matched_logprob_delta": res.get("max_matched_logprob_delta"),
            "failures": res.get("failures"),
            "token_differences": res.get("token_differences"),
            "error": r.get("error"),
        }
    compat = cmp_formal.get("identity_compatibility") or {}
    model_ok = bool(
        cmp_formal.get("all_passed") is True
        and cmp_formal.get("status") == "PASS"
        and compat.get("overall_compatible") is True
        and compat.get("recollect_required") is False
        and compat.get("collected_samples") == 100
        and all(v.get("passed") is True and v.get("samples") == 100
                and v.get("token_mismatch_requests") == 0
                and v.get("max_matched_logprob_delta") == 0.0
                and not v.get("error")
                for v in cmp_reports.values()))
    if not model_ok:
        contamination.append("L2 model-output correctness did not pass all 3 "
                             "refs; recollect_required=%s" %
                             compat.get("recollect_required"))
    correctness = level(manifest, identity, "L2", {
        "golden_passed": golden_ok,
        "model_output_passed": model_ok,
        "golden_samples_per_scenario": 100,
        "golden_valid_samples": valid_counts,
        "golden_invalid_samples": golden_invalid,
        "golden_reference_sha256_match": golden_ref_match,
        "model_samples": compat.get("collected_samples"),
        "model_compare_reports": cmp_reports,
        "model_identity_compatibility": compat,
        "model_compared_by": "correctness.run_correctness",
        "model_policy": cmp_formal.get("policy"),
    }, status="succeeded" if (golden_ok or model_ok) else "failed")

    # ---------------- L3 microbenchmark: contaminated -> explicit downgrade ----------------
    std_pairs = {
        "pair01": jload(STD_L3 / "pairs" / "pair01-delta.json", {}),
        "pair02": jload(STD_L3 / "pairs" / "pair02-delta.json", {}),
    }
    smoke_pairs = {
        p.name: jload(p, {})
        for p in sorted((C1 / "smoke-campaign" / "pairs")
                        .glob("pair*-delta.json"))}
    pair02_s1 = (std_pairs.get("pair02", {}).get("per_scenario", {})
                 .get("S1") or {})
    pair01_s1 = (std_pairs.get("pair01", {}).get("per_scenario", {})
                 .get("S1") or {})
    pair02_s2 = (std_pairs.get("pair02", {}).get("per_scenario", {})
                 .get("S2") or {})
    pair01_s2 = (std_pairs.get("pair01", {}).get("per_scenario", {})
                 .get("S2") or {})
    stall_confirmed = bool(
        pair02_s1.get("baseline_median_ns")
        and pair01_s1.get("baseline_median_ns")
        and pair02_s1["baseline_median_ns"] > pair01_s1["baseline_median_ns"] * 1.2
        and pair02_s2.get("baseline_median_ns")
        and pair01_s2.get("baseline_median_ns")
        and pair02_s2["baseline_median_ns"] > pair01_s2["baseline_median_ns"] * 1.2)
    contamination_note = (
        "c4-08-standard-20261222-151520 pair02 baseline-arm stall confirmed "
        "(S1 baseline %.1f ns vs pair01 %.1f ns; S2 baseline %.1f ns vs "
        "pair01 %.1f ns); 2-pair standard preset cannot serve as formal "
        "microbenchmark evidence; sign-mixed deltas not attributable to C1"
        % (pair02_s1.get("baseline_median_ns", 0),
           pair01_s1.get("baseline_median_ns", 0),
           pair02_s2.get("baseline_median_ns", 0),
           pair01_s2.get("baseline_median_ns", 0)))
    if stall_confirmed:
        contamination.append("L3 " + contamination_note)
    else:
        contamination.append("L3 standard 2-pair preset downgraded: "
                             + contamination_note)
    micro = level(manifest, identity, "L3", {
        "execution_status": "invalid",
        "preset": "standard",
        "pairs": len(std_pairs),
        "samples": 500,
        "results": {name: d.get("per_scenario", {})
                    for name, d in std_pairs.items()},
        "pair_deltas": std_pairs,
        "smoke_pair_deltas": smoke_pairs,
        "baseline_arm_stall_confirmed": stall_confirmed,
        "contaminated": True,
        "contamination_note": contamination_note,
        "downgraded": True,
        "downgrade_reason": (
            "Confirmed pair02 baseline-arm stall + non-formal standard "
            "preset (2 pairs); explicitly invalid so the engine handles "
            "missing/invalid microbenchmark by its real rules, not by hand"),
        "formal_microbenchmark_available": False,
        "recollect_required": True,
    }, status="invalid")

    # ---------------- L4 e2e (24 real arms + 12 pair deltas) ----------------
    arm_records = [jload(p, {}) for p in sorted(
        (L4 / "arms").glob("*/arm_identity.json"))]
    runs = {}
    for rec in arm_records:
        if rec.get("medians") and rec.get("workload_sha256"):
            runs[(rec.get("load"), rec.get("pair"), rec.get("variant"))] = rec
    failed_arms = [r for r in arm_records
                   if r.get("returncode") != 0 or not r.get("identity_ok")]
    for r in failed_arms:
        contamination.append("L4 failed arm %s (rc=%s identity_ok=%s)" % (
            r.get("arm_id"), r.get("returncode"), r.get("identity_ok")))
    pair_deltas = jload(L4 / "pair_deltas.json", {})
    agg = jload(L4 / "aggregate.json", {})

    loads = {}
    for load in LOADS:
        a = [r for (l, _p, v), r in runs.items() if l == load and v == "a"]
        ap = [r for (l, _p, v), r in runs.items() if l == load and v == "ap"]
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
            "baseline": {m: round(statistics.median(
                [r["medians"][m] for r in a]), 6) for m in metrics},
            "candidate": {m: round(statistics.median(
                [r["medians"][m] for r in ap]), 6) for m in metrics},
            "baseline_workload_sha256": wl_a[0],
            "candidate_workload_sha256": wl_ap[0],
            "pairs": len(a),
        }
    l4_ok = bool(len(loads) == len(LOADS)
                 and all("baseline" in r for r in loads.values())
                 and not failed_arms and len(arm_records) == 24
                 and len(pair_deltas) == 12)
    e2e = level(manifest, identity, "L4", {
        "loads": loads,
        "paired_deltas": pair_deltas,
        "aggregate": agg,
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
            "loaded_extra_module_sha256s": r.get(
                "loaded_extra_module_sha256s"),
            "expected_extra_module_sha256s": r.get(
                "expected_extra_module_sha256s"),
            "engine_core_probes": r.get("engine_core_probes"),
            "model_identity": r.get("model_identity"),
            "workload_sha256": r.get("workload_sha256"),
            "identity_ok": r.get("identity_ok"),
        } for r in arm_records],
    }, status="succeeded" if l4_ok else "failed")

    # ---------------- unified engine judgment ----------------
    evidence = {
        "candidate_identity_sha256": identity,
        "attempt": manifest.attempt,
        "reference_run": False,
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

    # ---------------- directional L4 metrics (P0-3 fix) ----------------
    # Sign convention: + = candidate IMPROVED, - = candidate REGRESSED,
    # with metric direction (higher_better vs lower_better) applied FIRST.
    metric_directions = {m: direction_of(m, policy) for m in E2E_METRICS}
    pairs_by_load = {}
    for pair_name, rec in sorted(pair_deltas.items()):
        label = pair_name.split("-")[0]
        pairs_by_load.setdefault(label, {})[pair_name] = \
            rec.get("per_metric_improvement_pct", {})

    def _extreme(values, mode):
        best = max(values, key=lambda x: x["pct"]) \
            if mode == "max" else min(values, key=lambda x: x["pct"])
        return best

    all_metric_points = []
    aggregate_points = []
    per_load = {}
    for load in LOADS:
        info = agg.get("per_load", {}).get(load, {})
        label = info.get("load_label")
        imp = info.get("improvement_pct", {})
        pair_values = pairs_by_load.get(label, {})
        points = [{"pct": float(v), "load": load, "pair": "aggregate",
                   "metric": m, "direction": metric_directions[m]}
                  for m, v in imp.items() if m in metric_directions]
        aggregate_points.extend(points)
        for pair_name, pm in pair_values.items():
            points.extend([{"pct": float(v), "load": load, "pair": pair_name,
                            "metric": m, "direction": metric_directions[m]}
                           for m, v in pm.items() if m in metric_directions])
        all_metric_points.extend(points)
        hard_points = [p for p in points
                       if p["metric"] in policy.hard_regression_metrics]
        best_imp = _extreme(points, "max") if points else None
        worst_reg = _extreme(points, "min") if points else None
        best_hard = _extreme(hard_points, "max") if hard_points else None
        worst_hard = _extreme(hard_points, "min") if hard_points else None
        per_load[load] = {
            "load_label": label,
            "pairs": info.get("pairs"),
            "all_metrics_signed_improvement_pct": {
                m: imp.get(m) for m in E2E_METRICS if m in imp},
            "metric_directions": metric_directions,
            "per_pair_signed_improvement_pct": pair_values,
            "best_improvement_pct": best_imp,
            "worst_regression_pct": worst_reg,
            "best_hard_improvement_pct": best_hard,
            "worst_hard_regression_pct": worst_hard,
        }
    global_best = _extreme(all_metric_points, "max") \
        if all_metric_points else None
    global_worst = _extreme(all_metric_points, "min") \
        if all_metric_points else None
    agg_best = _extreme(aggregate_points, "max") \
        if aggregate_points else None
    agg_worst = _extreme(aggregate_points, "min") \
        if aggregate_points else None
    directional = {
        "sign_convention": ("positive = candidate improvement, negative = "
                            "candidate regression, after applying metric "
                            "direction (higher_better / lower_better)"),
        "metric_directions": metric_directions,
        "best_improvement_pct": global_best,
        "worst_regression_pct": global_worst,
        "best_improvement_pct_aggregate_only": agg_best,
        "worst_regression_pct_aggregate_only": agg_worst,
        "per_pair_note": ("best_improvement_pct / worst_regression_pct scan "
                          "ALL 11 metrics across 4 aggregate rows AND 12 "
                          "individual pairs; per-pair extremes include "
                          "pair-level measurement noise, while the "
                          "aggregate_only extremes are load-level medians"),
        "policy_hard_regression_metrics": sorted(
            policy.hard_regression_metrics),
        "policy_min_e2e_gain_pct": policy.min_e2e_gain_pct,
        "best_hard_improvement_vs_threshold_pct": (
            round(global_best["pct"] - policy.min_e2e_gain_pct, 3)
            if global_best and global_best["metric"]
            in policy.hard_regression_metrics else None),
    }

    # ---------------- policy action (NOT an engine judgment) ----------------
    if verdict == "SUCCESS":
        action = "CANDIDATE_MERGE_ELIGIBLE"
        action_reason = ("Engine verdict SUCCESS met all acceptance gates; "
                         "merge remains a separate policy/human step.")
    else:
        action = "DO_NOT_MERGE_KEEP_BASELINE"
        action_reason = ("Engine verdict %s did not meet the acceptance "
                         "gates; keep the baseline and do not merge the "
                         "candidate." % verdict)
    rollback_action = {
        "action": action,
        "action_reason": action_reason,
        "derived_from_optimization_verdict": verdict,
        "is_engine_judgment": False,
        "policy_note": ("Policy-derived operational action, explicitly "
                        "distinct from AcceptanceEngine's optimization "
                        "verdict (decision_reason)."),
    }

    result = {
        "campaign": "c4-08-patch001",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "candidate_id": manifest.candidate_id,
        "candidate_identity_sha256": identity,
        "attempt": manifest.attempt,
        "patch_sha256": manifest.patch_sha256,
        "base_commit": manifest.base_commit,
        "optimization_verdict": verdict,
        "decision_reason": reason,
        "engine": "evaluation.acceptance_engine.judge_with_reason",
        "rollback_action": rollback_action,
        "report": report,
        "l1": {"build_identity_ok": build_ok,
               "build_identity_checks": build_checks,
               "upstream_tests": counts["junit"]["tests"],
               "upstream_passed": counts["pytest_passed"],
               "upstream_failures": counts["junit"].get("failures", 0),
               "upstream_errors": counts["junit"].get("errors", 0),
               "targeted_tests": counts["targeted_ran"],
               "targeted_ok": targeted_ok,
               "unit_tests_passed": unit_ok},
        "l2": {"golden_scenarios": len(SCENARIOS),
               "samples_per_scenario": 100,
               "golden_valid_samples": valid_counts,
               "golden_invalid_samples": golden_invalid,
               "golden_passed": golden_ok,
               "model_samples": compat.get("collected_samples"),
               "model_recollect_required": compat.get("recollect_required"),
               "model_compare_passed": model_ok,
               "model_comparisons": cmp_reports,
               "model_identity_compatibility": compat},
        "l3": {"preset": "standard",
               "pairs": len(std_pairs),
               "samples": 500,
               "execution_status": "invalid",
               "contaminated": True,
               "baseline_arm_stall_confirmed": stall_confirmed,
               "contamination_note": contamination_note,
               "downgrade_reason": micro["downgrade_reason"],
               "recollect_required": True},
        "l4": {"loads": len(loads),
               "pairs_per_load": 3,
               "total_arms": len(arm_records),
               "identity_ok_arms": sum(1 for d in arm_records
                                       if d.get("identity_ok")),
               "failed_arms": len(failed_arms),
               "per_load": per_load,
               "directional_metrics": directional},
        "policy_threshold_min_e2e_gain_pct": policy.min_e2e_gain_pct,
        "contaminated_samples": contamination,
    }
    (ACC / "combined_evidence.json").write_text(
        json.dumps(clean, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (ACC / "verdict.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    # ---------------- REPORT.md from engine result ----------------
    L = ["# C4-08 C1 (scheduler-patch-001) Formal Verdict", "",
         "campaign: `acceptance-runs/c4-08-patch001-l4`",
         "candidate identity: `%s` (attempt %d)" % (identity, manifest.attempt),
         "generated: %s" % result["generated_utc"], "",
         "## 优化判定 (AcceptanceEngine optimization verdict)", "",
         "**%s**" % verdict.upper(), "",
         "- decision_stage: `%s`" % reason["decision_stage"],
         "- reason_code: `%s`" % reason["reason_code"],
         "- reason_detail: %s" % reason["reason_detail"],
         "- engine: `%s` (result reproduced verbatim, never hand-forced)"
         % result["engine"], "",
         "## 回滚动作 (policy action, NOT an engine judgment)", "",
         "- **%s**: %s" % (action, action_reason),
         "- `is_engine_judgment`: false; this action is derived from the "
         "optimization verdict `%s` by deployment policy." % verdict, "",
         "## 证据消费 (engine-consumed evidence)", "",
         "- consumed_evidence: %s" % (", ".join(reason["consumed_evidence"])
                                      or "none"),
         "- missing_evidence: %s" % (", ".join(reason["missing_evidence"])
                                     or "none"),
         "- skipped_stages: %s" % (", ".join(reason["skipped_stages"])
                                   or "none"),
         "- engine report verdict: `%s`" % report.get("verdict"), "",
         "### Parsed stage evidence", "",
         "- L1 build identity: %s (checks: %s)" % (
             "pass" if build_ok else "fail",
             ", ".join("%s=%s" % (k, v) for k, v in build_checks.items())),
         "- L1 upstream tests: %s passed / %s failures / %s errors (JUnit "
         "tests=%s, testcase=%s); targeted: %s tests, ok=%s" % (
             counts["pytest_passed"], junit_counts.get("failures", 0),
             junit_counts.get("errors", 0), junit_counts.get("tests"),
             junit_testcases, counts["targeted_ran"], targeted_ok),
         "- L2 golden: 6 scenarios x 100 samples, valid=%s, invalid=%s, "
         "golden_passed=%s" % (
             ", ".join("%s:%s" % (k, v) for k, v in valid_counts.items()),
             len(golden_invalid), golden_ok),
         "- L2 model output: %s samples vs Ref1/Ref2/Ref3, all_passed=%s, "
         "recollect_required=%s, max_matched_logprob_delta=%s" % (
             compat.get("collected_samples"),
             cmp_formal.get("all_passed"), compat.get("recollect_required"),
             ", ".join("%s:%s" % (k, v.get("max_matched_logprob_delta"))
                       for k, v in cmp_reports.items())),
         "- L3 microbenchmark: `%s` (explicitly downgraded, not skipped by "
         "hand; formal recollect_required=true)" % micro["execution_status"],
         "- L4 e2e: %d/%d arms identity_ok, %d pairs, loads=%s" % (
             result["l4"]["identity_ok_arms"], len(arm_records),
             len(pair_deltas), ", ".join(LOADS)), "",
         "## 污染样本 (contaminated evidence)", ""]
    for item in contamination:
        L.append("- %s" % item)
    L += ["", "## L4 方向性指标 (signed improvement: + better / - worse)", "",
          "sign_convention: %s" % directional["sign_convention"],
          "metric_directions: higher_better=%s; lower_better=%s" % (
              ", ".join(sorted(policy.higher_better_metrics)),
              ", ".join(sorted(set(E2E_METRICS)
                               - policy.higher_better_metrics))), "",
          "- best_improvement_pct (all aggregates + 12 pairs): %+.3f%% "
          "(%s / %s / %s, direction=%s)" % (
              global_best["pct"], global_best["load"], global_best["pair"],
              global_best["metric"], global_best["direction"]),
          "- worst_regression_pct (all aggregates + 12 pairs): %+.3f%% "
          "(%s / %s / %s, direction=%s)" % (
              global_worst["pct"], global_worst["load"],
              global_worst["pair"], global_worst["metric"],
              global_worst["direction"]),
          "- best_improvement_pct_aggregate_only: %+.3f%% (%s / %s / %s)" % (
              agg_best["pct"], agg_best["load"], agg_best["pair"],
              agg_best["metric"]),
          "- worst_regression_pct_aggregate_only: %+.3f%% (%s / %s / %s)" % (
              agg_worst["pct"], agg_worst["load"], agg_worst["pair"],
              agg_worst["metric"]),
          "- %s" % directional["per_pair_note"],
          "- L3 invalid evidence stops the engine at stage `%s`; L4 results "
          "below are parsed from real artifacts and recorded in "
          "combined_evidence.json, but are `skipped_stages` for the engine "
          "judgment." % reason["decision_stage"], "",
          "### Per-load 11 signed metrics + per-pair values", ""]
    for load in LOADS:
        info = per_load[load]
        L.append("- %s (%s, %s pairs):" % (
            load, info["load_label"], info["pairs"]))
        L.append("  - 11 metrics: %s" % ", ".join(
            "%s %+.3f%%" % (m, info["all_metrics_signed_improvement_pct"][m])
            for m in E2E_METRICS
            if m in info["all_metrics_signed_improvement_pct"]))
        L.append("  - best_improvement_pct: %+.3f%% (%s / %s); "
                 "worst_regression_pct: %+.3f%% (%s / %s); "
                 "best_hard_improvement_pct: %+.3f%% (%s / %s)" % (
                     info["best_improvement_pct"]["pct"],
                     info["best_improvement_pct"]["pair"],
                     info["best_improvement_pct"]["metric"],
                     info["worst_regression_pct"]["pct"],
                     info["worst_regression_pct"]["pair"],
                     info["worst_regression_pct"]["metric"],
                     info["best_hard_improvement_pct"]["pct"],
                     info["best_hard_improvement_pct"]["pair"],
                     info["best_hard_improvement_pct"]["metric"]))
        for pair_name, pm in sorted(
                info["per_pair_signed_improvement_pct"].items()):
            L.append("  - %s: %s" % (
                pair_name, ", ".join("%s %+.3f%%" % (m, pm[m])
                                     for m in E2E_METRICS if m in pm)))
    L.append("")
    (ACC / "REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(json.dumps({
        "optimization_verdict": verdict,
        "decision_stage": reason["decision_stage"],
        "reason_code": reason["reason_code"],
        "consumed_evidence": reason["consumed_evidence"],
        "missing_evidence": reason["missing_evidence"],
        "skipped_stages": reason["skipped_stages"],
        "rollback_action": action,
        "identity_ok_arms": result["l4"]["identity_ok_arms"],
        "best_improvement_pct": global_best,
        "worst_regression_pct": global_worst,
        "best_improvement_pct_aggregate_only": agg_best,
        "worst_regression_pct_aggregate_only": agg_worst,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
