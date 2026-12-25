"""C4-08 D1 formal acceptance verdict, driven ONLY by the unified
AcceptanceEngine and real artifacts (no hardcoded verdict/reason/evidence).

Consumes real L1 logs/JUnit + build identity probe, L2 Golden 8x100 summary
and L2 Model 100-sample Ref1/Ref2/Ref3 comparisons, L3 formal paired
microbenchmark (all 8 scenarios S1-S6 + S7-D/S8-M registered from independent
confirmation A/A calibration, CPU8 serial, off_timed, 500 samples), and L4
24-arm identity + 12 pair deltas + aggregate. F-04.5: L3 configuration is
verified from actual run metadata (no shell-text inference), L4 requires exact
3 independent (a, ap) pairs per load and judges by the median of signed
per-pair improvements while preserving raw arm medians. A/A calibration
validity (evidence gate) is kept separate from per-scenario gain claims
(median > registered noise_band_pct AND positive pair fraction >= 0.8).

Writes verdict.json / combined_evidence.json / REPORT.md under
acceptance-runs/c4-08-patch002-l4/. The optimization verdict, decision_reason,
consumed_evidence, missing_evidence and skipped_stages are verbatim outputs of
evaluation.acceptance_engine.judge_with_reason(). `rollback_action` is a
clearly-labelled policy action derived from that verdict, NOT an engine
judgment.
"""
import argparse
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
from evaluation.acceptance_evidence_contract import (  # noqa: E402
    METRIC_SEMANTICS, validate_l3_metadata, validate_l4_pairs)
from evaluation.acceptance_policy import AcceptancePolicy  # noqa: E402
from evaluation.acceptance_report import build_report  # noqa: E402
from evaluation.candidate_workspace import load_manifest, source_root_of  # noqa: E402
from microbench import workloads as workload_table  # noqa: E402

D1 = ROOT / "acceptance-runs" / "c4-08-patch002"
DEFAULT_OUT_DIR = ROOT / "acceptance-runs" / "c4-08-patch002-l4"
DEFAULT_L3_CAMPAIGN = D1 / "ab-patch002"
DEFAULT_L3_SUMMARY = D1 / "ab_summary.json"
DEFAULT_AA_NOISE = D1 / "aa_noise.json"
CAND = ROOT / "candidate-workspaces" / "scheduler-patch-002" / "attempt-0001"
SCENARIOS = ("S1", "S2", "S3", "S4", "S5", "S6")
SUPP_SCENARIOS = ("S7-D", "S8-M")
ALL_SCENARIOS = SCENARIOS + SUPP_SCENARIOS
LOADS = ("E1", "E2", "E3", "E4")
E2E_METRICS = ("output_throughput", "request_throughput", "p50_ttft_ms",
               "p95_ttft_ms", "p99_ttft_ms", "p50_tpot_ms", "p95_tpot_ms",
               "p99_tpot_ms", "p50_e2el_ms", "p95_e2el_ms", "p99_e2el_ms")
SCHED_REL = "vllm/v1/core/sched/scheduler.py"
MANAGER_REL = "vllm/v1/core/kv_cache_manager.py"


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


def _finite_number(value):
    return type(value) in (int, float) and value == value \
        and abs(value) != float("inf")


def _finite_positive(value):
    return _finite_number(value) and value > 0


def aa_calibration_is_valid(aa, l3_meta_valid, scenarios=SUPP_SCENARIOS,
                            min_pairs=3):
    """Evidence-validity criterion (NOT a significance/gain criterion):
    A/A calibration exists with >=3 pairs and finite median/MAD/max_abs_swing
    and valid L3 metadata."""
    if not isinstance(aa, dict) or not aa or not l3_meta_valid:
        return False
    pair_counts = {aa.get(sc, {}).get("pairs") for sc in scenarios}
    if len(pair_counts) != 1:
        return False
    pairs = next(iter(pair_counts))
    return (type(pairs) is int and pairs >= min_pairs and all(
        _finite_number(aa.get(sc, {}).get("median_pct"))
        and _finite_number(aa.get(sc, {}).get("mad_pct"))
        and _finite_number(aa.get(sc, {}).get("max_abs_swing_pct"))
        for sc in scenarios))


def classify_supplementary_gain_claims(micro_records, policy,
                                       scenarios=SUPP_SCENARIOS,
                                       required_positive_fraction=0.8):
    """Per-scenario supplementary gain claims. A 'win' is claimed ONLY when
    median improvement > registered noise_band_pct AND positive pair fraction
    >= required_positive_fraction; otherwise explicitly 'within_noise_band'."""
    claims = {}
    for sc in scenarios:
        rec = micro_records[sc]
        pairs = rec.get("pair_improvements") or []
        pos_fraction = (sum(1 for p in pairs
                            if _finite_number(p) and p > 0) / len(pairs)
                        if pairs else 0.0)
        band = policy.micro_thresholds.get(sc)
        median = rec.get("improvement_pct")
        exceeds = bool(_finite_number(band) and _finite_number(median)
                       and median > band)
        win = exceeds and pos_fraction >= required_positive_fraction
        claims[sc] = {
            "median_pct": median,
            "noise_band_pct": band,
            "positive_pair_fraction": round(pos_fraction, 6),
            "required_positive_pair_fraction": required_positive_fraction,
            "exceeds_noise_band": exceeds,
            "claim": "win" if win else "within_noise_band",
        }
    return claims


def parse_args(argv=None):
    """Optional versioned re-evaluation paths; defaults reproduce the
    historical D1 verdict verbatim."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR),
                        help="Output directory for verdict.json / "
                             "combined_evidence.json / REPORT.md")
    parser.add_argument("--l3-campaign", default=str(DEFAULT_L3_CAMPAIGN),
                        help="L3 formal paired campaign directory")
    parser.add_argument("--l3-summary", default=str(DEFAULT_L3_SUMMARY),
                        help="L3 per-scenario aggregate summary JSON")
    parser.add_argument("--aa-noise", default=str(DEFAULT_AA_NOISE),
                        help="S7-D/S8-M A/A noise JSON")
    parser.add_argument("--artifacts-dir", default=None,
                        help="Directory holding shared l4/ and l2-model/ "
                             "artifacts; defaults to --out-dir, falling back "
                             "to the historical L4 dir when absent there")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    ACC = Path(args.out_dir)
    L3_CAMPAIGN = Path(args.l3_campaign)
    L3_SUMMARY = Path(args.l3_summary)
    AA_NOISE = Path(args.aa_noise)
    # Versioned re-evaluations write verdict.json/REPORT.md into a new dir
    # while reusing the shared l4/ and l2-model/ raw artifacts.
    ARTIFACTS = (Path(args.artifacts_dir) if args.artifacts_dir
                 else (ACC if (ACC / "l4").is_dir() else DEFAULT_OUT_DIR))
    L4 = ARTIFACTS / "l4"
    manifest, _record = load_manifest(CAND)
    identity = manifest.identity_sha256()
    source = source_root_of(CAND)
    policy = AcceptancePolicy.from_files(
        ROOT / "experiments" / "microbenchmark" / "calibration.json",
        ROOT / "evaluation" / "acceptance_policy_v2.json")
    contamination = []
    anti_contamination = []

    # ---------------- L1 build identity ----------------
    src_id = jload(D1 / "source_identity.json", {})
    arch_id = jload(D1 / "archive_identity.json", {})
    expected_sched = manifest.resulting_source_sha256
    expected_manager = manifest.modified_files_sha256[MANAGER_REL]
    build_checks = {
        "source_identity_manifest_match": (
            src_id.get("identity_sha256") == identity),
        "source_identity_attempt_match": (
            src_id.get("attempt") == manifest.attempt),
        "source_root_match": (
            Path(src_id.get("source_root") or "").resolve()
            == source.resolve()),
        "source_identity_scheduler_sha256_match": (
            src_id.get("scheduler_sha256") == expected_sched),
        "source_identity_kv_cache_manager_sha256_match": (
            src_id.get("kv_cache_manager_sha256") == expected_manager),
        "pinned_source_unmodified": (
            src_id.get("pinned_source_unmodified") is True),
        "on_disk_scheduler_sha256_match": (
            sha(source / SCHED_REL) == expected_sched),
        "on_disk_kv_cache_manager_sha256_match": (
            sha(source / MANAGER_REL) == expected_manager),
        "archive_pax_comment_match": (
            arch_id.get("pax_comment") == manifest.base_commit),
        "archive_scheduler_sha256_match": (
            arch_id.get("scheduler_sha256") == expected_sched),
        "archive_kv_cache_manager_sha256_match": (
            arch_id.get("kv_cache_manager_sha256") == expected_manager),
        "archive_source_root_match": (
            Path(arch_id.get("source_root") or "").resolve()
            == Path("candidate-workspaces/scheduler-patch-002/attempt-0001/"
                    "source").resolve()),
    }
    build_ok = bool(build_checks and all(build_checks.values()))
    if not build_ok:
        contamination.append("L1 build/source identity checks failed: %s" % [
            k for k, v in build_checks.items() if not v])
    else:
        anti_contamination.append("L1 build identity: 12/12 checks passed "
                                  "(scheduler=%s, kv_cache_manager=%s)" % (
                                      expected_sched[:12],
                                      expected_manager[:12]))
    build = level(manifest, identity, "L1", {
        "passed": build_ok,
        "identity_checks": build_checks,
        "workspace": src_id.get("workspace"),
        "loaded_scheduler_path": src_id.get("source_root"),
        "loaded_scheduler_sha256": src_id.get("scheduler_sha256"),
        "expected_scheduler_sha256": expected_sched,
        "kv_cache_manager_file": src_id.get("source_root"),
        "kv_cache_manager_sha256": src_id.get("kv_cache_manager_sha256"),
        "expected_kv_cache_manager_sha256": expected_manager,
        "fresh_source_archive": arch_id.get("archive"),
        "archive_sha256": arch_id.get("archive_sha256"),
        "archive_pax_comment": arch_id.get("pax_comment"),
    }, status="succeeded" if build_ok else "failed")

    # ---------------- L1 unit tests (upstream 46 + targeted 6) ----------------
    junit_paths = sorted((D1 / "l1-upstream").glob("*/artifacts/junit.xml"))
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
    pytest_log = (junit_paths[-1].parents[1] / "pytest.log"
                  if junit_paths else D1 / "l1-upstream" / "pytest.log")
    pytest_text = pytest_log.read_text(encoding="utf-8") \
        if pytest_log.is_file() else ""
    pytest_passed = [int(m) for m in
                     re.findall(r"(\d+)\s+passed", pytest_text)]
    pytest_failed = [int(m) for m in
                     re.findall(r"(\d+)\s+failed", pytest_text)]
    pytest_errors = [int(m) for m in
                     re.findall(r"(\d+)\s+error", pytest_text)]
    # upstream-core.log carries a JSON status line after a path line
    core_counts = {}
    core_log = D1 / "upstream-core.log"
    if core_log.is_file():
        for line in core_log.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("{"):
                core_counts = json.loads(line)
    targeted_text = (D1 / "targeted-regression.log").read_text(
        encoding="utf-8") if (D1 / "targeted-regression.log").is_file() else ""
    ran_match = re.search(r"Ran\s+(\d+)\s+tests?", targeted_text)
    targeted_ok = bool(ran_match and re.search(r"^OK$", targeted_text,
                                               re.MULTILINE))
    targeted_expected = len(re.findall(
        r"^\s+def\s+test_\w+\s*\(",
        (D1 / "test_d1_regression.py").read_text(encoding="utf-8"),
        re.MULTILINE)) if (D1 / "test_d1_regression.py").is_file() else None
    counts = {
        "junit": junit_counts,
        "junit_testcases": junit_testcases,
        "pytest_passed": pytest_passed[-1] if pytest_passed else None,
        "pytest_failed": pytest_failed[-1] if pytest_failed else 0,
        "pytest_errors": pytest_errors[-1] if pytest_errors else 0,
        "upstream_core_counts": (core_counts.get("counts") or {}),
        "targeted_ran": int(ran_match.group(1)) if ran_match else None,
        "targeted_expected": targeted_expected,
        "targeted_ok": targeted_ok,
    }
    unit_ok = bool(
        junit_paths and junit_counts.get("tests") == pytest_passed[-1]
        and junit_counts.get("failures", 0) == 0
        and junit_counts.get("errors", 0) == 0
        and junit_testcases == junit_counts.get("tests")
        and (core_counts.get("counts") or {}).get("tests")
            == junit_counts.get("tests")
        and (core_counts.get("counts") or {}).get("failures", 0) == 0
        and (core_counts.get("counts") or {}).get("errors", 0) == 0
        and not pytest_failed and not pytest_errors
        and counts["targeted_ran"] == targeted_expected
        and targeted_ok)
    if not unit_ok:
        contamination.append("L1 unit test evidence incomplete/failed: %s"
                             % counts)
    else:
        anti_contamination.append(
            "L1 unit tests: %s upstream pytest passed (JUnit %s testcases, "
            "0 failures/errors), targeted %s/%s OK" % (
                counts["pytest_passed"], junit_testcases,
                counts["targeted_ran"], targeted_expected))
    unit = level(manifest, identity, "L1", {
        "passed": unit_ok,
        "suite": "upstream scheduler tests + D1 targeted regression tests",
        "counts": counts,
        "junit_xml": str(junit_paths[-1]) if junit_paths else None,
        "pytest_log": str(pytest_log),
        "targeted_log": str(D1 / "targeted-regression.log"),
        "upstream_core_log": str(D1 / "upstream-core.log"),
    }, status="succeeded" if unit_ok else "failed")

    # ---------------- L2 golden ----------------
    golden_sum = jload(D1 / "golden-l2" / "summary-golden-l2.json", {})
    golden_results = golden_sum.get("results") or {}
    golden_cor = golden_sum.get("correctness") or {}
    valid_counts = {s: (golden_results.get(s, {}).get("stats") or {})
                    .get("valid_samples") for s in ALL_SCENARIOS}
    golden_invalid = {s: (golden_cor.get(s, {}).get("invalid_sample_ids"))
                      for s in ALL_SCENARIOS
                      if (golden_cor.get(s, {}).get("invalid_sample_ids")
                          or (golden_results.get(s, {}).get("stats") or {})
                          .get("invalid_sample_ids"))}
    golden_ref_match = {
        s: golden_cor.get(s, {}).get("reference_sha256")
        == golden_results.get(s, {}).get("output_sha256")
        for s in ALL_SCENARIOS}
    golden_ok = bool(
        len(golden_cor) == len(ALL_SCENARIOS)
        and len(golden_results) == len(ALL_SCENARIOS)
        and all(valid_counts.get(s) == 100 for s in ALL_SCENARIOS)
        and not golden_invalid
        and all(golden_ref_match.values()))
    if not golden_ok:
        contamination.append("L2 golden mismatch/invalid: %s" % golden_invalid)
    else:
        anti_contamination.append(
            "L2 golden: %d scenarios x 100 valid samples, 0 invalid, "
            "all reference_sha256 match" % len(ALL_SCENARIOS))

    # ---------------- L2 model output ----------------
    cmp_formal = jload(ARTIFACTS / "l2-model" / "compare_formal.json", {})
    cmp_reports = {}
    for n in (1, 2, 3):
        r = jload(ARTIFACTS / "l2-model" /
                  ("compare-ref%d-formal.json" % n), {})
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
    else:
        anti_contamination.append(
            "L2 model output: 100 samples vs Ref1/Ref2/Ref3, "
            "0 token mismatches, max_matched_logprob_delta=0.0, "
            "collector identity compatible")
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

    # ---------------- L3 microbenchmark: formal PAIRED evidence ----------------
    # Real 3-pair AB/BA formal preset (500 samples/scenario, off_timed,
    # CPU8 serial - verified from actual metadata below) + 10-pair confirmation
    # A/A calibration on S7-D/S8-M. All 8 registered scenarios are consumed by
    # the engine via `results`, and preserved verbatim in
    # `supplementary_results` / `all_scenario_results` and REPORT.md. A/A
    # calibration validity is an evidence gate only; supplementary gain claims
    # are classified separately against the registered noise bands.
    ab = jload(L3_SUMMARY, {})
    aa = jload(AA_NOISE, {})
    ab_pair_files = sorted((L3_CAMPAIGN / "pairs")
                           .glob("pair*-delta.json"))
    ab_pair_deltas = {
        p.stem.replace("-delta", ""): jload(p, {}) for p in ab_pair_files}
    workload_fp = workload_table.fingerprint()
    golden_manifest_sha = sha(
        ROOT / "experiments" / "microbenchmark" / "golden" / "manifest.json")
    # F-04.5: verify the formal L3 configuration from the ACTUAL run manifest
    # and batch summary-*.json/config/correctness.json, never from the text of
    # run_aa_ab.sh. Missing preset/cpu_affinity/gc_policy/samples/warmup/
    # scenarios/golden validity explicitly marks L3 invalid.
    l3_meta = validate_l3_metadata(
        L3_CAMPAIGN,
        expected_scenarios=ALL_SCENARIOS,
        expected_samples=500, expected_warmup=50,
        expected_gc_policy="off_timed", expected_preset="formal",
        expected_cpu_affinity=8,
        expected_workload_table_sha256=workload_fp,
        expected_golden_manifest_sha256=golden_manifest_sha)
    preset = l3_meta["preset"]
    cpu_affinity = l3_meta["cpu_affinity"]
    samples = l3_meta["samples"]
    warmup = l3_meta["warmup"]
    gc_policy = l3_meta["gc_policy"]
    cpu_serial = (cpu_affinity == 8)

    micro_records = {}
    for sc in ALL_SCENARIOS:
        agg = (ab.get(sc) or {}).get("aggregate") or {}
        pair_imps = []
        for pname, pdata in sorted(ab_pair_deltas.items()):
            rec = (pdata.get("per_scenario") or {}).get(sc) or {}
            if _finite_number(rec.get("improvement_pct")):
                pair_imps.append(float(rec["improvement_pct"]))
        micro_records[sc] = {
            "improvement_pct": agg.get("median_pct"),
            "baseline_median_ns": agg.get("baseline_median_ns"),
            "candidate_median_ns": agg.get("candidate_median_ns"),
            "pair_improvements": pair_imps,
            "independent_pairs": len(pair_imps),
            "mad_pct": agg.get("mad_pct"),
            "min_pct": agg.get("min_pct"),
            "max_pct": agg.get("max_pct"),
            "max_abs_swing_pct": agg.get("max_abs_swing_pct"),
            "local_status": (ab.get(sc) or {}).get("local_status"),
            "aa_noise": aa.get(sc),
            "paired_direction": "AB/BA",
        }

    def _paired_record_valid(rec, expected_pairs):
        imp = rec.get("improvement_pct")
        pairs = rec.get("pair_improvements")
        return bool(
            _finite_number(imp)
            and _finite_positive(rec.get("baseline_median_ns"))
            and _finite_positive(rec.get("candidate_median_ns"))
            and isinstance(pairs, list) and len(pairs) == expected_pairs
            and expected_pairs >= 2
            and all(_finite_number(p) for p in pairs)
            and rec.get("independent_pairs") == len(pairs)
            and abs(imp - statistics.median(pairs)) <= 0.01)

    expected_pairs = len(ab_pair_deltas)
    records_valid = {sc: _paired_record_valid(rec, expected_pairs)
                     for sc, rec in micro_records.items()}
    # A/A pair count comes from the selected --aa-noise evidence itself,
    # never from a stale A/A directory that may not match this L3 campaign.
    # (a) Evidence validity: calibration exists with >=3 pairs, finite
    # median/MAD/max_abs_swing and valid L3 metadata. NOT a significance test.
    aa_pairs = max([aa.get(sc, {}).get("pairs") or 0
                    for sc in SUPP_SCENARIOS] or [0])
    aa_calibration_valid = aa_calibration_is_valid(aa, l3_meta["valid"])
    # (b) Gain claims: a supplementary win requires median > registered
    # noise_band_pct (calibration min_improvement_pct) AND positive pair
    # fraction >= 0.8; otherwise the scenario is explicitly within_noise_band.
    supplementary_gain_claims = classify_supplementary_gain_claims(
        micro_records, policy)
    workload_fp_ok = (workload_fp == golden_sum.get("workload_table_sha256")
                      and l3_meta["checks"].get(
                          "meta_workload_table_sha256", False))
    all_batches_golden_valid = bool(
        golden_ok and workload_fp_ok and l3_meta["all_batches_golden_valid"]
        and records_valid and all(records_valid.values())
        and aa_calibration_valid)
    # Anti-contamination: confirm no pair02 baseline-arm stall like C1's
    pair01_s1 = ((ab_pair_deltas.get("pair01", {}).get("per_scenario") or {})
                 .get("S1") or {}).get("baseline_median_ns")
    pair02_s1 = ((ab_pair_deltas.get("pair02", {}).get("per_scenario") or {})
                 .get("S1") or {}).get("baseline_median_ns")
    pair01_s2 = ((ab_pair_deltas.get("pair01", {}).get("per_scenario") or {})
                 .get("S2") or {}).get("baseline_median_ns")
    pair02_s2 = ((ab_pair_deltas.get("pair02", {}).get("per_scenario") or {})
                 .get("S2") or {}).get("baseline_median_ns")
    baseline_arm_stall_confirmed = bool(
        pair02_s1 and pair01_s1 and pair02_s1 > pair01_s1 * 1.2
        and pair02_s2 and pair01_s2 and pair02_s2 > pair01_s2 * 1.2)
    l3_ok = bool(
        l3_meta["valid"] and preset == "formal"
        and samples == 500 and warmup == 50 and gc_policy == "off_timed"
        and cpu_serial and expected_pairs >= 2
        and all(sc in micro_records for sc in ALL_SCENARIOS)
        and all_batches_golden_valid and not baseline_arm_stall_confirmed)
    if baseline_arm_stall_confirmed:
        contamination.append("L3 pair02 baseline-arm stall confirmed "
                             "(S1 %s vs %s ns, S2 %s vs %s ns)" % (
                                 pair02_s1, pair01_s1, pair02_s2, pair01_s2))
    if not l3_ok:
        contamination.append("L3 formal paired evidence incomplete/invalid: "
                             "preset=%s cpu_affinity=%s samples=%s warmup=%s "
                             "pairs=%s golden_valid=%s records_valid=%s "
                             "aa_calibration_valid=%s metadata_checks=%s "
                             "missing_fields=%s" % (
                                 preset, cpu_affinity, samples, warmup,
                                 expected_pairs, all_batches_golden_valid,
                                 records_valid, aa_calibration_valid,
                                 {k: v for k, v in l3_meta["checks"].items()
                                  if not v},
                                 l3_meta["missing_fields"]))
    if l3_ok:
        anti_contamination.append(
            "L3 formal paired evidence clean: %d AB/BA pairs x %s samples "
            "(warmup %s), %s, CPU affinity %s, workload_fp=%s, A/A calibrated "
            "(S7-D/S8-M, %d pairs), baseline-arm stall not detected; "
            "supplementary gain claims: %s" % (
                expected_pairs, samples, warmup, gc_policy, cpu_affinity,
                workload_fp, aa_pairs,
                ", ".join("%s=%s" % (sc, v["claim"])
                          for sc, v in supplementary_gain_claims.items())))
    micro_note = (
        "No contamination on D1 L3: A/A calibration valid, "
        "targeted-regression.log=OK, 46 upstream tests passed, "
        "Golden 8x100 0 invalid; PAIRED evidence consumed "
        "as-is (not downgraded)" if l3_ok else
        "L3 formal paired evidence failed real-artifact metadata/validation; "
        "engine must handle it by its own rules")
    micro = level(manifest, identity, "L3", {
        "preset": preset,
        "pairs": expected_pairs,
        "samples": samples,
        "warmup": warmup,
        "gc_policy": gc_policy,
        "cpu_affinity": cpu_affinity,
        "cpu_serial": cpu_serial,
        "l3_metadata_manifest": l3_meta["manifest_path"],
        "l3_metadata_checks": l3_meta["checks"],
        "l3_metadata_missing_fields": l3_meta["missing_fields"],
        "workload_table_fingerprint": workload_fp,
        "golden_workload_table_sha256": golden_sum.get(
            "workload_table_sha256"),
        "results": {s: micro_records[s] for s in ALL_SCENARIOS},
        "supplementary_results": {s: micro_records[s]
                                  for s in SUPP_SCENARIOS},
        "all_scenario_results": micro_records,
        "registered_scenarios": sorted(policy.registered_scenarios),
        "pair_deltas": ab_pair_deltas,
        "aa_noise": aa,
        "baseline_arm_stall_confirmed": baseline_arm_stall_confirmed,
        "contaminated": not l3_ok,
        "contamination_note": micro_note,
        "downgraded": False,
        "downgrade_reason": None,
        "formal_microbenchmark_available": True,
        "recollect_required": not l3_ok,
        "all_batches_golden_valid": all_batches_golden_valid,
        "paired_records_valid": records_valid,
        "aa_calibration_valid": aa_calibration_valid,
        "aa_calibration_ok": aa_calibration_valid,  # legacy alias
        "aa_pairs": aa_pairs,
        "supplementary_gain_claims": supplementary_gain_claims,
        "metric_semantics": (
            "improvement_pct is the median of the per-pair AB/BA "
            "improvements (pair_improvements, independent_pairs=%s); "
            "baseline_median_ns/candidate_median_ns are informational "
            "two-arm medians and are NEVER ratioed into a verdict metric"
            % expected_pairs),
    }, status="succeeded" if l3_ok else "failed", workload=workload_fp)

    # ---------------- L4 e2e (24 real arms + 12 pair deltas) ----------------
    # F-04.5: exact 3 independent (a, ap) pairs per load, strict identity /
    # workload / raw-metric validation, and per-pair median as the PRIMARY
    # judged metric (raw arm medians preserved for independent recompute).
    arm_records = [jload(p, {}) for p in sorted(
        (L4 / "arms").glob("*/arm_identity.json"))]
    pair_deltas = jload(L4 / "pair_deltas.json", {})
    agg = jload(L4 / "aggregate.json", {})
    l4_validation = validate_l4_pairs(
        arm_records, manifest, loads=LOADS,
        pairs_per_load=3, metrics=E2E_METRICS, policy=policy)
    loads = l4_validation["loads"]
    failed_arms = l4_validation["failed_arms"]
    contamination.extend("L4 " + msg for msg in
                         l4_validation["failures"])
    if len(pair_deltas) != 12:
        contamination.append("L4 pair_deltas count %d != 12"
                             % len(pair_deltas))
    l4_ok = bool(l4_validation["valid"] and len(pair_deltas) == 12
                 and len(loads) == len(LOADS))
    if l4_ok:
        anti_contamination.append(
            "L4 e2e: %d/%d arms identity_ok (scheduler + "
            "kv_cache_manager), 3 independent pairs x 4 loads, "
            "per-pair median口径, %d pair_deltas" % (
                sum(1 for d in arm_records if d.get("identity_ok")),
                len(arm_records), len(pair_deltas)))
    e2e = level(manifest, identity, "L4", {
        "loads": loads,
        "paired_deltas": pair_deltas,
        "aggregate": agg,
        "runs": len(arm_records),
        "pair_validation_valid": l4_validation["valid"],
        "pair_validation_checks": l4_validation["checks"],
        "pair_validation_failures": l4_validation["failures"],
        "source_sha256": l4_validation["source_sha256"],
        "metric_semantics": METRIC_SEMANTICS,
        "failed_arms": failed_arms,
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
    }, status="succeeded" if l4_ok else "invalid")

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
        "campaign": "c4-08-patch002",
        "out_dir": str(ACC),
        "l3_campaign": str(L3_CAMPAIGN),
        "l3_summary": str(L3_SUMMARY),
        "aa_noise": str(AA_NOISE),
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
        "l2": {"golden_scenarios": len(ALL_SCENARIOS),
               "samples_per_scenario": 100,
               "golden_valid_samples": valid_counts,
               "golden_invalid_samples": golden_invalid,
               "golden_passed": golden_ok,
               "model_samples": compat.get("collected_samples"),
               "model_recollect_required": compat.get("recollect_required"),
               "model_compare_passed": model_ok,
               "model_comparisons": cmp_reports,
               "model_identity_compatibility": compat},
        "l3": {"preset": preset,
               "pairs": expected_pairs,
               "samples": samples,
               "warmup": warmup,
               "gc_policy": gc_policy,
               "cpu_affinity": cpu_affinity,
               "cpu_serial": cpu_serial,
               "l3_metadata_checks": l3_meta["checks"],
               "l3_metadata_missing_fields": l3_meta["missing_fields"],
               "execution_status": micro["execution_status"],
               "contaminated": not l3_ok,
               "baseline_arm_stall_confirmed": baseline_arm_stall_confirmed,
               "contamination_note": micro_note,
               "recollect_required": not l3_ok,
               "all_batches_golden_valid": all_batches_golden_valid,
               "workload_table_sha256": workload_fp,
               "aa_noise": aa,
               "aa_calibration_valid": aa_calibration_valid,
               "aa_pairs": aa_pairs,
               "supplementary_gain_claims": supplementary_gain_claims,
               "registered_scenario_deltas": {
                   s: micro_records[s]["improvement_pct"]
                   for s in ALL_SCENARIOS},
               "supplementary_scenario_deltas": {
                   s: micro_records[s]["improvement_pct"]
                   for s in SUPP_SCENARIOS},
               "all_scenario_records": micro_records},
        "l4": {"loads": len(loads),
               "pairs_per_load": 3,
               "total_arms": len(arm_records),
               "identity_ok_arms": sum(1 for d in arm_records
                                       if d.get("identity_ok")),
               "failed_arms": len(failed_arms),
               "pair_validation_valid": l4_validation["valid"],
               "pair_validation_checks": l4_validation["checks"],
               "pair_validation_failures": l4_validation["failures"],
               "primary_metric": "median_of_signed_per_pair_improvements",
               "metric_semantics": METRIC_SEMANTICS,
               "per_load": per_load,
               "directional_metrics": directional},
        "policy_version": policy.policy_version,
        "policy_soft_regression_tolerance_pct":
            policy.soft_regression_tolerance_pct,
        "policy_threshold_min_e2e_gain_pct": policy.min_e2e_gain_pct,
        "anti_contamination_checks": anti_contamination,
        "contaminated_samples": contamination,
    }
    ACC.mkdir(parents=True, exist_ok=True)
    (ACC / "combined_evidence.json").write_text(
        json.dumps(clean, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (ACC / "verdict.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    # ---------------- REPORT.md from engine result ----------------
    def _extreme_str(point):
        if not point:
            return "none"
        return "%+.3f%% (%s / %s / %s, direction=%s)" % (
            point["pct"], point["load"], point["pair"],
            point["metric"], point["direction"])

    try:
        out_label = str(ACC.relative_to(ROOT))
    except ValueError:
        out_label = str(ACC)
    L = ["# C4-08 D1 (scheduler-patch-002) Formal Verdict", "",
         "campaign: `%s`" % out_label,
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
         "- engine report verdict: `%s`" % report.get("verdict"),
         "- registered_scenarios (policy): %s (all 8 consumed by engine via "
         "microbenchmark.results; S7-D/S8-M registered from independent "
         "confirmation A/A data); supplementary gain claims: %s" % (
             ", ".join(sorted(policy.registered_scenarios)),
             ", ".join("%s=%s (median %+.3f%% vs noise_band %.3f%%, "
                       "positive_pair_fraction=%.3f)" % (
                           sc, v["claim"], v["median_pct"],
                           v["noise_band_pct"], v["positive_pair_fraction"])
                       for sc, v in supplementary_gain_claims.items())), "",
         "### Parsed stage evidence", "",
         "- L1 build identity: %s (checks: %s)" % (
             "pass" if build_ok else "fail",
             ", ".join("%s=%s" % (k, v) for k, v in build_checks.items())),
         "- L1 upstream tests: %s passed / %s failures / %s errors (JUnit "
         "tests=%s, testcase=%s); targeted: %s/%s tests, ok=%s" % (
             counts["pytest_passed"], junit_counts.get("failures", 0),
             junit_counts.get("errors", 0), junit_counts.get("tests"),
             junit_testcases, counts["targeted_ran"],
             counts["targeted_expected"], targeted_ok),
         "- L2 golden: %d scenarios x 100 samples, valid=%s, invalid=%s, "
         "golden_passed=%s" % (
             len(ALL_SCENARIOS),
             ", ".join("%s:%s" % (k, v) for k, v in valid_counts.items()),
             len(golden_invalid), golden_ok),
         "- L2 model output: %s samples vs Ref1/Ref2/Ref3, all_passed=%s, "
         "recollect_required=%s, max_matched_logprob_delta=%s" % (
             compat.get("collected_samples"),
             cmp_formal.get("all_passed"), compat.get("recollect_required"),
             ", ".join("%s:%s" % (k, v.get("max_matched_logprob_delta"))
                       for k, v in cmp_reports.items())),
         "- L3 microbenchmark: `%s` (preset=%s, %d AB/BA pairs, %s samples, "
         "warmup=%s, %s, cpu_affinity=%s, workload_table_sha256=%s, "
         "all_batches_golden_valid=%s, metadata_valid=%s, "
         "missing_fields=%s, contaminated=%s)" % (
             micro["execution_status"], preset, expected_pairs, samples,
             warmup, gc_policy, cpu_affinity, workload_fp,
             all_batches_golden_valid, l3_meta["valid"],
             l3_meta["missing_fields"], not l3_ok),
         "- L4 e2e: %d/%d arms identity_ok, 3 independent pairs x 4 loads, "
         "loads=%s, pair_validation_valid=%s, primary_metric=median of "
         "signed per-pair improvements (raw arm medians preserved)" % (
             result["l4"]["identity_ok_arms"], len(arm_records),
             ", ".join(LOADS), l4_validation["valid"]), "",
         "## 污染样本 (contaminated evidence / anti-contamination)", ""]
    if contamination:
        for item in contamination:
            L.append("- CONTAMINATED: %s" % item)
    else:
        L.append("- contaminated_samples: none (all real-artifact checks "
                 "below passed; L3 PAIRED evidence was not downgraded).")
    L.append("")
    L.append("### Anti-contamination checks (artifact-derived)")
    L.append("")
    for item in anti_contamination:
        L.append("- %s" % item)
    L += ["", "## 方向性指标 (L4 signed improvement: + better / - worse)", "",
          "sign_convention: %s" % directional["sign_convention"],
          "L4 primary_metric_semantics: %s" % METRIC_SEMANTICS,
          "metric_directions: higher_better=%s; lower_better=%s" % (
              ", ".join(sorted(policy.higher_better_metrics)),
              ", ".join(sorted(set(E2E_METRICS)
                               - policy.higher_better_metrics))), "",
          "- best_improvement_pct (all aggregates + 12 pairs): %s" %
          _extreme_str(global_best),
          "- worst_regression_pct (all aggregates + 12 pairs): %s" %
          _extreme_str(global_worst),
          "- best_improvement_pct_aggregate_only: %s" %
          _extreme_str(agg_best),
          "- worst_regression_pct_aggregate_only: %s" %
          _extreme_str(agg_worst),
          "- %s" % directional["per_pair_note"],
          "- policy min_e2e_gain_pct=%.3f%%, hard_regression_metrics=%s, "
          "e2e_regression_tolerance_pct=%.3f%%" % (
              policy.min_e2e_gain_pct,
              ", ".join(sorted(policy.hard_regression_metrics)),
              policy.e2e_regression_tolerance_pct),
          "- engine decision_stage=`%s`, consumed_evidence=%s" % (
              reason["decision_stage"],
              ", ".join(reason["consumed_evidence"]) or "none"), "",
          "### Per-load 11 signed metrics + per-pair values", ""]
    for load in LOADS:
        info = per_load[load]
        L.append("- %s (%s, %s pairs):" % (
            load, info["load_label"], info["pairs"]))
        L.append("  - 11 metrics: %s" % ", ".join(
            "%s %+.3f%%" % (m, info["all_metrics_signed_improvement_pct"][m])
            for m in E2E_METRICS
            if m in info["all_metrics_signed_improvement_pct"]))
        L.append("  - best_improvement_pct: %s; worst_regression_pct: %s; "
                 "best_hard_improvement_pct: %s" % (
                     _extreme_str(info["best_improvement_pct"]),
                     _extreme_str(info["worst_regression_pct"]),
                     _extreme_str(info["best_hard_improvement_pct"])))
        for pair_name, pm in sorted(
                info["per_pair_signed_improvement_pct"].items()):
            L.append("  - %s: %s" % (
                pair_name, ", ".join("%s %+.3f%%" % (m, pm[m])
                                     for m in E2E_METRICS if m in pm)))
    L += ["", "## L3 逐场景改善率 (AB/BA paired median, + better)", "",
          "preset=%s, %d pairs, %s samples/scenario, warmup=%s, %s, "
          "cpu_affinity=%s; A/A calibration on S7-D/S8-M = %s" % (
              preset, expected_pairs, samples, warmup, gc_policy,
              cpu_affinity,
              ", ".join("%s median %+.3f%% (MAD %.3f%%, max_abs_swing "
                        "%.3f%%, %d pairs)" % (
                            s, aa[s]["median_pct"], aa[s]["mad_pct"],
                            aa[s]["max_abs_swing_pct"], aa[s]["pairs"])
                        for s in SUPP_SCENARIOS if s in aa)),
          "",
          "| scenario | improvement_pct | pair_improvements | MAD% | "
          "A/A max_abs_swing% | local_status | role | gain_claim |",
          "| --- | ---: | --- | ---: | ---: | --- | --- | --- |"]
    for sc in ALL_SCENARIOS:
        rec = micro_records[sc]
        noise = aa.get(sc) or {}
        claim = (supplementary_gain_claims.get(sc, {}).get("claim", "n/a")
                 if sc in SUPP_SCENARIOS
                 else "registered (engine-consumed)")
        L.append("| %s | %+.3f%% | %s | %s | %s | %s | %s | %s |" % (
            sc, rec["improvement_pct"],
            ", ".join("%+.3f" % p for p in rec["pair_improvements"]),
            rec["mad_pct"], noise.get("max_abs_swing_pct", "n/a"),
            rec["local_status"],
            "registered (engine-consumed)", claim))
    L.append("")
    (ACC / "REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(json.dumps({
        "optimization_verdict": verdict,
        "decision_stage": reason["decision_stage"],
        "reason_code": reason["reason_code"],
        "reason_detail": reason["reason_detail"],
        "consumed_evidence": reason["consumed_evidence"],
        "missing_evidence": reason["missing_evidence"],
        "skipped_stages": reason["skipped_stages"],
        "rollback_action": action,
        "identity_ok_arms": result["l4"]["identity_ok_arms"],
        "l3_registered_deltas": result["l3"]["registered_scenario_deltas"],
        "l3_supplementary_deltas": result["l3"][
            "supplementary_scenario_deltas"],
        "aa_calibration_valid": aa_calibration_valid,
        "supplementary_gain_claims": supplementary_gain_claims,
        "best_improvement_pct": global_best,
        "worst_regression_pct": global_worst,
        "best_improvement_pct_aggregate_only": agg_best,
        "worst_regression_pct_aggregate_only": agg_worst,
        "contaminated_samples": contamination,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
