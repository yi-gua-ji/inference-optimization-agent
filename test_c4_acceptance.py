"""Commits C4-04 + C4-02.5: the 24 acceptance counter-example scenarios,
exercised locally with recorded evidence only (no GPU)."""
import json
import unittest

from evaluation.acceptance_evidence import level_record, sanitize
from evaluation.acceptance_engine import judge, status_triplet
from evaluation.acceptance_policy import AcceptancePolicy
from evaluation.acceptance_schema import CandidateManifest

POLICY = AcceptancePolicy(
    micro_thresholds={s: 3.5 for s in ("S1", "S2", "S3", "S4", "S5", "S6")},
    soft_metrics={"output_throughput", "p50_tpot_ms"},
    higher_better_metrics={"output_throughput"})
MANIFEST = CandidateManifest("cand-001", "base", "patch", "src", "env", 1)
IDENTITY = MANIFEST.identity_sha256()


def _level(level, payload, status="succeeded", attempt=1, identity=None):
    record = level_record(MANIFEST, level, payload,
                          execution_status=status,
                          workload_sha256="wl-1")
    if attempt != 1:
        record["attempt"] = attempt
    if identity:
        record["candidate_identity_sha256"] = identity
    return record


def _evidence(**levels):
    evidence = {"candidate_identity_sha256": IDENTITY, "attempt": 1}
    evidence.update(levels)
    return evidence


def _base():
    evidence = _evidence()
    evidence.update(BASE)
    return evidence


BASE = {
    "build": _level("L1", {"passed": True}),
    "unit_tests": _level("L1", {"passed": True}),
    "correctness": _level("L2", {"golden_passed": True,
                                 "model_output_passed": True}),
    "microbenchmark": _level("L3", {
        "preset": "formal",
        "results": {"S4": {"improvement_pct": 15.0, "median_ns": 700000}}}),
}
E2E_SUCCESS = _level("L4", {
    "baseline": {"output_throughput": 10.0, "p99_ttft_ms": 100.0,
                 "p99_e2el_ms": 200.0, "p50_tpot_ms": 5.0},
    "candidate": {"output_throughput": 10.6, "p99_ttft_ms": 94.0,
                  "p99_e2el_ms": 195.0, "p50_tpot_ms": 5.0},
    "baseline_workload_sha256": "wl-1", "candidate_workload_sha256": "wl-1"})


def _full(**overrides):
    evidence = _base()
    evidence["e2e"] = E2E_SUCCESS
    evidence.update(overrides)
    return evidence


class AcceptanceEngineTests(unittest.TestCase):
    def test_01_build_failure(self):
        evidence = _evidence(build=_level("L1", {"passed": False},
                                          status="failed"))
        self.assertEqual(judge(evidence, MANIFEST, POLICY), "BUILD_FAILURE")

    def test_02_unit_test_failure(self):
        evidence = _full()
        evidence["unit_tests"] = _level("L1", {"passed": False},
                                        status="failed")
        self.assertEqual(judge(evidence, MANIFEST, POLICY),
                         "UNIT_TEST_FAILURE")

    def test_03_golden_mismatch(self):
        evidence = _full()
        evidence["correctness"] = _level("L2", {
            "golden_passed": False, "model_output_passed": True},
            status="failed")
        self.assertEqual(judge(evidence, MANIFEST, POLICY),
                         "CORRECTNESS_FAILURE")

    def test_04_model_output_mismatch(self):
        evidence = _full()
        evidence["correctness"] = _level("L2", {
            "golden_passed": True, "model_output_passed": False},
            status="failed")
        self.assertEqual(judge(evidence, MANIFEST, POLICY),
                         "CORRECTNESS_FAILURE")

    def test_05_success_with_real_metric_names(self):
        self.assertEqual(judge(_full(), MANIFEST, POLICY), "SUCCESS")

    def test_06_micro_win_no_e2e_gain(self):
        evidence = _base()
        evidence["e2e"] = _level("L4", {
            "baseline": {"output_throughput": 10.0, "p99_ttft_ms": 100.0,
                         "p99_e2el_ms": 200.0},
            "candidate": {"output_throughput": 10.0, "p99_ttft_ms": 99.5,
                          "p99_e2el_ms": 200.0},
            "baseline_workload_sha256": "wl-1",
            "candidate_workload_sha256": "wl-1"})
        self.assertEqual(judge(evidence, MANIFEST, POLICY),
                         "MICROBENCHMARK_WIN_NO_E2E_GAIN")

    def test_07_no_e2e_yet_is_inconclusive(self):
        self.assertEqual(judge(_base(), MANIFEST, POLICY),
                         "INCONCLUSIVE")

    def test_08_hard_metric_regression(self):
        evidence = _base()
        evidence["e2e"] = _level("L4", {
            "baseline": {"output_throughput": 10.0, "p99_ttft_ms": 100.0,
                         "p99_e2el_ms": 200.0},
            "candidate": {"output_throughput": 10.0, "p99_ttft_ms": 130.0,
                          "p99_e2el_ms": 200.0},
            "baseline_workload_sha256": "wl-1",
            "candidate_workload_sha256": "wl-1"})
        self.assertEqual(judge(evidence, MANIFEST, POLICY),
                         "PERFORMANCE_REGRESSION")

    def test_09_tradeoff(self):
        evidence = _base()
        evidence["e2e"] = _level("L4", {
            "baseline": {"output_throughput": 10.0, "p99_ttft_ms": 100.0,
                         "p99_e2el_ms": 200.0, "p50_tpot_ms": 5.0},
            "candidate": {"output_throughput": 11.0, "p99_ttft_ms": 99.0,
                          "p99_e2el_ms": 200.0, "p50_tpot_ms": 5.6},
            "baseline_workload_sha256": "wl-1",
            "candidate_workload_sha256": "wl-1"})
        self.assertEqual(judge(evidence, MANIFEST, POLICY),
                         "PERFORMANCE_TRADEOFF")

    def test_10_incompatible_e2e_workloads(self):
        evidence = _base()
        evidence["e2e"] = _level("L4", {
            "baseline": {"output_throughput": 10.0, "p99_ttft_ms": 100.0,
                         "p99_e2el_ms": 200.0},
            "candidate": {"output_throughput": 10.6, "p99_ttft_ms": 94.0,
                          "p99_e2el_ms": 195.0},
            "baseline_workload_sha256": "wl-1",
            "candidate_workload_sha256": "wl-2"})
        self.assertEqual(judge(evidence, MANIFEST, POLICY), "INCONCLUSIVE")

    def test_11_mismatched_candidate_identity(self):
        other = CandidateManifest("cand-002", "base", "patch2", "src2",
                                  "env", 2)
        self.assertEqual(judge(_full(), other, POLICY), "INCONCLUSIVE")

    def test_12_non_finite_measurements(self):
        evidence = _base()
        evidence["microbenchmark"] = _level("L3", {
            "preset": "formal",
            "results": {"S4": {"improvement_pct": float("nan"),
                               "median_ns": 700000}}})
        self.assertEqual(judge(evidence, MANIFEST, POLICY), "INCONCLUSIVE")

    def test_14_real_throughput_drop_is_regression(self):
        evidence = _base()
        evidence["e2e"] = _level("L4", {
            "baseline": {"output_throughput": 10.0, "p99_ttft_ms": 100.0,
                         "p99_e2el_ms": 200.0},
            "candidate": {"output_throughput": 7.0, "p99_ttft_ms": 100.0,
                          "p99_e2el_ms": 200.0},
            "baseline_workload_sha256": "wl-1",
            "candidate_workload_sha256": "wl-1"})
        self.assertEqual(judge(evidence, MANIFEST, POLICY),
                         "PERFORMANCE_REGRESSION")

    def test_15_p99_ttft_beyond_tolerance(self):
        evidence = _base()
        evidence["e2e"] = _level("L4", {
            "baseline": {"output_throughput": 10.0, "p99_ttft_ms": 100.0,
                         "p99_e2el_ms": 200.0},
            "candidate": {"output_throughput": 10.0, "p99_ttft_ms": 112.0,
                          "p99_e2el_ms": 200.0},
            "baseline_workload_sha256": "wl-1",
            "candidate_workload_sha256": "wl-1"})
        self.assertEqual(judge(evidence, MANIFEST, POLICY),
                         "PERFORMANCE_REGRESSION")

    def test_16_stale_unit_test_evidence(self):
        evidence = _full()
        evidence["unit_tests"] = _level("L1", {"passed": True}, attempt=0)
        self.assertEqual(judge(evidence, MANIFEST, POLICY), "INCONCLUSIVE")

    def test_18_smoke_microbenchmark_rejected(self):
        evidence = _base()
        evidence["microbenchmark"] = _level("L3", {
            "preset": "smoke",
            "results": {"S4": {"improvement_pct": 15.0,
                               "median_ns": 700000}}})
        self.assertEqual(judge(evidence, MANIFEST, POLICY), "INCONCLUSIVE")

    def test_19_unregistered_scenario_rejected(self):
        evidence = _base()
        evidence["microbenchmark"] = _level("L3", {
            "preset": "formal",
            "results": {"S999": {"improvement_pct": 15.0,
                                 "median_ns": 700000}}})
        self.assertEqual(judge(evidence, MANIFEST, POLICY), "INCONCLUSIVE")

    def test_20_missing_evidence_is_not_a_failure(self):
        for level in ("build", "unit_tests", "correctness"):
            evidence = _full()
            del evidence[level]
            self.assertEqual(judge(evidence, MANIFEST, POLICY),
                             "INCONCLUSIVE")

    def test_21_non_boolean_passed_is_invalid(self):
        evidence = _full()
        evidence["build"] = _level("L1", {"passed": "false"})
        self.assertEqual(judge(evidence, MANIFEST, POLICY), "INCONCLUSIVE")

    def test_22_non_finite_report_serialization(self):
        from evaluation.acceptance_report import build_report
        evidence = _base()
        evidence["e2e"] = _level("L4", {
            "baseline": {"output_throughput": 10.0, "p99_ttft_ms": 100.0,
                         "p99_e2el_ms": 200.0},
            "candidate": {"output_throughput": float("inf"),
                          "p99_ttft_ms": float("nan"),
                          "p99_e2el_ms": 200.0},
            "baseline_workload_sha256": "wl-1",
            "candidate_workload_sha256": "wl-1"})
        report = build_report(sanitize(evidence), MANIFEST, POLICY)
        json.dumps(report, allow_nan=False)  # must not raise

    def test_23_reused_result_cannot_stand_in_for_a_pair(self):
        evidence = _base()
        evidence["e2e"] = _level("L4", {
            "baseline": {"output_throughput": 10.0, "p99_ttft_ms": 100.0,
                         "p99_e2el_ms": 200.0},
            "candidate": {"output_throughput": 10.0, "p99_ttft_ms": 100.0,
                          "p99_e2el_ms": 200.0},
            "baseline_workload_sha256": "wl-1",
            "candidate_workload_sha256": "wl-1", "reused": True})
        self.assertEqual(judge(evidence, MANIFEST, POLICY), "INCONCLUSIVE")

    def test_24_c1_status_protocol_compatibility(self):
        triplet = status_triplet("PERFORMANCE_REGRESSION", False, True)
        self.assertEqual(triplet, {
            "execution_status": "rolled_back",
            "evaluation_status": "passed",
            "optimization_status": "performance_regression"})

    def test_25_regression_tolerance_is_independent_of_gain_threshold(self):
        policy = AcceptancePolicy(
            micro_thresholds={s: 3.5 for s in POLICY.registered_scenarios},
            min_e2e_gain_pct=1.0, e2e_regression_tolerance_pct=1.0,
            soft_metrics={"output_throughput"},
            higher_better_metrics={"output_throughput"})
        evidence = _base()
        evidence["e2e"] = _level("L4", {
            "baseline": {"output_throughput": 10.0, "p99_ttft_ms": 100.0,
                         "p99_e2el_ms": 200.0},
            "candidate": {"output_throughput": 10.0, "p99_ttft_ms": 100.0,
                          "p99_e2el_ms": 206.0},
            "baseline_workload_sha256": "wl-1",
            "candidate_workload_sha256": "wl-1"})
        self.assertEqual(judge(evidence, MANIFEST, policy),
                         "PERFORMANCE_REGRESSION")

    def test_26_missing_workload_hash_is_inconclusive(self):
        evidence = dict(BASE)
        e2e = dict(E2E_SUCCESS)
        del e2e["candidate_workload_sha256"]
        evidence["e2e"] = e2e
        self.assertEqual(judge(evidence, MANIFEST, POLICY), "INCONCLUSIVE")

    def test_27_golden_failure_blocks_e2e_win(self):
        evidence = _full()
        evidence["correctness"] = _level("L2", {
            "golden_passed": False, "model_output_passed": True},
            status="failed")
        self.assertEqual(judge(evidence, MANIFEST, POLICY),
                         "CORRECTNESS_FAILURE")

    def test_28_reference_run_forces_inconclusive_even_with_wins(self):
        evidence = _full()
        evidence["reference_run"] = True
        self.assertEqual(judge(evidence, MANIFEST, POLICY), "INCONCLUSIVE")

    def test_29_integration_judge_consumes_all_levels(self):
        # A combined evidence record in the REAL C4-05-A shape, with the L3
        # win strengthened to a level that would justify SUCCESS - proving
        # the judge actually consumes every level (a structurally-broken
        # variant must fail differently).
        evidence = _full()
        self.assertEqual(judge(evidence, MANIFEST, POLICY), "SUCCESS")
        evidence["microbenchmark"]["results"]["S4"]["improvement_pct"] = 0.1
        self.assertEqual(judge(evidence, MANIFEST, POLICY),
                         "INCONCLUSIVE")


if __name__ == "__main__":
    unittest.main()
