"""Commit C4-04: the 12 acceptance counter-example scenarios, exercised
locally with recorded evidence only (no GPU)."""
import json
import unittest

from evaluation.acceptance_engine import judge
from evaluation.acceptance_policy import AcceptancePolicy
from evaluation.acceptance_schema import CandidateManifest, \
    evidence_matches_candidate

POLICY = AcceptancePolicy(
    micro_thresholds={s: 3.5 for s in ("S1", "S2", "S3", "S4")},
    soft_metrics={"throughput", "itl_p50"})
MANIFEST = CandidateManifest("cand-001", "base", "patch", "src", "env", 1)
BASE_EVIDENCE = {
    "candidate": MANIFEST.to_dict(), "attempt": 1,
    "build": {"passed": True}, "unit_tests": {"passed": True},
    "correctness": {"golden_passed": True, "model_output_passed": True},
    "microbenchmark": {"results": {"S4": {"improvement_pct": 15.0,
                                          "median_ns": 700000}}},
}


def _evidence(**overrides):
    evidence = json.loads(json.dumps(BASE_EVIDENCE))
    evidence.update(overrides)
    return evidence


class AcceptanceEngineTests(unittest.TestCase):
    def test_01_build_failure(self):
        self.assertEqual(judge(_evidence(build={"passed": False}),
                               MANIFEST, POLICY), "BUILD_FAILURE")

    def test_02_unit_test_failure(self):
        self.assertEqual(judge(_evidence(unit_tests={"passed": False}),
                               MANIFEST, POLICY), "UNIT_TEST_FAILURE")

    def test_03_golden_mismatch(self):
        self.assertEqual(judge(_evidence(correctness={
            "golden_passed": False, "model_output_passed": True}),
            MANIFEST, POLICY), "CORRECTNESS_FAILURE")

    def test_04_model_output_mismatch(self):
        self.assertEqual(judge(_evidence(correctness={
            "golden_passed": True, "model_output_passed": False}),
            MANIFEST, POLICY), "CORRECTNESS_FAILURE")

    def test_05_success(self):
        evidence = _evidence(e2e={"baseline": {"ttft_p99": 100.0,
                                               "throughput": 10.0},
                                  "candidate": {"ttft_p99": 94.0,
                                                "throughput": 10.5}})
        self.assertEqual(judge(evidence, MANIFEST, POLICY), "SUCCESS")

    def test_06_micro_win_no_e2e_gain(self):
        evidence = _evidence(e2e={"baseline": {"ttft_p99": 100.0},
                                  "candidate": {"ttft_p99": 99.5}})
        self.assertEqual(judge(evidence, MANIFEST, POLICY),
                         "MICROBENCHMARK_WIN_NO_E2E_GAIN")

    def test_07_no_e2e_yet_is_inconclusive(self):
        self.assertEqual(judge(_evidence(), MANIFEST, POLICY), "INCONCLUSIVE")

    def test_08_hard_metric_regression(self):
        evidence = _evidence(e2e={"baseline": {"ttft_p99": 100.0},
                                  "candidate": {"ttft_p99": 120.0}})
        self.assertEqual(judge(evidence, MANIFEST, POLICY),
                         "PERFORMANCE_REGRESSION")

    def test_09_throughput_up_soft_latency_down_is_tradeoff(self):
        evidence = _evidence(e2e={"baseline": {"ttft_p99": 100.0,
                                               "throughput": 10.0,
                                               "itl_p50": 5.0},
                                  "candidate": {"ttft_p99": 99.0,
                                                "throughput": 11.0,
                                                "itl_p50": 5.6}})
        self.assertEqual(judge(evidence, MANIFEST, POLICY),
                         "PERFORMANCE_TRADEOFF")

    def test_10_incompatible_e2e_workloads(self):
        evidence = _evidence(e2e={"baseline": {"ttft_p99": 100.0},
                                  "candidate": {}})
        self.assertEqual(judge(evidence, MANIFEST, POLICY), "INCONCLUSIVE")

    def test_11_mismatched_candidate_identity(self):
        other = CandidateManifest("cand-002", "base", "patch2", "src2",
                                  "env", 2)
        self.assertFalse(evidence_matches_candidate(BASE_EVIDENCE, other))
        self.assertEqual(judge(BASE_EVIDENCE, other, POLICY),
                         "INCONCLUSIVE")

    def test_12_non_finite_measurements(self):
        evidence = _evidence(microbenchmark={"results": {
            "S4": {"improvement_pct": float("nan"),
                   "median_ns": 700000}}})
        self.assertEqual(judge(evidence, MANIFEST, POLICY), "INCONCLUSIVE")


if __name__ == "__main__":
    unittest.main()
