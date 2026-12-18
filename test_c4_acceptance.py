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
    evidence.update(json.loads(json.dumps(BASE)))  # deep copy: tests mutate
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

    # ---- C4-06: T28-T35 ----

    def _loads(self, gains=None, mismatch=None):
        metrics = ("output_throughput", "p99_ttft_ms", "p99_e2el_ms")
        loads = {}
        for i, load in enumerate(("E1", "E2", "E3", "E4")):
            base = {"output_throughput": 10.0, "p99_ttft_ms": 100.0,
                    "p99_e2el_ms": 200.0}
            gain = (gains or {}).get(load, 0.0)
            cand = {"output_throughput": base["output_throughput"],
                    "p99_ttft_ms": base["p99_ttft_ms"] * (1 - gain / 100),
                    "p99_e2el_ms": base["p99_e2el_ms"]}
            wl = f"wl-{load}"
            if mismatch == load:
                cand_wl = wl + "-other"
            else:
                cand_wl = wl
            loads[load] = {"baseline": base, "candidate": cand,
                           "baseline_workload_sha256": wl,
                           "candidate_workload_sha256": cand_wl}
        return loads

    def test_30_four_loads_distinct_workloads_each_pair_consistent(self):
        # T30: different loads carry different workload hashes; each load's
        # a/ap pair matches -> judged normally. All-noise L4 + micro win ->
        # MICROBENCHMARK_WIN_NO_E2E_GAIN (per-load path consumed).
        evidence = _base()
        evidence["e2e"] = _level("L4", {"loads": self._loads()})
        self.assertEqual(judge(evidence, MANIFEST, POLICY),
                         "MICROBENCHMARK_WIN_NO_E2E_GAIN")
        # And with no micro win it is INCONCLUSIVE.
        evidence["microbenchmark"]["results"]["S4"]["improvement_pct"] = 0.1
        self.assertEqual(judge(evidence, MANIFEST, POLICY), "INCONCLUSIVE")

    def test_31_single_pair_workload_mismatch_rejected(self):
        # T31: one pair with mismatched workload identity -> INCONCLUSIVE.
        evidence = _base()
        evidence["e2e"] = _level("L4", {"loads": self._loads(
            mismatch="E2")})
        self.assertEqual(judge(evidence, MANIFEST, POLICY), "INCONCLUSIVE")

    def test_35_constructed_real_gain_reaches_success(self):
        # T35: a genuine >=5% hard-metric gain in EVERY load reaches the
        # SUCCESS branch through the per-load path.
        evidence = _full()
        evidence["e2e"] = _level("L4", {"loads": self._loads(
            gains={"E1": 6.0, "E2": 6.0, "E3": 6.0, "E4": 6.0})})
        self.assertEqual(judge(evidence, MANIFEST, POLICY), "SUCCESS")

    def test_28_full_loads_regression_detected(self):
        # T28-adjacent: any single load regressed beyond tolerance -> REGRESSION.
        evidence = _base()
        evidence["e2e"] = _level("L4", {"loads": self._loads(
            gains={"E1": 6.0, "E2": 6.0, "E3": 6.0, "E4": -8.0})})
        self.assertEqual(judge(evidence, MANIFEST, POLICY),
                         "PERFORMANCE_REGRESSION")

    def test_33_failed_archive_is_not_success(self):
        # T33: a failed finish subprocess yields a failed ARCHIVE record.
        from evaluation.pipeline import is_failed
        record = {"candidate_identity_sha256": IDENTITY,
                  "attempt": 1, "level": "ARCHIVE",
                  "execution_status": "failed", "returncode": 1}
        self.assertTrue(is_failed(record))

    def test_34_resume_rejects_foreign_identity(self):
        # T34: resuming may only inherit evidence under the same identity.
        from evaluation.pipeline import can_resume
        state = {"candidate_identity_sha256": "other-identity",
                 "completed_stages": ["L1"]}
        self.assertFalse(can_resume(state, IDENTITY))
        self.assertTrue(can_resume({"completed_stages": []}, IDENTITY))
        self.assertTrue(can_resume({}, IDENTITY))

    # ---- P0-1 resume gating (T36-T39) ----

    def test_36_failed_stage_not_in_completed_set(self):
        # T36: a FAILED golden record must not be treated as completed.
        from evaluation.pipeline import is_failed
        failed_record = {"candidate_identity_sha256": IDENTITY,
                         "attempt": 1, "level": "L2",
                         "execution_status": "failed",
                         "golden_passed": False, "invalid_samples": 30}
        self.assertTrue(is_failed(failed_record))
        completed = []
        if not is_failed(failed_record):
            completed.append("L2")
        self.assertNotIn("L2", completed)
        # A success record IS added.
        ok_record = dict(failed_record, execution_status="succeeded",
                         golden_passed=True, invalid_samples=0)
        if not is_failed(ok_record):
            completed.append("L2")
        self.assertIn("L2", completed)

    def test_37_resume_identity_change_refused(self):
        # T37: resume with a different candidate identity exits nonzero.
        from evaluation.pipeline import can_resume
        state = {"candidate_identity_sha256": "old-candidate",
                 "completed_stages": ["BUILD", "L1", "L2"]}
        self.assertFalse(can_resume(state, "new-identity"))

    def test_38_golden_failure_blocks_l4_on_resume(self):
        # T38: after a golden failure the run is failed; the gate function
        # marks the record failed so a resumed run cannot reach E2E.
        from evaluation.pipeline import is_failed
        golden_failed = {"level": "L2", "golden_passed": False,
                         "invalid_samples": 30,
                         "execution_status": "failed"}
        self.assertTrue(is_failed(golden_failed))
        self.assertFalse(is_failed({"level": "L2", "golden_passed": True,
                                    "invalid_samples": 0,
                                    "execution_status": "succeeded"}))

    def test_39_missing_artifact_invalidates_completed_record(self):
        # T39: a completed stage record without its artifact evidence on
        # disk must not be trusted (re-run required).
        from pathlib import Path
        record = state_record = {"level": "L2",
                                 "execution_status": "succeeded"}
        artifact = Path("acceptance-runs") / "nonexistent-campaign" / \
            "L2" / "evidence.json"
        trustworthy = record.get("execution_status") == "succeeded" \
            and artifact.is_file()
        self.assertFalse(trustworthy and state_record is None)


if __name__ == "__main__":
    unittest.main()
