"""Commits C4-04 + C4-02.5: the 24 acceptance counter-example scenarios,
exercised locally with recorded evidence only (no GPU)."""
import hashlib
import json
import shutil
import statistics
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest import mock

import evaluation.pipeline as pipeline
from evaluation.acceptance_evidence import level_record, sanitize
from evaluation.acceptance_engine import (judge, judge_with_reason,
                                          status_triplet, REASON_FIELDS,
                                          EVIDENCE_STAGES)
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

    # ---- P0-1.9 resume hardening: replaced by PipelineResumeTests below,
    # which drive pipeline.main() directly through the four real
    # counter-examples (A-D) with all stage runners mocked. ----

    # ---- C4-07.5 P0-1: structured decision reason ----

    def test_41_judge_string_unchanged_and_reason_api_exists(self):
        self.assertEqual(judge(_full(), MANIFEST, POLICY), "SUCCESS")
        reason = judge_with_reason(_full(), MANIFEST, POLICY)
        self.assertEqual(reason["verdict"], "SUCCESS")
        self.assertTrue(all(field in reason for field in REASON_FIELDS))
        # judge(..., return_reason=True) is the same structure.
        self.assertEqual(judge(_full(), MANIFEST, POLICY,
                               return_reason=True), reason)

    def test_42_missing_correctness_reason_points_to_true_exit_branch(self):
        # The real c4-07-noop situation: no model-output correctness record.
        evidence = _base()  # has build/unit/micro, NO e2e, NO correctness
        del evidence["correctness"]
        reason = judge_with_reason(evidence, MANIFEST, POLICY)
        self.assertEqual(reason["verdict"], "INCONCLUSIVE")
        self.assertEqual(reason["decision_stage"], "correctness")
        self.assertEqual(reason["reason_code"], "MISSING_EVIDENCE")
        self.assertIn("correctness", reason["missing_evidence"])
        self.assertIn("microbenchmark", reason["skipped_stages"])
        self.assertIn("e2e", reason["skipped_stages"])
        self.assertEqual(reason["consumed_evidence"],
                         ["candidate_identity", "build", "unit_tests"])

    def test_43_identity_mismatch_reason(self):
        other = CandidateManifest("cand-002", "base", "patch2", "src2",
                                  "env", 2)
        reason = judge_with_reason(_full(), other, POLICY)
        self.assertEqual(reason["reason_code"], "IDENTITY_MISMATCH")
        self.assertEqual(reason["decision_stage"], "candidate_identity")
        self.assertEqual(reason["skipped_stages"],
                         ["build", "unit_tests", "correctness",
                          "microbenchmark", "e2e"])

    def test_44_build_failure_reason_is_executed_not_missing(self):
        evidence = _evidence(build=_level("L1", {"passed": False},
                                          status="failed"))
        reason = judge_with_reason(evidence, MANIFEST, POLICY)
        self.assertEqual(reason["verdict"], "BUILD_FAILURE")
        self.assertEqual(reason["reason_code"], "EXECUTION_FAILED")
        self.assertEqual(reason["decision_stage"], "build")
        self.assertIn("build", reason["consumed_evidence"])
        self.assertNotIn("build", reason["missing_evidence"])

    def test_45_report_embeds_decision_reason(self):
        from evaluation.acceptance_report import build_report
        evidence = _base()
        del evidence["correctness"]
        report = build_report(sanitize(evidence), MANIFEST, POLICY)
        self.assertIn("decision_reason", report)
        self.assertEqual(report["decision_reason"]["reason_code"],
                         "MISSING_EVIDENCE")
        self.assertEqual(report["verdict"], "inconclusive")
        json.dumps(report, allow_nan=False)  # still serializable

    # ---- C4-07.5 P0-4.1: paired L3 evidence schema ----
    #
    # The REAL c4-07-noop-formal-v1 l3/aggregate.json records per scenario:
    # improvement_pct (median of the per-pair AB/BA improvements),
    # pair_improvements, independent_pairs, baseline_median_ns and
    # candidate_median_ns - there is NO single median_ns field. The fixture
    # below shrinks that real structure to test size (6 scenarios x 5
    # pairs, all field names exactly as recorded on the server).

    def _paired_record(self, pairs, baseline_ns, candidate_ns):
        """One L3 scenario record in the REAL aggregate.json format."""
        return {
            "improvement_pct": statistics.median(pairs),
            "pair_improvements": list(pairs),
            "baseline_median_ns": baseline_ns,
            "candidate_median_ns": candidate_ns,
            "independent_pairs": len(pairs)}

    def _paired_micro(self, win=None):
        """Full paired microbenchmark evidence: 6 registered scenarios x 5
        independent pairs, every batch golden-valid (real campaign shape).
        Optional `win` scenario gets a clear microbenchmark win."""
        results = {}
        for index, scenario in enumerate(
                ("S1", "S2", "S3", "S4", "S5", "S6")):
            if scenario == win:
                pairs = [15.2, 14.8, 15.0, 15.1, 14.9]  # median 15.0
            else:
                pairs = [-1.0, -0.75, -0.5, -0.25, 0.0]  # median -0.5
            results[scenario] = self._paired_record(
                pairs, 68551.0 + 100000 * index,
                68921.5 + 100000 * index)
        return _level("L3", {"preset": "formal",
                             "all_batches_golden_valid": True,
                             "results": results})

    def _paired_full(self, win=None):
        evidence = _full()
        evidence["microbenchmark"] = self._paired_micro(win=win)
        return evidence

    def test_46_real_paired_aggregate_schema_judges_end_to_end(self):
        # Real aggregate format (no median_ns field anywhere) judged end to
        # end: verdict correct and ALL six evidence stages consumed.
        evidence = self._paired_full(win="S4")
        self.assertEqual(judge(evidence, MANIFEST, POLICY), "SUCCESS")
        reason = judge_with_reason(evidence, MANIFEST, POLICY)
        self.assertEqual(reason["verdict"], "SUCCESS")
        self.assertIn("microbenchmark", reason["consumed_evidence"])
        self.assertIn("e2e", reason["consumed_evidence"])
        self.assertEqual(reason["skipped_stages"], [])
        self.assertEqual(reason["missing_evidence"], [])
        self.assertNotIn(reason["reason_code"],
                         ("EXECUTION_FAILED", "INVALID_METRIC"))

    def test_47_paired_bool_arm_median_rejected(self):
        # True/False are not measurements; either arm median being a bool
        # must invalidate the record.
        evidence = self._paired_full(win="S4")
        evidence["microbenchmark"]["results"]["S4"]["baseline_median_ns"] = True
        self.assertEqual(judge(evidence, MANIFEST, POLICY), "INCONCLUSIVE")
        evidence = self._paired_full(win="S4")
        evidence["microbenchmark"]["results"]["S4"]["candidate_median_ns"] = False
        reason = judge_with_reason(evidence, MANIFEST, POLICY)
        self.assertEqual(reason["reason_code"], "INVALID_METRIC")

    def test_48_paired_negative_and_nan_medians_rejected(self):
        for bad in (-68921.5, float("nan"), 0.0):
            evidence = self._paired_full(win="S4")
            evidence["microbenchmark"]["results"]["S4"][
                "candidate_median_ns"] = bad
            reason = judge_with_reason(evidence, MANIFEST, POLICY)
            self.assertEqual(reason["verdict"], "INCONCLUSIVE", bad)
            self.assertEqual(reason["reason_code"], "INVALID_METRIC", bad)

    def test_49_paired_ratio_of_arm_medians_rejected(self):
        # The user rule: formal conclusions use the PER-PAIR improvement
        # median. An improvement_pct that is actually a ratio of the two
        # arm medians (inconsistent with pair_improvements) is rejected.
        evidence = self._paired_full(win="S4")
        record = evidence["microbenchmark"]["results"]["S4"]
        record["improvement_pct"] = round(
            (1 - record["candidate_median_ns"]
             / record["baseline_median_ns"]) * 100, 3)
        reason = judge_with_reason(evidence, MANIFEST, POLICY)
        self.assertEqual(reason["verdict"], "INCONCLUSIVE")
        self.assertEqual(reason["reason_code"], "INVALID_METRIC")

    def test_50_paired_pair_count_mismatch_rejected(self):
        evidence = self._paired_full(win="S4")
        evidence["microbenchmark"]["results"]["S4"]["independent_pairs"] = 4
        reason = judge_with_reason(evidence, MANIFEST, POLICY)
        self.assertEqual(reason["reason_code"], "INVALID_METRIC")
        # A single "pair" is not independent replication either.
        evidence = self._paired_full(win="S4")
        record = evidence["microbenchmark"]["results"]["S4"]
        record["pair_improvements"] = [15.0]
        record["independent_pairs"] = 1
        record["improvement_pct"] = 15.0
        reason = judge_with_reason(evidence, MANIFEST, POLICY)
        self.assertEqual(reason["reason_code"], "INVALID_METRIC")

    def test_51_paired_missing_scenario_rejected(self):
        evidence = self._paired_full(win="S4")
        del evidence["microbenchmark"]["results"]["S6"]
        reason = judge_with_reason(evidence, MANIFEST, POLICY)
        self.assertEqual(reason["verdict"], "INCONCLUSIVE")
        self.assertEqual(reason["reason_code"], "INCOMPLETE_PAIRED_SCENARIOS")
        self.assertIn("microbenchmark.results.S6", reason["missing_evidence"])

    def test_52_paired_golden_unproven_rejected(self):
        evidence = self._paired_full(win="S4")
        evidence["microbenchmark"]["all_batches_golden_valid"] = False
        reason = judge_with_reason(evidence, MANIFEST, POLICY)
        self.assertEqual(reason["verdict"], "INCONCLUSIVE")
        self.assertEqual(reason["reason_code"], "MICRO_GOLDEN_UNPROVEN")
        evidence = self._paired_full(win="S4")
        del evidence["microbenchmark"]["all_batches_golden_valid"]
        self.assertEqual(judge(evidence, MANIFEST, POLICY), "INCONCLUSIVE")

    def test_53_partial_arm_medians_rejected(self):
        # Carrying only ONE of the two arm medians is neither the legacy
        # schema nor the paired schema -> rejected, never defaulted.
        evidence = self._paired_full(win="S4")
        record = evidence["microbenchmark"]["results"]["S4"]
        del record["candidate_median_ns"]
        reason = judge_with_reason(evidence, MANIFEST, POLICY)
        self.assertEqual(reason["verdict"], "INCONCLUSIVE")
        self.assertEqual(reason["reason_code"], "INVALID_METRIC")

    def test_54_legacy_median_ns_schema_still_accepted(self):
        # Backward compatibility: the old single-median_ns records keep
        # judging exactly as before.
        evidence = _full()
        self.assertEqual(
            judge(evidence, MANIFEST, POLICY), "SUCCESS")
        reason = judge_with_reason(evidence, MANIFEST, POLICY)
        self.assertEqual(reason["reason_code"], "E2E_GAIN")
        self.assertIn("microbenchmark", reason["consumed_evidence"])


class PipelineResumeTests(unittest.TestCase):
    """Counter-examples A-D against the pipeline main loop's resume
    behaviour. Every stage runner is a Mock; state.json + candidate.json
    are constructed in a temporary acceptance-runs/<campaign> directory
    and pipeline.ROOT is redirected there, so no GPU/subprocess runs."""

    CAMPAIGN = "c4-test"
    STAGE_RUNNERS = ("run_stage_build", "run_stage_l1", "run_stage_l2",
                     "run_stage_model_correctness", "run_stage_e2e",
                     "finish")

    def setUp(self):
        tmp = tempfile.mkdtemp(prefix="ioa-pipeline-test-")
        self.addCleanup(shutil.rmtree, tmp, True)
        self.root = Path(tmp)
        fixture = self.root / "microbench" / "scheduler_fixture.py"
        fixture.parent.mkdir(parents=True)
        fixture.write_text("# fixture for identity hashing\n",
                           encoding="utf-8")
        # Identity must be derived from the SAME fixture bytes main() will
        # read under the redirected ROOT.
        with mock.patch.object(pipeline, "ROOT", self.root):
            self.identity = pipeline.build_manifest(
                self.CAMPAIGN).identity_sha256()
        self.run_dir = self.root / "acceptance-runs" / self.CAMPAIGN
        self.state_path = self.run_dir / "state.json"

    def _write_state(self, state):
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(json.dumps(state, indent=2) + "\n",
                                   encoding="utf-8")

    def _read_state(self):
        return json.loads(self.state_path.read_text(encoding="utf-8"))

    def _patch_stages(self, statuses=None):
        """Patch every stage runner into a Mock returning a record with the
        requested execution_status (default succeeded)."""
        statuses = statuses or {}
        stack = ExitStack()
        self.addCleanup(stack.close)
        mocks = {}
        for name in self.STAGE_RUNNERS:
            record = {"level": "L1",
                      "execution_status": statuses.get(name, "succeeded")}
            mocks[name] = stack.enter_context(mock.patch.object(
                pipeline, name, mock.Mock(return_value=record)))
        return mocks

    def _run_main(self, *flags):
        argv = ["pipeline.py", "--campaign", self.CAMPAIGN, *flags]
        with mock.patch("sys.argv", argv), \
                mock.patch.object(pipeline, "ROOT", self.root):
            pipeline.main()

    def test_36_resume_after_failed_l2_refuses_e2e(self):
        # Counter-example A: L2 recorded failed in state, completed_stages
        # empty, resume with --stages E2E -> E2E must be refused (a required
        # stage failed and is not re-run this invocation).
        mocks = self._patch_stages()
        self._write_state({
            "completed_stages": [],
            "stages": {"L2": {"level": "L2", "execution_status": "failed",
                              "golden_passed": False,
                              "invalid_samples": 30}},
            "candidate_identity_sha256": self.identity})
        with self.assertRaises(SystemExit) as caught:
            self._run_main("--stages", "E2E")
        self.assertEqual(caught.exception.code, 2)
        for name in self.STAGE_RUNNERS:
            mocks[name].assert_not_called()
        state = self._read_state()
        self.assertEqual(state["completed_stages"], [])
        self.assertNotIn("E2E", state["stages"])
        self.assertEqual(state["stages"]["L2"]["execution_status"],
                         "failed")

    def test_37_completed_l2_without_evidence_is_rerun(self):
        # Counter-example B: completed_stages contains L2 but no L2
        # evidence file exists -> the completed entry must NOT be trusted;
        # L2 re-runs before E2E. BUILD/L1 have valid artifacts and are
        # inherited without re-execution.
        mocks = self._patch_stages()
        l1_dir = self.run_dir / "L1"
        l1_dir.mkdir(parents=True)
        (l1_dir / "build.json").write_text("{}\n", encoding="utf-8")
        (l1_dir / "evidence.json").write_text("{}\n", encoding="utf-8")
        self._write_state({
            "completed_stages": ["BUILD", "L1", "L2"],
            "stages": {"BUILD": {"execution_status": "succeeded"},
                       "L1": {"execution_status": "succeeded"},
                       "L2": {"execution_status": "succeeded"}},
            "candidate_identity_sha256": self.identity})
        self._run_main("--stages", "E2E")  # no SystemExit: exit code 0
        mocks["run_stage_l2"].assert_called_once()
        mocks["run_stage_model_correctness"].assert_called_once()
        mocks["run_stage_e2e"].assert_called_once()
        mocks["run_stage_build"].assert_not_called()
        mocks["run_stage_l1"].assert_not_called()
        mocks["finish"].assert_not_called()
        state = self._read_state()
        self.assertEqual(state["completed_stages"],
                         ["BUILD", "L1", "L2", "MODEL_CORRECTNESS", "E2E"])
        self.assertEqual(state["stages"]["L2"]["execution_status"],
                         "succeeded")

    def test_38_stop_after_failed_stage_exits_nonzero(self):
        # Counter-example C: run_stage_l2 returns failed with
        # --stop-after L2 -> the stop must not swallow the failure.
        mocks = self._patch_stages({"run_stage_l2": "failed"})
        with self.assertRaises(SystemExit) as caught:
            self._run_main("--stages", "L2", "--stop-after", "L2")
        self.assertEqual(caught.exception.code, 1)
        mocks["run_stage_l2"].assert_called_once()
        mocks["run_stage_e2e"].assert_not_called()
        mocks["finish"].assert_not_called()
        state = self._read_state()
        self.assertNotIn("L2", state["completed_stages"])
        self.assertEqual(state["stages"]["L2"]["execution_status"],
                         "failed")

    def test_39_unknown_stage_refuses_entire_run(self):
        # Counter-example D: --stages L3,E2E -> the unknown stage must
        # refuse the WHOLE run before the main loop (never start GPU).
        mocks = self._patch_stages()
        with self.assertRaises(SystemExit) as caught:
            self._run_main("--stages", "L3,E2E")
        self.assertEqual(caught.exception.code, 3)
        for name in self.STAGE_RUNNERS:
            mocks[name].assert_not_called()
        self.assertFalse(self.run_dir.exists())

    def test_40_state_without_identity_but_with_history_refused(self):
        # Rule 4: a state missing candidate_identity_sha256 but holding
        # stage history is NOT a fresh run and must be refused.
        self._patch_stages()
        self._write_state({
            "completed_stages": ["L1"],
            "stages": {"L1": {"execution_status": "succeeded"}}})
        self.assertFalse(pipeline.can_resume(
            {"completed_stages": ["L1"], "stages": {}}, self.identity))
        self.assertTrue(pipeline.can_resume(
            {"completed_stages": [], "stages": {}}, self.identity))
        with self.assertRaises(SystemExit) as caught:
            self._run_main("--stages", "L1")
        self.assertEqual(caught.exception.code, 2)
        state = self._read_state()
        self.assertEqual(state["completed_stages"], ["L1"])


# ---- F-02.5 C1 formal acceptance: real-engine counter-example tests ----
# Every test below mutates ONE real-shaped full evidence template (L1 build +
# unit tests, L2 golden + model output, L3 formal paired microbenchmark, L4
# 4-load 11-metric e2e) by minimal fields and calls the REAL
# AcceptanceEngine.judge_with_reason(). Each test verifies the unmutated
# baseline template judges SUCCESS before asserting the mutation's verdict.


class F02C1CounterExampleTests(unittest.TestCase):
    """Six C1 acceptance counter-examples driven by judge_with_reason()."""

    METRICS = ("output_throughput", "request_throughput", "p50_ttft_ms",
               "p95_ttft_ms", "p99_ttft_ms", "p50_tpot_ms", "p95_tpot_ms",
               "p99_tpot_ms", "p50_e2el_ms", "p95_e2el_ms", "p99_e2el_ms")
    BASE_METRICS = {
        "output_throughput": 54.0, "request_throughput": 1.70,
        "p50_ttft_ms": 29.0, "p95_ttft_ms": 30.0, "p99_ttft_ms": 31.0,
        "p50_tpot_ms": 18.0, "p95_tpot_ms": 18.2, "p99_tpot_ms": 18.4,
        "p50_e2el_ms": 588.0, "p95_e2el_ms": 592.0, "p99_e2el_ms": 595.0,
    }

    def _candidate_metrics(self, gain_pct, overrides=None):
        """Apply a signed improvement % with real metric directions."""
        out = {}
        for metric, base in self.BASE_METRICS.items():
            factor = (1.0 + gain_pct / 100.0
                      if metric in POLICY.higher_better_metrics
                      else 1.0 - gain_pct / 100.0)
            out[metric] = round(base * factor, 6)
        if overrides:
            out.update(overrides)
        return out

    def _paired_micro(self, win=True):
        """Real 6-scenario paired L3 schema (5 pairs, golden-valid)."""
        results = {}
        for index, scenario in enumerate(
                ("S1", "S2", "S3", "S4", "S5", "S6")):
            if win and scenario == "S4":
                pairs = [15.2, 14.8, 15.0, 15.1, 14.9]  # median 15.0
            else:
                pairs = [0.0, 0.0, 0.0, 0.0, 0.0]
            results[scenario] = {
                "improvement_pct": statistics.median(pairs),
                "pair_improvements": pairs,
                "baseline_median_ns": 68551.0 + 100000 * index,
                "candidate_median_ns": 68521.0 + 100000 * index,
                "independent_pairs": len(pairs),
            }
        return _level("L3", {"preset": "formal",
                             "all_batches_golden_valid": True,
                             "results": results})

    def _four_load_e2e(self, gain_pct=8.0, overrides=None):
        """Real 4-load x 11-metric L4 e2e schema (matched workload hashes)."""
        loads = {}
        for index, load in enumerate(("E1", "E2", "E3", "E4"), 1):
            wl = "wl-%s" % load
            loads[load] = {
                "baseline": dict(self.BASE_METRICS),
                "candidate": self._candidate_metrics(gain_pct, overrides),
                "baseline_workload_sha256": wl,
                "candidate_workload_sha256": wl,
                "pairs": 3,
            }
        return _level("L4", {"loads": loads})

    def _template(self):
        """Unmutated real-shaped evidence: clearly above all thresholds."""
        return _evidence(
            build=_level("L1", {"passed": True}),
            unit_tests=_level("L1", {"passed": True}),
            correctness=_level("L2", {"golden_passed": True,
                                      "model_output_passed": True}),
            microbenchmark=self._paired_micro(win=True),
            e2e=self._four_load_e2e(gain_pct=8.0))

    def _baseline_reason(self):
        """Prove the unmutated template itself judges SUCCESS first."""
        baseline = self._template()
        reason = judge_with_reason(baseline, MANIFEST, POLICY)
        self.assertEqual(reason["verdict"], "SUCCESS",
                         "baseline template must judge SUCCESS before mutation")
        return reason

    def test_f02_01_clear_performance_gain_is_success(self):
        self._baseline_reason()
        # Inject a clear (8%) gain across L1-L4: the real engine decides.
        evidence = self._template()
        reason = judge_with_reason(evidence, MANIFEST, POLICY)
        self.assertEqual(reason["verdict"], "SUCCESS")
        self.assertEqual(reason["decision_stage"], "final_aggregation")
        self.assertEqual(reason["reason_code"], "E2E_GAIN")
        self.assertEqual(reason["consumed_evidence"], list(EVIDENCE_STAGES))
        self.assertEqual(reason["missing_evidence"], [])
        self.assertEqual(reason["skipped_stages"], [])

    def test_f02_02_clear_performance_regression(self):
        self._baseline_reason()
        evidence = self._template()
        # p99_ttft_ms is a hard regression metric: 130/100 = -30% delta.
        evidence["e2e"]["loads"]["E2"]["candidate"]["p99_ttft_ms"] = 40.3
        reason = judge_with_reason(evidence, MANIFEST, POLICY)
        self.assertEqual(reason["verdict"], "PERFORMANCE_REGRESSION")
        self.assertEqual(reason["reason_code"], "HARD_REGRESSION")
        self.assertIn("e2e", reason["consumed_evidence"])

    def test_f02_03_correctness_failure(self):
        self._baseline_reason()
        evidence = self._template()
        # Minimal field mutation: real L2 model-output comparison failed.
        evidence["correctness"]["model_output_passed"] = False
        reason = judge_with_reason(evidence, MANIFEST, POLICY)
        self.assertEqual(reason["verdict"], "CORRECTNESS_FAILURE")
        self.assertEqual(reason["decision_stage"], "correctness")
        self.assertEqual(reason["reason_code"], "MODEL_OUTPUT_MISMATCH")
        self.assertEqual(reason["skipped_stages"],
                         ["microbenchmark", "e2e"])

    def test_f02_04_candidate_sha_mismatch_is_inconclusive(self):
        self._baseline_reason()
        evidence = self._template()
        evidence["candidate_identity_sha256"] = "0" * 64
        reason = judge_with_reason(evidence, MANIFEST, POLICY)
        self.assertEqual(reason["verdict"], "INCONCLUSIVE")
        self.assertEqual(reason["decision_stage"], "candidate_identity")
        self.assertEqual(reason["reason_code"], "IDENTITY_MISMATCH")
        self.assertIn("candidate_identity", reason["missing_evidence"])

    def test_f02_05_missing_required_evidence_is_inconclusive(self):
        self._baseline_reason()
        evidence = self._template()
        del evidence["correctness"]  # e.g. L2 model outputs never collected
        reason = judge_with_reason(evidence, MANIFEST, POLICY)
        self.assertEqual(reason["verdict"], "INCONCLUSIVE")
        self.assertEqual(reason["decision_stage"], "correctness")
        self.assertEqual(reason["reason_code"], "MISSING_EVIDENCE")
        self.assertIn("correctness", reason["missing_evidence"])
        self.assertIn("e2e", reason["skipped_stages"])

    def test_f02_06_no_verifiable_gain_is_rejected(self):
        self._baseline_reason()
        evidence = self._template()
        # Far below the 5% e2e gain and 3.5% microbenchmark thresholds.
        evidence["e2e"] = self._four_load_e2e(gain_pct=0.2)
        evidence["microbenchmark"] = self._paired_micro(win=False)
        reason = judge_with_reason(evidence, MANIFEST, POLICY)
        self.assertEqual(reason["verdict"], "INCONCLUSIVE")
        self.assertEqual(reason["decision_stage"], "final_aggregation")
        self.assertEqual(reason["reason_code"], "NO_E2E_GAIN")
        self.assertEqual(reason["consumed_evidence"], list(EVIDENCE_STAGES))
        self.assertNotEqual(reason["verdict"], "SUCCESS")


if __name__ == "__main__":
    unittest.main()
