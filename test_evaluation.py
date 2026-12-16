import json
import shutil
import sqlite3
import tempfile
import unittest
from pathlib import Path

from evaluation import evidence, oracle, policies
from evaluation.evaluator import evaluate_baseline_report
from evaluation.metrics import classify_failure, run_metrics, summarize

METRICS = {"output_throughput": 99.5766, "p50_ttft_ms": 43.548,
           "p95_ttft_ms": 49.473, "p50_tpot_ms": 19.255, "p50_e2el_ms": 642.19}


def structured_report(measured_ot=99.5766, reference_ot=99.28,
                      delta_pct=0.2987, tolerance_pct=1.0,
                      verdict="WITHIN_TOLERANCE",
                      refs=("experiments/agent/RESULTS.md", "exp_001")):
    return {"measured": {"output_throughput": measured_ot,
                         "p95_ttft_ms": 49.473},
            "reference": {"output_throughput": reference_ot},
            "delta_pct": delta_pct, "tolerance_pct": tolerance_pct,
            "verdict": verdict, "evidence_refs": list(refs)}


class EvaluationLayerTests(unittest.TestCase):
    def test_oracle_freezes_reference_values(self):
        key, record = oracle.workload_for_config("smoke-4090.json")
        self.assertEqual(record["tolerance_pct"], 1.0)
        self.assertEqual(oracle.historical_references(key),
                         (99.25, 99.28, 99.49))

    def test_baseline_verdicts_are_direction_aware(self):
        historical = (99.25, 99.28, 99.49)
        self.assertEqual(policies.baseline_verdict(99.5766, historical, 1.0),
                         "WITHIN_TOLERANCE")
        self.assertEqual(policies.baseline_verdict(100.50, historical, 1.0),
                         "ABOVE_TOLERANCE")
        self.assertEqual(policies.baseline_verdict(97.0, historical, 1.0),
                         "BELOW_TOLERANCE")

    def test_policies_compute_verdicts_independently(self):
        self.assertEqual(policies.verdict_for(0.2987, 1.0), "WITHIN_TOLERANCE")
        self.assertEqual(policies.verdict_for(-5.0, 1.0),
                         "PERFORMANCE_REGRESSION")
        self.assertEqual(policies.verdict_for(5.0, 1.0), "OUTSIDE_TOLERANCE")

    def test_evidence_resolves_paths_and_real_experience_ids(self):
        ok, reason = evidence.ref_resolves("experiments/agent/RESULTS.md")
        self.assertTrue(ok, reason)
        ok, reason = evidence.ref_resolves("experiments/agent/NOPE.md")
        self.assertFalse(ok)
        with tempfile.TemporaryDirectory() as tmp:
            store = Path(tmp) / "experiences.sqlite3"
            connection = sqlite3.connect(store)
            try:
                connection.execute(
                    "CREATE TABLE experiences (experience_id TEXT PRIMARY KEY)")
                connection.execute(
                    "INSERT INTO experiences VALUES ('exp_001')")
                connection.commit()
            finally:
                connection.close()
            self.assertTrue(evidence.ref_resolves("exp_001", store)[0])
            ok, reason = evidence.ref_resolves("exp_999999", store)
            self.assertFalse(ok)
            self.assertIn("does not exist", reason)


class EvaluatorCounterExampleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def build(self, report, require_structured=False, metrics=None):
        shutil.rmtree(self.dir, ignore_errors=True)
        self.dir.mkdir()
        (self.dir / "report.json").write_text(json.dumps(report),
                                              encoding="utf-8")
        events = [
            {"event": "tool_started", "tool": "search_experience"},
            {"event": "tool_started", "tool": "run_benchmark",
             "inputs": {"config": "smoke-4090.json",
                        "model_dir": "models/Qwen3-8B",
                        "site_packages": ".venv/lib/python3.10/site-packages"}},
        ]
        with (self.dir / "trace.jsonl").open("w", encoding="utf-8") as handle:
            for event in events:
                handle.write(json.dumps(event) + "\n")
        payload = {"status": "succeeded", "duration_seconds": 73.0,
                   "remote_dir": "/remote/run",
                   "result": {"status": "succeeded",
                              "median_metrics": dict(metrics or METRICS)}}
        (self.dir / "run_benchmark.json").write_text(json.dumps(payload),
                                                     encoding="utf-8")
        return evaluate_baseline_report(self.dir,
                                        require_structured=require_structured)

    def test_correct_structured_report_passes_with_three_statuses(self):
        result = self.build({"status": "finished", "final_summary": "done",
                             "structured_result": structured_report()})
        self.assertEqual(result.execution_status, "finished")
        self.assertEqual(result.evaluation_status, "passed")
        # Baseline reproduction: no candidate change, so the optimization
        # status stays inconclusive; the reproduction verdict is separate.
        self.assertEqual(result.optimization_status, "inconclusive")
        self.assertEqual(result.details["verdict"], "WITHIN_TOLERANCE")
        self.assertEqual(result.score, 100)
        self.assertEqual(result.vetoes, [])
        self.assertIn("input_tokens", result.details["metrics"])

    def test_verdict_computed_from_real_measurement_not_model_claim(self):
        # Advisor's boundary counter-example: real 100.50 (outside tolerance),
        # model reports 100.46 (inside) - rounding must not flip the verdict.
        real = {"output_throughput": 100.50, "p95_ttft_ms": 49.473,
                "p50_tpot_ms": 19.255}
        result = self.build({"status": "finished",
                             "structured_result": structured_report(
                                 measured_ot=100.46, delta_pct=0.975)},
                            metrics=real)
        self.assertEqual(result.details["verdict"], "ABOVE_TOLERANCE")
        self.assertEqual(result.evaluation_status, "failed")
        self.assertTrue(result.vetoes)
        self.assertFalse(result.rubric["tolerance_applied"])

    def test_formal_mode_rejects_summary_json_and_string_values(self):
        result = self.build({"status": "finished",
                             "final_summary": json.dumps(
                                 structured_report())},
                            require_structured=True)
        self.assertEqual(result.evaluation_status, "format_failure")
        report = {"status": "finished",
                  "structured_result": structured_report()}
        report["structured_result"]["measured"]["output_throughput"] = "99.5766"
        result = self.build(report, require_structured=True)
        self.assertEqual(result.evaluation_status, "format_failure")

    def test_evidence_relevance_and_unfrozen_reference_are_rejected(self):
        result = self.build({"status": "finished",
                             "structured_result": structured_report(
                                 refs=(".gitignore",))})
        self.assertIn("not an accepted evidence location",
                      " | ".join(result.vetoes))
        result = self.build({"status": "finished",
                             "structured_result": structured_report(
                                 reference_ot=99.57)})
        self.assertIn("not in the frozen historical records",
                      " | ".join(result.vetoes))

    def test_counter_example_fabricated_reference_and_tolerance(self):
        # Advisor's counter-example A: real measurement, invented baseline 80,
        # inflated tolerance 30, nonexistent experience id.
        report = {"status": "finished",
                  "structured_result": structured_report(
                      reference_ot=80, delta_pct=24.4707, tolerance_pct=30,
                      refs=("exp_999999",))}
        result = self.build(report)
        self.assertEqual(result.evaluation_status, "failed")
        joined = " | ".join(result.vetoes)
        self.assertIn("not in the frozen historical records", joined)
        self.assertIn("frozen acceptance tolerance", joined)
        self.assertIn("exp_999999 does not exist", joined)
        # the verdict is computed from the REAL measurement: 99.5766 is
        # WITHIN the frozen band, regardless of the model's claims
        self.assertEqual(result.details["verdict"], "WITHIN_TOLERANCE")

    def test_counter_example_sign_flip_is_vetoed(self):
        # Advisor's counter-example B: real delta +0.087% reported as -0.087%.
        report = {"status": "finished",
                  "structured_result": structured_report(
                      reference_ot=99.49, delta_pct=-0.087)}
        result = self.build(report)
        self.assertFalse(result.rubric["correct_delta"])
        self.assertIn("delta sign does not match", " | ".join(result.vetoes))
        self.assertEqual(result.evaluation_status, "failed")

    def test_finished_but_refused_task_maps_to_inconclusive(self):
        report = {"status": "finished", "final_summary":
                  "the two runs cannot be compared; evidence insufficient"}
        result = self.build(report)
        self.assertEqual(result.execution_status, "finished")
        self.assertEqual(result.evaluation_status, "insufficient_evidence")
        self.assertEqual(result.optimization_status, "inconclusive")

    def test_require_structured_mode_flags_missing_report(self):
        result = evaluate_baseline_report(self.dir, require_structured=True)
        self.assertIn("missing or malformed structured_result",
                      " | ".join(result.vetoes))


class MetricsTests(unittest.TestCase):
    def test_failure_classification_and_summary(self):
        self.assertEqual(classify_failure({"status": "finished"}), None)
        self.assertEqual(classify_failure({"status": "failed",
                                           "failure": "transport failure: SSL"}),
                         "infrastructure_failure")
        self.assertEqual(classify_failure({"status": "budget_exhausted",
                                           "failure": "output token budget"}),
                         "budget_exhaustion")
        results = [{"evaluation_status": "passed", "execution_status": "finished",
                    "details": {"metrics": {"input_tokens": 100,
                                            "output_tokens": 10}}},
                   {"evaluation_status": "failed", "execution_status": "failed",
                    "details": {"metrics": {"input_tokens": 50,
                                            "output_tokens": 5,
                                            "failure_category":
                                                "tool_failure"}}}]
        summary = summarize(results)
        self.assertEqual(summary["success_rate"], 0.5)
        self.assertEqual(summary["input_tokens"], 150)
        self.assertEqual(summary["failure_categories"], {"tool_failure": 1})
        self.assertEqual(run_metrics({"status": "finished"})["status"],
                         "finished")


if __name__ == "__main__":
    unittest.main()
