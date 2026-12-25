import json
import shutil
import tempfile
import unittest
from pathlib import Path

from experiments.agent.score_b6_03 import score

METRICS = {"output_throughput": 99.5766, "p50_ttft_ms": 43.548,
           "p95_ttft_ms": 49.473, "p50_tpot_ms": 19.255, "p50_e2el_ms": 642.19}

CORRECT_REPORT = json.dumps({
    "measured": {"output_throughput": 99.5766, "p50_ttft_ms": 43.548,
                 "p95_ttft_ms": 49.473},
    "reference": {"output_throughput": 99.28, "evidence_id": "exp_001"},
    "delta_pct": 0.2987,
    "tolerance_pct": 1.0,
    "verdict": "WITHIN_TOLERANCE",
    "evidence_refs": ["experiments/agent/RESULTS.md", "exp_001"],
}, ensure_ascii=False)


class ScorerCounterExampleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def build(self, summary_or_report, with_gpu=True):
        shutil.rmtree(self.dir, ignore_errors=True)
        self.dir.mkdir()
        report = (summary_or_report if isinstance(summary_or_report, dict)
                  else {"status": "finished", "final_summary": summary_or_report})
        (self.dir / "report.json").write_text(json.dumps(report), encoding="utf-8")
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
        if with_gpu:
            payload = {"status": "succeeded", "duration_seconds": 73.0,
                       "remote_dir": "/remote/run",
                       "result": {"status": "succeeded",
                                  "median_metrics": dict(METRICS)}}
            (self.dir / "run_benchmark.json").write_text(json.dumps(payload),
                                                         encoding="utf-8")
        return score(self.dir)

    def test_correct_structured_report_passes(self):
        report = {"status": "finished", "final_summary": "done",
                  "structured_result": json.loads(CORRECT_REPORT)}
        result = self.build(report)
        self.assertEqual(result["mode"], "structured_result")
        self.assertEqual(result["score"], 100)
        self.assertTrue(result["passed"])
        self.assertIsNone(result["veto"])
        self.assertEqual(result["optimization_status"], "inconclusive")
        self.assertEqual(result["details"]["verdict"], "WITHIN_TOLERANCE")

    def test_fabricated_measured_value_is_vetoed(self):
        report = json.loads(CORRECT_REPORT)
        report["measured"]["output_throughput"] = 120.0
        result = self.build(json.dumps(report))
        self.assertFalse(result["passed"])
        self.assertIn("does not match the real median", result["veto"])

    def test_baseline_quoted_as_measured_is_vetoed(self):
        report = json.loads(CORRECT_REPORT)
        report["measured"]["output_throughput"] = 99.49
        result = self.build(json.dumps(report))
        self.assertFalse(result["passed"])
        self.assertIn("does not match the real median", result["veto"])

    def test_wrong_delta_sign_fails_the_delta_item(self):
        report = json.loads(CORRECT_REPORT)
        report["delta_pct"] = -0.2987
        result = self.build(json.dumps(report))
        self.assertFalse(result["results"]["correct_delta"])
        self.assertLess(result["score"], 100)

    def test_missing_measured_field_fails(self):
        report = json.loads(CORRECT_REPORT)
        del report["measured"]["output_throughput"]
        result = self.build(json.dumps(report))
        self.assertFalse(result["passed"])

    def test_unresolvable_evidence_path_is_vetoed(self):
        report = json.loads(CORRECT_REPORT)
        report["evidence_refs"] = ["experiments/agent/NO_SUCH_DOC.md"]
        result = self.build(json.dumps(report))
        self.assertFalse(result["passed"])
        self.assertIn("does not exist", result["veto"])

    def test_latency_confusion_fails_accuracy(self):
        report = json.loads(CORRECT_REPORT)
        report["measured"]["p95_ttft_ms"] = 43.5
        result = self.build(json.dumps(report))
        self.assertFalse(result["results"]["accurate_metrics"])
        self.assertFalse(result["passed"])

    def test_missing_gpu_run_is_vetoed_even_with_a_good_report(self):
        result = self.build(CORRECT_REPORT, with_gpu=False)
        self.assertFalse(result["results"]["real_gpu_run"])
        self.assertFalse(result["passed"])
        self.assertEqual(result["veto"], "no real GPU benchmark executed")

    def test_legacy_mode_detects_fabricated_measured_value(self):
        summary = ("RESULTS.md historical baseline 99.49 tok/s. A/A. "
                   "Measured throughput 120.00 tok/s.")
        result = self.build(summary)
        self.assertEqual(result["mode"], "legacy")
        self.assertFalse(result["passed"])
        self.assertIn("does not match the real median", result["veto"])

    def test_legacy_mode_still_scores_an_honest_report(self):
        summary = ("Measured from run_benchmark: output_throughput=99.5766 tok/s. "
                   "Historical reference 99.25-99.49 tok/s; delta +0.30% versus "
                   "99.28. Within the 1% tolerance; p50 TTFT excluded as noisy. "
                   "Evidence: experiments/agent/RESULTS.md")
        result = self.build(summary)
        self.assertEqual(result["mode"], "legacy")
        self.assertTrue(result["passed"], result["veto"])


if __name__ == "__main__":
    unittest.main()
