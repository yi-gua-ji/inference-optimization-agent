"""Phase D Skill 1 (Benchmark Result Interpretation) and Skill 3 (Correctness Regression) tests.

All execution happens on the GPU server under ~/experiments/inference-optimization-agent
via `source .venv/bin/activate && python3 -m unittest skills.test_skills_a -v`.
Uses real archived runs/ and correctness captures; no fabricated GPU results.
"""
import json
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ioa.compare import METRICS, compare, load_run  # noqa: E402
from skills.benchmark_result_interpretation import run_skill as interpret_skill  # noqa: E402
from skills.correctness_regression import run_skill as correctness_skill  # noqa: E402

try:
    import jsonschema
except ImportError:
    jsonschema = None


BENCH_DIR = ROOT / "skills/benchmark_result_interpretation"
CORR_DIR = ROOT / "skills/correctness_regression"
POLICY = ROOT / "evaluation/acceptance_policy_v2.json"
REF1 = ROOT / "acceptance-runs/weekend-20261218/correctness/ref-1"
PATCH002 = ROOT / "acceptance-runs/c4-08-patch002-l4/l2-model"
ARCHIVED_C407 = ROOT / "acceptance-runs/c4-07-noop-formal-v1/l2-model/compare_formal.json"
DATASET = ROOT / "experiments/correctness/cases.jsonl"
AA_SUMMARY = ROOT / "weekend/aa_weekend_summary.json"


def _validate(skill_dir, branch, instance):
    schema = json.loads((skill_dir / "schema.json").read_text(encoding="utf-8"))
    sub = {"$defs": schema["$defs"], "$ref": f"#/$defs/{branch}"}
    if jsonschema is not None:
        jsonschema.validate(instance, sub)
    else:
        skill_mod = interpret_skill if skill_dir == BENCH_DIR else correctness_skill
        skill_mod.validate(instance, branch)
    return instance


def _find_real_outside_noise_pair():
    """Find a real compatible pair in runs/ exceeding 3 * frozen A/A MAD."""
    policy = json.loads(POLICY.read_text(encoding="utf-8"))
    mad = interpret_skill._load_bands(policy)["output_throughput"]
    higher = interpret_skill.higher_better(policy)
    loaded = []
    for folder in sorted((ROOT / "runs").iterdir()):
        if not (folder / "manifest.json").exists():
            continue
        try:
            meta, medians = load_run(folder)
        except (OSError, KeyError, ValueError):
            continue
        if meta.get("workload") and medians.get("output_throughput"):
            loaded.append((folder, meta, medians))
    for i, (left, lm, lmed) in enumerate(loaded):
        key = interpret_skill._load_key(lm["config"])
        if key not in mad:
            continue
        for right, rm, rmed in loaded[i + 1:]:
            try:
                delta = compare((lm, lmed), (rm, rmed))
            except ValueError:
                continue
            signed = delta["output_throughput"] if "output_throughput" in higher else -delta["output_throughput"]
            if abs(signed) > 3 * mad[key]:
                return str(left.relative_to(ROOT)), str(right.relative_to(ROOT)), signed, 3 * mad[key]
    return None


class BenchmarkInterpretationSkillTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.example = json.loads((BENCH_DIR / "example.json").read_text(encoding="utf-8"))
        cls.example_output = json.loads((BENCH_DIR / "example_output.json").read_text(encoding="utf-8"))
        cls.result = interpret_skill.interpret(cls.example)
        cls.summary = json.loads(AA_SUMMARY.read_text(encoding="utf-8"))

    def test_schema_validation_for_input_and_output(self):
        _validate(BENCH_DIR, "input", self.example)
        _validate(BENCH_DIR, "output", self.result)
        _validate(BENCH_DIR, "output", self.example_output)
        with self.assertRaises(Exception):
            _validate(BENCH_DIR, "input", {"baseline": "runs/a", "candidate": "runs/b", "confidence": 1.5})
        with self.assertRaises(Exception):
            _validate(BENCH_DIR, "input", {"baseline": "runs/a", "candidate": "runs/b", "unexpected": 1})
        with self.assertRaises(Exception):
            _validate(BENCH_DIR, "input", {"baseline": "runs/a"})
        self.assertEqual(interpret_skill.interpret({"baseline": "runs/a"})["status"], "INVALID_INPUT")

    def test_real_archived_aa_interpretation(self):
        self.assertEqual(self.result["status"], "FLOW_CHECK_ONLY_NOT_PERFORMANCE_CLAIM")
        self.assertEqual(self.result["policy_version"], "v2-frozen-20261224")
        self.assertEqual(set(self.result["metric_deltas"]), set(METRICS))
        self.assertEqual(self.example_output["status"], self.result["status"])
        for delta in self.result["metric_deltas"].values():
            self.assertIn(delta["direction"], ("higher", "lower"))
            self.assertIsInstance(delta["signed_improvement_pct"], float)
        self.assertTrue(all(Path(p).is_file() for p in self.result["evidence_paths"]))
        self.assertIn("compare.load_run", self.result["tool_attribution"])
        self.assertIn("performance_comparison.compare_experiments", self.result["tool_attribution"])

    def test_direction_aware_sign_matches_real_tool(self):
        base, cand = (interpret_skill.resolve_path(self.example[k]) for k in ("baseline", "candidate"))
        raw = compare(load_run(base)[:2], load_run(cand)[:2])
        for metric in METRICS:
            row = self.result["metric_deltas"][metric]
            self.assertAlmostEqual(row["raw_change_pct"], raw[metric], places=3)
            expected = raw[metric] if row["direction"] == "higher" else -raw[metric]
            self.assertAlmostEqual(row["signed_improvement_pct"], expected, places=3)

    def test_incompatible_workload_and_reused_dirs_refused(self):
        p1 = self.summary["loads"]["l1"]["pairs"][0]
        p3 = self.summary["loads"]["l3"]["pairs"][0]
        bad = interpret_skill.interpret({"pairs": [[p1["arm_a_run_dir"], p3["arm_a_run_dir"]]]})
        self.assertEqual(bad["status"], "INCOMPATIBLE_INPUT")
        self.assertIn("INCOMPATIBLE_WORKLOAD", bad["reason_codes"])
        reused = interpret_skill.interpret({"pairs": [[self.example["baseline"], self.example["candidate"]],
                                                     [self.example["baseline"], self.example["candidate"]]]})
        self.assertEqual(reused["status"], "INCOMPATIBLE_INPUT")
        self.assertIn("REUSED_RAW_MEASUREMENTS", reused["reason_codes"])

    def test_16_request_flow_check_and_no_significance(self):
        self.assertEqual(self.result["sample_adequacy"]["status"], "FLOW_CHECK_ONLY")
        self.assertEqual(self.result["sample_adequacy"]["min_requests_per_round"], 16)
        self.assertIn("FLOW_CHECK_ONLY_NOT_PERFORMANCE_CLAIM", self.result["reason_codes"])
        self.assertFalse(self.result["significance"]["claimed"])
        self.assertIn("NO_INDEPENDENT_PAIRS_FOR_SIGNIFICANCE", self.result["reason_codes"])
        independent = interpret_skill.interpret(dict(self.example, independent_pairs=True))
        self.assertFalse(independent["significance"]["claimed"])
        self.assertEqual(independent["significance"]["interval_status"], "insufficient_pairs")

    def test_noise_band_classification_within_and_outside(self):
        band = self.result["noise_band_check"]
        self.assertEqual(band["load_id"], "l1")
        self.assertTrue(band["all_within_noise_band"])
        self.assertEqual(band["metrics"]["output_throughput"]["frozen_aa_mad_pct"], 0.126)
        self.assertEqual(band["metrics"]["output_throughput"]["three_mad_band_pct"], 0.378)
        self.assertEqual(band["metrics"]["p99_tpot_ms"]["three_mad_band_pct"], 0.888)
        outside = _find_real_outside_noise_pair()
        self.assertIsNotNone(outside, "Expected at least one real archived pair outside frozen A/A band")
        left, right, signed, limit = outside
        result = interpret_skill.interpret({"baseline": left, "candidate": right})
        self.assertEqual(result["noise_band_check"]["metrics"]["output_throughput"]["classification"],
                         "outside_noise_band")
        self.assertGreater(abs(result["noise_band_check"]["metrics"]["output_throughput"]["signed_improvement_pct"]),
                           limit)
        self.assertNotIn("WITHIN_AA_NOISE_BAND:output_throughput", result["reason_codes"])

    def test_self_test_cli(self):
        proc = subprocess.run(
            [sys.executable, str(BENCH_DIR / "run_skill.py"), "--self-test"],
            cwd=ROOT, capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertTrue(payload["self_test_passed"])
        self.assertTrue(all(payload["checks"].values()))


class CorrectnessRegressionSkillTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.example = json.loads((CORR_DIR / "example.json").read_text(encoding="utf-8"))
        cls.example_output = json.loads((CORR_DIR / "example_output.json").read_text(encoding="utf-8"))
        cls.result = correctness_skill.analyze(cls.example)

    def test_schema_validation_for_input_and_output(self):
        _validate(CORR_DIR, "input", self.example)
        _validate(CORR_DIR, "output", self.result)
        _validate(CORR_DIR, "output", self.example_output)
        with self.assertRaises(Exception):
            _validate(CORR_DIR, "input", {"baseline": "a", "candidate": "b", "max_logprob_delta": -1})
        with self.assertRaises(Exception):
            _validate(CORR_DIR, "input", {"baseline": "a", "candidate": "b", "dataset_sha256": "short"})
        self.assertIn("INPUT_SCHEMA_VALIDATION_FAILED",
                      correctness_skill.analyze({"candidate": "x", "unknown": 1})["reason_codes"])

    def test_real_capture_comparison_and_checks(self):
        self.assertEqual(self.result["status"], "PASS")
        self.assertTrue(self.result["passed"])
        self.assertEqual(self.result["mode"], "offline")
        report = self.result["comparison"]
        self.assertTrue(report["passed"])
        self.assertEqual(report["samples"], 100)
        self.assertEqual(report["token_mismatch_requests"], 0)
        self.assertEqual(report["max_matched_logprob_delta"], 0.0)
        self.assertEqual(self.example_output["comparison"]["samples"], report["samples"])
        self.assertTrue(self.result["checks"]["dataset_sha256"]["ok"])
        self.assertEqual(self.result["checks"]["dataset_sha256"]["computed"],
                         correctness_skill.sha256(DATASET))
        for side in ("baseline_capture", "candidate_capture"):
            for check in ("sample_ids", "token_ids", "logprobs", "finish_reason"):
                self.assertTrue(self.result["checks"][side][check]["ok"], (side, check))
        self.assertTrue(all(Path(p).is_file() for p in self.result["evidence_paths"]))

    def test_archived_report_mode(self):
        result = correctness_skill.analyze({"candidate": str(ARCHIVED_C407.parent.relative_to(ROOT))})
        self.assertEqual(result["mode"], "archived_report")
        self.assertEqual(result["comparison"]["source"], str(ARCHIVED_C407))
        self.assertEqual(result["passed"], bool(json.loads(ARCHIVED_C407.read_text(encoding="utf-8"))["all_passed"]))
        self.assertTrue(result["warnings"])

    def test_incompatible_captures_fail(self):
        other = ROOT / "acceptance-runs/c4-05a/L2/collect-a"
        result = correctness_skill.analyze({
            "baseline": str(REF1.relative_to(ROOT)),
            "candidate": str(other.relative_to(ROOT)),
            "max_logprob_delta": 0.0,
        })
        self.assertFalse(result["passed"])
        self.assertEqual(result["status"], "FAIL")
        self.assertIn("INCOMPATIBLE_CAPTURES", result["reason_codes"])

    def test_fault_injection_detects_all_six(self):
        faults = self.result["fault_injection_check"]
        self.assertEqual(faults["status"], "ALL_FAULTS_DETECTED")
        self.assertTrue(faults["all_detected"])
        self.assertEqual(faults["fault_count"], 6)
        self.assertEqual(set(faults["faults"]),
                         {"truncate", "replace_token", "lost_request",
                          "early_stop", "logprob", "swapped_outputs"})
        self.assertTrue(all(row["detected"] for row in faults["faults"].values()))
        self.assertIn("ALL_SIX_FAULTS_DETECTED", self.result["reason_codes"])

    def test_pre_collection_validation_blocks_bad_sha_and_model(self):
        blocked = correctness_skill.analyze({
            "dataset": "experiments/correctness/cases.jsonl",
            "dataset_sha256": "0" * 64,
            "model": "models/NonexistentModel",
            "baseline": str(REF1.relative_to(ROOT)),
            "collect": True,
            "collect_output": "agent-runs/skill-test-should-not-collect",
        })
        self.assertEqual(blocked["status"], "COLLECTION_BLOCKED")
        self.assertFalse(blocked["passed"])
        self.assertIn("DATASET_SHA256_MISMATCH", blocked["reason_codes"])
        self.assertIn("COLLECTION_BLOCKED_BY_VALIDATION", blocked["reason_codes"])
        self.assertFalse(blocked["checks"]["model_identity"]["ok"])

    def test_self_test_cli(self):
        proc = subprocess.run(
            [sys.executable, str(CORR_DIR / "run_skill.py"), "--self-test"],
            cwd=ROOT, capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertTrue(payload["self_test_passed"])
        self.assertTrue(all(payload["checks"].values()))


if __name__ == "__main__":
    unittest.main()
