"""Tests for Phase D Skills 3 and 4 (real evidence on chunge only).

Run on chunge under ~/experiments/inference-optimization-agent:
    source .venv/bin/activate
    python3 -m unittest skills.test_skills_b -v
    python3 -m unittest discover -q
"""
import csv
import importlib.util
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


S3 = _load("ioa_skill3", ROOT / "skills" / "gpu_profiling_analysis" / "run_skill.py")
S4 = _load("ioa_skill4", ROOT / "skills" / "inference_bottleneck_diagnosis" / "run_skill.py")


def _example(skill):
    return json.loads((ROOT / "skills" / skill / "example.json").read_text(encoding="utf-8"))


def _example_output(skill):
    return json.loads((ROOT / "skills" / skill / "example_output.json").read_text(encoding="utf-8"))


class Skill3SchemaTests(unittest.TestCase):
    def test_input_and_output_schema_validation(self):
        data = S3.validate_input(_example("gpu_profiling_analysis"))
        self.assertEqual(data["mode"], "schedule")
        with self.assertRaises(S3.SchemaValidationError):
            S3.validate_input({"skill": "gpu_profiling_analysis", "mode": "unknown"})
        with self.assertRaises(S3.SchemaValidationError):
            S3.validate_input({"skill": "gpu_profiling_analysis", "mode": "schedule",
                               "stats_csv": "x"})
        with self.assertRaises(S3.SchemaValidationError):
            S3.validate_input({**_example("gpu_profiling_analysis"), "unexpected": 1})
        broken = dict(_example_output("gpu_profiling_analysis"))
        del broken["claim_status"]
        with self.assertRaises(S3.SchemaValidationError):
            S3.validate_instance(broken, S3.SCHEMA["output_schema"])


class Skill3RealEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = _example("gpu_profiling_analysis")
        cls.result = S3.analyze_schedule(
            cls.data["stats_csv"], cls.data["validation_json"], cls.data["summary_json"],
            top_n=cls.data["top_n"], comparison_root=cls.data["comparison_root"],
            review_md=cls.data["review_md"], run_dir=cls.data["run_dir"])

    def test_schedule_real_mixed_r3_columns_and_values(self):
        S3.validate_instance(self.result, S3.SCHEMA["output_schema"])
        self.assertEqual(self.result["measurement_class"],
                         "cprofile_instrumented_diagnostic_only")
        self.assertEqual(self.result["summary"]["scenario"], "mixed")
        self.assertEqual(self.result["summary"]["validation"]["valid_iterations"], 150)
        self.assertEqual(self.result["summary"]["validation"]["scheduled_requests"], 19200)
        self.assertEqual(self.result["summary"]["validation"]["scheduled_tokens"], 1228800)
        required = ("function_name", "source_file", "line_number", "ncalls", "tottime",
                    "cumtime", "callers", "time_per_call", "time_per_request",
                    "pct_of_schedule_time")
        with (ROOT / self.data["stats_csv"]).open(encoding="utf-8-sig", newline="") as handle:
            csv_rows = list(csv.DictReader(handle))
        top = self.result["hotspots"][0]
        self.assertEqual(top["function_name"], csv_rows[0]["function_name"])
        self.assertEqual(top["source_file"], csv_rows[0]["source_file"])
        self.assertEqual(top["line_number"], int(csv_rows[0]["line_number"]))
        self.assertEqual(top["ncalls"], int(csv_rows[0]["ncalls"]))
        self.assertAlmostEqual(top["tottime"], float(csv_rows[0]["tottime_s"]))
        self.assertAlmostEqual(top["cumtime"], float(csv_rows[0]["cumtime_s"]))
        self.assertEqual(top["callers"], json.loads(csv_rows[0]["callers"]))
        self.assertAlmostEqual(top["time_per_call"], float(csv_rows[0]["time_per_call_s"]))
        self.assertAlmostEqual(top["time_per_request"], float(csv_rows[0]["time_per_request_s"]))
        self.assertAlmostEqual(top["pct_of_schedule_time"],
                               float(csv_rows[0]["pct_of_schedule_time"]))
        for row in self.result["hotspots"]:
            for key in required:
                self.assertIn(key, row)

    def test_overhead_separation_and_no_speedup_claim(self):
        overhead = self.result["overhead_separation"]
        self.assertTrue(overhead["formal_measurement_separate"])
        self.assertTrue(any("cProfile instruments every Python call" in n
                            for n in overhead["notes"]))
        self.assertTrue(any("formal performance measurement" in n
                            for n in overhead["notes"]))
        # Uniform 1.5 us/call indicator exceeds schedule cumtime here; must not be
        # presented as a percentage share.
        self.assertIsNone(overhead["estimated_profiler_overhead_pct"])
        self.assertIn(">100%", overhead["overhead_assumption"])
        self.assertEqual(self.result["claim_status"]["measured_speedup_pct"], None)
        self.assertIn("not_a_speedup_measurement", self.result["claim_status"]["status"])

    def test_attribution_distortion_detected_from_real_cross_scenario_data(self):
        flagged = self.result["attribution_distortion"]["flagged_rows"]
        self.assertEqual(len(flagged), 1)
        self.assertIn("single_type_kv_cache_manager.py:59", flagged[0]["location"])
        self.assertAlmostEqual(flagged[0]["share_pct"], 26.241, places=3)
        # Recompute the ratio from the real decode/prefill stats.csv files.
        ratios = []
        for scenario in ("decode_r1", "prefill_r1"):
            path = ROOT / "experiments" / "profiling-v2" / scenario / scenario.split("_")[0] / "stats.csv"
            with path.open(encoding="utf-8-sig", newline="") as handle:
                row = next(r for r in csv.DictReader(handle)
                           if r["function_name"] == "get_num_blocks_to_allocate"
                           and r["source_file"].endswith("single_type_kv_cache_manager.py"))
            ratios.append(float(row["tottime_s"]) / int(row["ncalls"]) * 1e6)
        mixed_us = 0.15563115 / 19200 * 1e6
        self.assertAlmostEqual(mixed_us / min(ratios), 10.30, places=1)
        self.assertIn("10.30x", flagged[0]["reason"])
        self.assertTrue(self.result["attribution_distortion"]["review_citations"])
        # schedule() has 2x requests/step in mixed, so its per-call increase is
        # expected work, not attribution distortion.
        self.assertFalse(next(h["distortion_flag"] for h in self.result["hotspots"]
                              if h["function_name"] == "schedule"))

    def test_nsys_real_capture_via_summarize_profile(self):
        result = S3.analyze_nsys("agent-runs/profile-128-02/capture.sqlite",
                                 "ioa-benchmark:run-1")
        S3.validate_instance(result, S3.SCHEMA["output_schema"])
        self.assertEqual(result["provenance"]["tool"], "profile_report.summarize_profile")
        self.assertGreater(result["summary"]["kernel_count"], 100000)
        self.assertGreater(result["summary"]["cumulative_kernel_ms"], 0)
        self.assertIn("0", result["summary"]["devices"])
        self.assertIsNone(result["claim_status"]["measured_speedup_pct"])
        self.assertEqual(result["measurement_class"],
                         "formal_gpu_kernel_activity_inside_one_nvtx_range")
        self.assertIn("not E2E latency", " ".join(result["overhead_separation"]["notes"]))

    def test_self_test_on_all_archived_artifacts(self):
        report = S3.run_self_test()
        self.assertEqual(report["status"], "passed")
        self.assertEqual(len(report["checks"]), 10)
        self.assertTrue(all(c["status"] == "passed" for c in report["checks"]))
        self.assertEqual(len(report["distorted_detections"]), 3)
        self.assertEqual(report["unmeasured_speedup_claims"], 0)


class Skill4RealEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = _example("inference_bottleneck_diagnosis")
        cls.result = S4.diagnose(cls.data)

    def test_schema_validation(self):
        S4.validate_instance(self.result, S4.SCHEMA["output_schema"])
        with self.assertRaises(S4.SchemaValidationError):
            S4.validate_instance({**_example("inference_bottleneck_diagnosis"),
                                  "skill": "wrong"}, S4.SCHEMA["input_schema"])
        with self.assertRaises(S4.SchemaValidationError):
            S4.validate_instance({**_example("inference_bottleneck_diagnosis"),
                                  "extra": 1}, S4.SCHEMA["input_schema"])

    def test_source_location_resolution_real_pinned_file(self):
        loc = self.result["source_location"]
        self.assertEqual(loc["commit"], "01efc7ef781391e744ed08c3292817a773d654e6")
        self.assertEqual(loc["path"], "vllm/v1/core/single_type_kv_cache_manager.py")
        self.assertEqual(loc["line"], 59)
        self.assertEqual(loc["file_sha256"], loc["archive_member_sha256"])
        self.assertEqual(loc["archive_pax_commit"], loc["commit"])
        self.assertEqual(loc["lines"][3]["line"], 59)
        self.assertIn("def get_num_blocks_to_allocate",
                      loc["lines"][3]["text"])  # start = 59 - 3 = 56
        self.assertTrue(all(h["source_location"] is not None or h["source_file"].startswith("~")
                            for h in self.result["hypotheses"]))

    def test_source_worktree_commit_guard(self):
        other = Path("/home/ycg/tools/git-repo")
        if not (other / ".git").is_dir():
            self.skipTest("no non-pinned git repo available for commit guard test")
        with self.assertRaises(S4.EvidenceError):
            S4.resolve_source_location(
                {"function_name": "get_num_blocks_to_allocate",
                 "source_file": "/tmp/micro-src/vllm/v1/core/single_type_kv_cache_manager.py",
                 "line_number": 59},
                {**self.data, "source_worktree": str(other)})

    def test_h1_scaling_comparison_against_unprofiled_wall_baseline(self):
        model = json.loads((ROOT / self.data["scaling_model"]).read_text(encoding="utf-8"))
        pooled = model["pooled"]
        scaling = self.result["scaling_model_comparison"]
        self.assertEqual(scaling["pooled"]["r2"], pooled["r2"])
        self.assertEqual(scaling["requests_per_schedule"], 128.0)
        self.assertAlmostEqual(scaling["predicted_schedule_us"],
                               pooled["alpha_us"] + pooled["beta_us_per_request"] * 128, places=3)
        self.assertEqual(scaling["unprofiled_wall_baseline_us"], 1116.3)
        self.assertEqual(scaling["measured_cprofile_inflation_x"], 3.51)
        self.assertAlmostEqual(scaling["computed_cprofile_inflation_x"], 3.542, places=3)
        self.assertTrue(scaling["extrapolation_warning"])
        self.assertGreater(scaling["h1_tolerance_pct"], 0)
        self.assertIn(scaling["status"],
                      ("consistent_with_H1_within_tolerance", "deviates_from_H1"))
        # Decode (N=64) is inside the fitted range; verify from real files, no hard-coded verdict.
        decode = S4.diagnose({**self.data, "run_dir": "experiments/profiling-v2/decode_r3",
                              "scenario": "decode",
                              "stats_csv": "experiments/profiling-v2/decode_r3/decode/stats.csv",
                              "validation_json": "experiments/profiling-v2/decode_r3/decode/validation.json",
                              "summary_json": "experiments/profiling-v2/decode_r3/summary.json"})
        self.assertEqual(decode["scaling_model_comparison"]["requests_per_schedule"], 64.0)
        self.assertFalse(decode["scaling_model_comparison"]["extrapolation_warning"])
        self.assertEqual(decode["scaling_model_comparison"]["unprofiled_wall_baseline_us"], 433.8)

    def test_real_skill3_summary_integration_and_verification_plan(self):
        skill3_out = _example_output("gpu_profiling_analysis")
        with self.assertRaises(S4.SchemaValidationError):
            S4.validate_instance(skill3_out, S4.SCHEMA["output_schema"])
        integrated = S4.diagnose({**self.data, "profiling_summary":
                                  "skills/gpu_profiling_analysis/example_output.json"})
        self.assertEqual([h["function_name"] for h in integrated["hypotheses"]],
                         [h["function_name"] for h in self.result["hypotheses"]])
        policy = json.loads((ROOT / self.data["policy"]).read_text(encoding="utf-8"))
        self.assertEqual(self.result["policy_reference"]["policy_version"],
                         policy["policy_version"])
        self.assertEqual(self.result["policy_reference"]["min_e2e_gain_pct"],
                         policy["min_e2e_gain_pct"])
        for hypothesis in self.result["hypotheses"]:
            self.assertEqual(hypothesis["claim_status"], "hypothesis_unverified_no_measured_ab")
            self.assertEqual(hypothesis["structural_vs_measured"],
                             "structural_upper_bound_only")
            self.assertTrue(hypothesis["evidence_paths"])
            tools = [step["tool"] for step in hypothesis["verification_plan"]]
            self.assertTrue(any("scheduler_tests.py" in t for t in tools))
            self.assertTrue(any("correctness.py" in t for t in tools))
            self.assertTrue(any("bench.py" in t for t in tools))

    def test_upper_bounds_and_share_rejection_discipline(self):
        bounds = S4.parse_f01_review_bounds(self.data["review_md"])
        self.assertEqual(bounds["popleft_n"]["upper_bound_pct"], 2.0)
        self.assertEqual(bounds["popleft_n"]["risk"], "medium")
        self.assertEqual(bounds["_make_cached_request_data"]["upper_bound_pct"], 6.0)
        self.assertEqual(bounds["_make_cached_request_data"]["scope"], "decode")
        rejected = {r["function_name"] for r in self.result["rejected_share_only"]}
        self.assertIn("get_num_blocks_to_allocate", rejected)
        distorted = self.result["claim_enforcement"]["distorted_rows"]
        self.assertEqual(len(distorted), 1)
        self.assertIn("single_type_kv_cache_manager.py:59", distorted[0]["location"])
        # Distorted and unestablished upper bounds must never be shown as numeric wins.
        for h in self.result["hypotheses"]:
            if h["distortion_flag"]:
                self.assertIsNone(h["estimated_upper_bound_pct"])

    def test_unmeasured_speedup_claim_rejection(self):
        with self.assertRaises(S4.UnmeasuredSpeedupClaimError) as ctx:
            S4.diagnose({**self.data, "claimed_speedup_pct": 12.5})
        self.assertEqual(ctx.exception.code, "UNMEASURED_SPEEDUP_CLAIM_REJECTED")
        with self.assertRaises(S4.UnmeasuredSpeedupClaimError):
            S4.reject_unmeasured_speedup_claims(self.data,
                                                {"speedup_pct": 8.0})
        report = S4.run_self_test()
        self.assertEqual(report["status"], "passed")
        self.assertTrue(all(c["status"] == "passed" for c in report["checks"]))

    def test_example_outputs_match_fresh_real_regeneration(self):
        s3 = S3.analyze_schedule(
            *(_example("gpu_profiling_analysis")[k] for k in
              ("stats_csv", "validation_json", "summary_json")),
            top_n=10, comparison_root="experiments/profiling-v2",
            review_md="experiments/analysis/f01-hotspot-review.md",
            run_dir="experiments/profiling-v2/mixed_r3")
        self.assertEqual(s3, _example_output("gpu_profiling_analysis"))
        self.assertEqual(S4.diagnose(self.data), _example_output("inference_bottleneck_diagnosis"))


if __name__ == "__main__":
    unittest.main()
