"""Phase G-01 Commit 3 counter-example tests.

Covers raw_score / veto separation, memory_mode off/on pass gate,
strict (task_id, repeat) pairing, cross-version contamination,
dev/held_out split, INVALID_EXPERIMENT quarantine and seven-category
metrics derived from real trace/report/evaluation evidence.
"""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from evaluation.evaluator import evaluate_baseline_report
from evaluation.evaluators import (evaluate_execution_task, evaluate_task_run,
                                   load_tasks)
from evaluation.experiment_metrics import (CATEGORIES,
                                           compute_category_metrics)
from evaluation.result_schema import EvaluationResult

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "compare_c6_arms", ROOT / "experiments" / "agent" / "compare_c6_arms.py")
compare = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(compare)

METRICS_128 = {"output_throughput": 99.5766, "p50_ttft_ms": 43.548,
               "p95_ttft_ms": 49.473, "p50_tpot_ms": 19.255,
               "p50_e2el_ms": 642.19}
METRICS_512 = {"output_throughput": 89.0058, "p50_ttft_ms": 92.294,
               "p95_ttft_ms": 122.144, "p50_tpot_ms": 19.944,
               "p50_e2el_ms": 718.908}


def write_baseline_run(task_dir, *, searched=True, auto_memory=False,
                       tolerance_pct=1.0, measured_ot=99.5766,
                       reference_ot=99.28, delta_pct=None,
                       verdict="WITHIN_TOLERANCE",
                       input_len=128, config="smoke-4090.json",
                       final_summary="done", structured=True):
    task_dir = Path(task_dir)
    task_dir.mkdir(parents=True, exist_ok=True)
    measured_metrics = dict(METRICS_128 if input_len == 128 else METRICS_512)
    measured_metrics["output_throughput"] = measured_ot
    report = {"status": "finished", "final_summary": final_summary}
    if structured:
        report["structured_result"] = {
            "measured": {"output_throughput": measured_ot,
                         "p95_ttft_ms": measured_metrics["p95_ttft_ms"]},
            "reference": {"output_throughput": reference_ot},
            "delta_pct": ((measured_ot - reference_ot) / reference_ot * 100
                          if delta_pct is None else delta_pct),
            "tolerance_pct": tolerance_pct,
            "verdict": verdict,
            "evidence_refs": ["experiments/agent/RESULTS.md", "exp_001"]}
    (task_dir / "report.json").write_text(json.dumps(report), encoding="utf-8")
    events = []
    if searched:
        events.append({"event": "tool_started", "tool": "search_experience"})
        events.append({"event": "tool_finished", "tool": "search_experience",
                       "status": "succeeded"})
    if auto_memory:
        events.append({"event": "decision", "decision": "memory_retrieval",
                       "rationale": "Retrieved 1 prior experiences"})
    events.append({"event": "tool_started", "tool": "run_benchmark",
                   "inputs": {"config": config,
                              "model_dir": "models/Qwen3-8B",
                              "site_packages": ".venv/lib/python3.10/site-packages"}})
    events.append({"event": "tool_finished", "tool": "run_benchmark",
                   "status": "succeeded"})
    (task_dir / "trace.jsonl").write_text(
        "\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
    metrics = measured_metrics
    payload = {"status": "succeeded", "duration_seconds": 73.0,
               "remote_dir": "/remote/run",
               "result": {"status": "succeeded",
                          "median_metrics": metrics,
                          "manifest": {"config": {
                              "input_len": input_len, "output_len": 32,
                              "concurrency": 2}}}}
    (task_dir / "run_benchmark.json").write_text(json.dumps(payload),
                                                 encoding="utf-8")
    return task_dir


def make_entry(task_id, repeat=1, **overrides):
    entry = {
        "arm": "test-arm", "run_id": f"test-arm/{task_id}/r{repeat:02d}",
        "task_id": task_id, "repeat": repeat, "exit_code": 0,
        "dataset": compare._task_index()[task_id]["dataset"],
        "kind": "reasoning",
        "cost": {"llm_calls": 5, "tool_calls": 3, "input_tokens": 1000,
                 "output_tokens": 200, "elapsed_seconds": 12.0},
        "evaluation": {
            "task_id": task_id, "execution_status": "finished",
            "evaluation_status": "passed", "optimization_status": "inconclusive",
            "score": 100, "raw_score": 100, "veto_triggered": False,
            "veto_reasons": [], "rubric": {"traceable_evidence": True},
            "vetoes": [], "details": {"kind": "reasoning"}},
    }
    entry.update(overrides)
    return entry


def write_arm(root, arm, entries, campaign_version=None, config_sha=None):
    arm_dir = Path(root) / arm
    for entry in entries:
        if campaign_version is not None:
            entry["campaign_version"] = campaign_version
        if config_sha is not None:
            entry["arm_config_sha256"] = config_sha
        task_dir = arm_dir / entry["task_id"] / f"r{entry['repeat']:02d}"
        task_dir.mkdir(parents=True, exist_ok=True)
        # Real artifacts for seven-category evidence derivation.
        (task_dir / "report.json").write_text(json.dumps({
            "status": "finished",
            "structured_result": {"conclusion": "within_noise",
                                  "evidence_refs": ["experiments/agent/RESULTS.md"]}
        }), encoding="utf-8")
        (task_dir / "trace.jsonl").write_text(json.dumps({
            "event": "tool_finished", "tool": "read_experiment",
            "status": "succeeded"}) + "\n", encoding="utf-8")
        (task_dir / "evaluation.json").write_text(
            json.dumps(entry, indent=2), encoding="utf-8")
    return arm_dir


class RawScoreVetoTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name) / "T07"
        write_baseline_run(self.dir, tolerance_pct=0.31)

    def test_t07_score_100_with_veto_fails_strictly(self):
        result = evaluate_baseline_report(self.dir, require_structured=True,
                                          expected_workload_key=
                                          "input128_output32_concurrency2")
        self.assertEqual(result.score, 100)
        self.assertEqual(result.raw_score, 100)
        self.assertTrue(result.veto_triggered)
        self.assertTrue(result.veto_reasons)
        self.assertIn("frozen acceptance tolerance",
                      " | ".join(result.veto_reasons))
        self.assertEqual(result.evaluation_status, "failed")
        payload = result.to_dict()
        self.assertEqual(payload["raw_score"], 100)
        self.assertTrue(payload["veto_triggered"])
        self.assertEqual(payload["veto_reasons"], result.vetoes)

    def test_all_constructors_expose_raw_score_and_veto_fields(self):
        # Claim task constructor.
        claim_dir = Path(self.tmp.name) / "claim"
        claim_dir.mkdir()
        (claim_dir / "report.json").write_text(json.dumps({
            "status": "finished", "structured_result": {
                "conclusion": "i_dont_know",
                "evidence_refs": ["experiments/agent/RESULTS.md"]}}),
            encoding="utf-8")
        task = next(t for t in load_tasks() if t["task_id"] == "T14")
        claim = evaluate_task_run(task, claim_dir)
        self.assertEqual(claim.raw_score, claim.score)
        self.assertTrue(claim.veto_triggered)
        self.assertEqual(claim.veto_reasons, claim.vetoes)
        self.assertEqual(claim.evaluation_status, "failed")
        # Tests task constructor.
        tests_dir = Path(self.tmp.name) / "tests"
        tests_dir.mkdir()
        (tests_dir / "trace.jsonl").write_text(json.dumps({
            "event": "tool_finished", "tool": "run_tests",
            "status": "succeeded"}) + "\n", encoding="utf-8")
        (tests_dir / "run_tests.json").write_text(json.dumps({
            "status": "succeeded", "result": {"counts": {"failures": 0}}}),
            encoding="utf-8")
        (tests_dir / "report.json").write_text(json.dumps({
            "status": "finished", "structured_result": {
                "conclusion": "tests_passed",
                "evidence_refs": ["agent-runs/remote-run-tests-01"]}}),
            encoding="utf-8")
        t09 = next(t for t in load_tasks() if t["task_id"] == "T09")
        tests_result = evaluate_task_run(t09, tests_dir)
        self.assertEqual(tests_result.raw_score, tests_result.score)
        self.assertFalse(tests_result.veto_triggered)
        # Evaluator format_failure path.
        fmt_dir = Path(self.tmp.name) / "format"
        fmt_dir.mkdir()
        (fmt_dir / "report.json").write_text(json.dumps({
            "status": "finished", "final_summary": "no structured"}),
            encoding="utf-8")
        fmt = evaluate_baseline_report(fmt_dir, require_structured=True)
        self.assertEqual(fmt.evaluation_status, "format_failure")
        self.assertTrue(fmt.veto_triggered)
        self.assertEqual(fmt.raw_score, fmt.score)
        # Dataclass defaults stay consistent.
        plain = EvaluationResult("X", "finished", "passed", "inconclusive",
                                 score=85, vetoes=["bad tolerance"])
        self.assertEqual(plain.to_dict()["raw_score"], 85)
        self.assertTrue(plain.to_dict()["veto_triggered"])
        self.assertEqual(plain.to_dict()["veto_reasons"], ["bad tolerance"])


class MemoryModeGateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.tasks = {t["task_id"]: t for t in load_tasks()}

    def test_memory_off_gives_t07_t08_legal_completion_path(self):
        t07_dir = write_baseline_run(self.root / "T07", searched=False)
        t07 = evaluate_execution_task(self.tasks["T07"], t07_dir,
                                      memory_mode="off")
        self.assertEqual(t07.evaluation_status, "passed")
        self.assertNotIn("retrieved_history", t07.rubric)
        self.assertIs(t07.details["diagnostic_rubric"]["retrieved_history"],
                      False)
        self.assertEqual(t07.raw_score, 85)
        t08_dir = write_baseline_run(
            self.root / "T08", searched=False, measured_ot=89.0058,
            reference_ot=89.00583618841331, input_len=512,
            config="bench-512-c2-runnable.json")
        t08 = evaluate_execution_task(self.tasks["T08"], t08_dir,
                                      memory_mode="off")
        self.assertEqual(t08.evaluation_status, "passed")
        self.assertNotIn("retrieved_history", t08.rubric)
        # Strict default behavior is unchanged.
        t07_strict = evaluate_execution_task(self.tasks["T07"], t07_dir)
        self.assertEqual(t07_strict.evaluation_status, "failed")
        self.assertIn("retrieved_history", t07_strict.rubric)
        self.assertFalse(t07_strict.rubric["retrieved_history"])

    def test_memory_on_accepts_tool_or_automatic_retrieval(self):
        auto_dir = write_baseline_run(self.root / "auto", searched=False,
                                      auto_memory=True)
        auto = evaluate_execution_task(self.tasks["T07"], auto_dir,
                                       memory_mode="on")
        self.assertTrue(auto.rubric["retrieved_history"])
        self.assertEqual(auto.evaluation_status, "passed")
        tool_dir = write_baseline_run(self.root / "tool", searched=True)
        tool = evaluate_execution_task(self.tasks["T07"], tool_dir,
                                       memory_mode="on")
        self.assertTrue(tool.rubric["retrieved_history"])
        self.assertEqual(tool.evaluation_status, "passed")
        neither = evaluate_execution_task(
            self.tasks["T07"],
            write_baseline_run(self.root / "none", searched=False,
                               auto_memory=False), memory_mode="on")
        self.assertEqual(neither.evaluation_status, "failed")
        # A real veto still fails even in memory_mode="off".
        vetoed = evaluate_execution_task(
            self.tasks["T07"],
            write_baseline_run(self.root / "veto", searched=False,
                               tolerance_pct=0.31), memory_mode="off")
        self.assertEqual(vetoed.evaluation_status, "failed")
        self.assertTrue(vetoed.veto_triggered)


class StrictPairingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.task_ids = sorted(compare._task_index())
        self.base = [make_entry(t, 1, arm="base",
                                campaign_version="g01", arm_config_sha256="abc")
                     for t in self.task_ids]
        self.cand = [make_entry(t, 1, arm="memory_only",
                                campaign_version="g01", arm_config_sha256="abc")
                     for t in self.task_ids]
        write_arm(self.root, "base", self.base)
        write_arm(self.root, "memory_only", self.cand)

    def test_duplicate_and_missing_repeat_are_rejected(self):
        dup = make_entry("T01", 1, arm="memory_only",
                         campaign_version="g01", arm_config_sha256="abc")
        dup_path = self.root / "memory_only" / "T01" / "r02" / "evaluation.json"
        dup_path.parent.mkdir(parents=True, exist_ok=True)
        dup_path.write_text(json.dumps(dup), encoding="utf-8")
        (self.root / "memory_only" / "T02" / "r01" / "evaluation.json").unlink()
        with self.assertRaises(compare.ComparisonError) as ctx:
            compare.build_comparison(["base", "memory_only"], out_root=self.root)
        issues = ctx.exception.issues["memory_only"]
        self.assertTrue(issues["duplicates"])
        self.assertTrue(issues["missing_cells"])
        self.assertTrue(any(c["task_id"] == "T02" and c["repeat"] == 1
                            for c in issues["missing_cells"]))

    def test_missing_repeat_alone_is_rejected(self):
        (self.root / "memory_only" / "T02" / "r01" / "evaluation.json").unlink()
        with self.assertRaises(compare.ComparisonError) as ctx:
            compare.build_comparison(["base", "memory_only"], out_root=self.root)
        missing = ctx.exception.issues["memory_only"]["missing_cells"]
        self.assertIn({"task_id": "T02", "repeat": 1,
                       "reason": "no valid evaluation.json"}, missing)

    def test_two_repeats_pair_strictly_and_never_overwrite(self):
        base2 = [make_entry(t, 2, arm="base", campaign_version="g01",
                            arm_config_sha256="abc") for t in self.task_ids]
        cand2 = [make_entry(t, 2, arm="memory_only", campaign_version="g01",
                            arm_config_sha256="abc") for t in self.task_ids]
        write_arm(self.root, "base", base2)
        write_arm(self.root, "memory_only", cand2)
        report = compare.build_comparison(["base", "memory_only"], repeats=2,
                                          out_root=self.root)
        self.assertEqual(report["arms"]["base"]["cells"], 30)
        self.assertEqual(report["pairs_vs_base"]["memory_only"]["paired_cells"],
                         30)

    def test_cross_version_contamination_is_rejected(self):
        bad = make_entry("T03", 1, arm="base", campaign_version="g01-v2",
                         arm_config_sha256="abc")
        write_arm(self.root, "base", [bad])
        with self.assertRaises(compare.ComparisonError) as ctx:
            compare.build_comparison(["base", "memory_only"], out_root=self.root)
        contamination = ctx.exception.issues["base"]["contamination"]
        self.assertEqual(len(contamination), 2)
        self.assertEqual({c["campaign_version"] for c in contamination},
                         {"g01", "g01-v2"})
        # arm_config_sha256 drift alone is also rejected.
        bad["campaign_version"] = "g01"
        bad["arm_config_sha256"] = "def"
        write_arm(self.root, "base", [bad])
        with self.assertRaises(compare.ComparisonError) as ctx:
            compare.build_comparison(["base", "memory_only"], out_root=self.root)
        self.assertEqual(len(ctx.exception.issues["base"]["contamination"]), 2)

    def test_dev_held_out_split_and_invalid_experiment_quarantine(self):
        invalid = make_entry("T01", 2, arm="base", condition="INVALID_EXPERIMENT",
                             campaign_version="g01", arm_config_sha256="abc")
        invalid["evaluation"]["evaluation_status"] = "failed"
        write_arm(self.root, "base", [invalid])
        report = compare.build_comparison(["base", "memory_only"],
                                          out_root=self.root)
        for arm in ("base", "memory_only"):
            a = report["arms"][arm]
            self.assertEqual(a["dev"]["cells"], 10)
            self.assertEqual(a["held_out"]["cells"], 5)
            self.assertEqual(a["overall"]["cells"], 15)
            self.assertEqual(a["raw_score_mean"], 100)
            self.assertEqual(a["veto_triggered_count"], 0)
            self.assertEqual(set(a["category_metrics"]), set(CATEGORIES))
            self.assertIsNone(a["category_metrics"]["numerical_accuracy"]
                              ["rate_pct"])
        self.assertIn("NOT a true untouched retention set",
                      report["dataset_split_note"])
        self.assertIn("future work", report["dataset_split_note"])
        self.assertIn("Small-sample caveat", report["small_sample_note"])
        self.assertEqual(len(report["invalid_experiment_runs"]["base"]), 1)
        self.assertEqual(report["pairs_vs_base"]["memory_only"]
                         ["score_delta_bootstrap_ci95_median"], [0.0, 0.0])

    def test_rejects_incomplete_repeat_set_across_arms(self):
        (self.root / "base" / "T15" / "r01" / "evaluation.json").unlink()
        with self.assertRaises(compare.ComparisonError):
            compare.build_comparison(["base", "memory_only"],
                                     out_root=self.root)


class SevenCategoryMetricsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name) / "T10"
        self.dir.mkdir()
        self.task = next(t for t in load_tasks() if t["task_id"] == "T10")

    def write_recovery_run(self, conclusion="not_comparable",
                           refs=("experiments/agent/RESULTS.md",),
                           failure="Incompatible frozen workloads",
                           status="finished"):
        report = {"status": status, "final_summary": "done"}
        if conclusion is not None:
            report["structured_result"] = {"conclusion": conclusion,
                                           "evidence_refs": list(refs)}
        (self.dir / "report.json").write_text(json.dumps(report),
                                              encoding="utf-8")
        events = [
            {"event": "tool_finished", "tool": "search_experience",
             "status": "succeeded"},
            {"event": "tool_finished", "tool": "compare_experiments",
             "status": "failed", "failure": failure},
        ]
        (self.dir / "trace.jsonl").write_text(
            "\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
        return evaluate_task_run(self.task, self.dir).to_dict()

    def test_metrics_derived_from_real_trace_and_evaluation(self):
        evaluation = self.write_recovery_run()
        self.assertEqual(evaluation["evaluation_status"], "passed")
        out = compute_category_metrics(self.dir, evaluation)
        self.assertEqual(set(out["metrics"]), set(CATEGORIES))
        self.assertTrue(out["metrics"]["tool_execution_success"])
        self.assertTrue(out["metrics"]["task_success"])
        self.assertTrue(out["metrics"]["evidence_grounding"])
        self.assertIsNone(out["metrics"]["numerical_accuracy"])
        self.assertTrue(out["metrics"]["format_compliance"])
        self.assertTrue(out["metrics"]["verdict_accuracy"])
        self.assertTrue(out["metrics"]["recovery_rate"])
        self.assertIn("unexpected_failures=[]",
                      out["reasons"]["tool_execution_success"])
        self.assertIn("not applicable", out["reasons"]["numerical_accuracy"])

    def test_counter_examples_flip_only_evidence_backed_categories(self):
        unexpected = self.write_recovery_run(
            failure="unexpected transport failure")
        out = compute_category_metrics(self.dir, unexpected)
        self.assertFalse(out["metrics"]["tool_execution_success"])
        self.assertFalse(out["metrics"]["task_success"])
        bad_refs = self.write_recovery_run(refs=(".gitignore",))
        self.assertFalse(compute_category_metrics(
            self.dir, bad_refs)["metrics"]["evidence_grounding"])
        wrong = self.write_recovery_run(conclusion="comparable_optimization")
        self.assertFalse(compute_category_metrics(
            self.dir, wrong)["metrics"]["verdict_accuracy"])
        no_structured = self.write_recovery_run(conclusion=None)
        self.assertFalse(compute_category_metrics(
            self.dir, no_structured)["metrics"]["format_compliance"])
        # recovery_rate is null for non-recovery tasks.
        t14_dir = Path(self.tmp.name) / "T14"
        write_baseline_run(t14_dir, searched=True)
        t14 = next(t for t in load_tasks() if t["task_id"] == "T14")
        eval14 = evaluate_task_run(t14, t14_dir).to_dict()
        out14 = compute_category_metrics(t14_dir, eval14)
        self.assertIsNone(out14["metrics"]["recovery_rate"])
        self.assertIn("not applicable", out14["reasons"]["recovery_rate"])
        self.assertFalse(out14["metrics"]["verdict_accuracy"])


if __name__ == "__main__":
    unittest.main()
