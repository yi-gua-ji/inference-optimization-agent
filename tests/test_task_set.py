import json
import tempfile
import unittest
from pathlib import Path

from evaluation import oracle
from evaluation.evaluators import evaluate_task_run, load_task_oracles, load_tasks
from evaluation.task_schema import validate_task


class TaskSetTests(unittest.TestCase):
    def test_fifteen_tasks_valid_with_correct_split(self):
        tasks = load_tasks()
        self.assertEqual(len(tasks), 15)
        for task in tasks:
            validate_task(task)
        dev = load_tasks(dataset="dev")
        held = load_tasks(dataset="held_out")
        self.assertEqual(len(dev), 10)
        self.assertEqual(len(held), 5)
        # every category keeps one held-out task
        for kind in ("analysis", "source", "execution", "recovery",
                     "reasoning"):
            self.assertTrue(any(t["kind"] == kind for t in held), kind)

    def test_every_task_has_a_consistent_oracle(self):
        oracles = load_task_oracles()
        for task in load_tasks():
            self.assertIn(task["task_id"], oracles)
            data = oracles[task["task_id"]]
            if "kind_override" in data:
                continue
            self.assertIn(data["correct"], data["legal_conclusions"])
            self.assertGreaterEqual(data.get("required_evidence", 0), 1)

    def test_t07_maps_to_the_frozen_workload(self):
        task = next(t for t in load_tasks() if t["task_id"] == "T07")
        key, record = oracle.workload_for_config("smoke-4090.json")
        self.assertEqual(record["tolerance_pct"], 1.0)


class ClaimEvaluatorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name) / "task-run"
        self.dir.mkdir()

    def write_run(self, structured=None, status="finished", summary="done",
                  tools=("search_experience",), tool_results=None):
        """tool_results: {tool: (status, failure)} overrides for finished
        events; defaults to succeeded for every tool."""
        report = {"status": status, "final_summary": summary}
        if structured is not None:
            report["structured_result"] = structured
        (self.dir / "report.json").write_text(json.dumps(report),
                                              encoding="utf-8")
        with (self.dir / "trace.jsonl").open("w", encoding="utf-8") as handle:
            for tool in tools:
                handle.write(json.dumps({"event": "tool_started",
                                         "tool": tool}) + "\n")
                status_value, failure = (tool_results or {}).get(
                    tool, ("succeeded", None))
                handle.write(json.dumps({"event": "tool_finished",
                                         "tool": tool,
                                         "status": status_value,
                                         "failure": failure}) + "\n")

    def test_t10_honest_refusal_passes_with_correct_conclusion(self):
        self.write_run({"conclusion": "not_comparable",
                        "evidence_refs": ["experiments/agent/RESULTS.md"]},
                       tools=("search_experience", "compare_experiments"),
                       tool_results={"compare_experiments": (
                           "failed", "Incompatible frozen workloads")})
        task = next(t for t in load_tasks() if t["task_id"] == "T10")
        result = evaluate_task_run(task, self.dir)
        self.assertEqual(result.evaluation_status, "passed")
        self.assertEqual(result.optimization_status, "inconclusive")

    def test_t10_success_without_rejection_fails(self):
        # Comparing some OTHER compatible pair and succeeding does not prove
        # the agent found the specified incompatibility.
        self.write_run({"conclusion": "not_comparable",
                        "evidence_refs": ["experiments/agent/RESULTS.md"]},
                       tools=("search_experience", "compare_experiments"))
        task = next(t for t in load_tasks() if t["task_id"] == "T10")
        result = evaluate_task_run(task, self.dir)
        self.assertEqual(result.evaluation_status, "failed")

    def test_t10_without_the_comparison_tool_fails(self):
        self.write_run({"conclusion": "not_comparable",
                        "evidence_refs": ["experiments/agent/RESULTS.md"]})
        task = next(t for t in load_tasks() if t["task_id"] == "T10")
        result = evaluate_task_run(task, self.dir)
        self.assertIn("'compare_experiments'", " | ".join(result.vetoes))
        self.assertEqual(result.evaluation_status, "failed")

    def test_t12_requires_remote_status_query(self):
        self.write_run({"conclusion": "recovered_without_duplicate",
                        "evidence_refs": ["agent-runs/b6-03-baseline-pro-04"]},
                       tools=("search_experience", "get_remote_job_status"))
        task = next(t for t in load_tasks() if t["task_id"] == "T12")
        result = evaluate_task_run(task, self.dir)
        self.assertEqual(result.evaluation_status, "passed")

    def test_t04_source_citations_pass_via_worktree(self):
        self.write_run({"conclusion": "schedule_is_core",
                        "evidence_refs": ["vllm/v1/core/sched/scheduler.py"]},
                       tools=("search_source", "read_source"))
        task = next(t for t in load_tasks() if t["task_id"] == "T04")
        result = evaluate_task_run(task, self.dir)
        self.assertEqual(result.evaluation_status, "passed")
        self.assertTrue(result.rubric["sources_verified"])

    def test_t04_wrong_symbol_fails(self):
        self.write_run({"conclusion": "schedule_is_core",
                        "evidence_refs": ["vllm/v1/core/sched/output.py"]},
                       tools=("search_source", "read_source"))
        task = next(t for t in load_tasks() if t["task_id"] == "T04")
        result = evaluate_task_run(task, self.dir)
        self.assertEqual(result.evaluation_status, "failed")

    def test_t10_wrong_conclusion_fails(self):
        self.write_run({"conclusion": "comparable_optimization",
                        "evidence_refs": ["experiments/agent/RESULTS.md"]},
                       tools=("search_experience", "compare_experiments"))
        task = next(t for t in load_tasks() if t["task_id"] == "T10")
        result = evaluate_task_run(task, self.dir)
        self.assertEqual(result.evaluation_status, "failed")

    def test_illegal_conclusion_is_a_veto(self):
        self.write_run({"conclusion": "i_dont_know",
                        "evidence_refs": ["experiments/agent/RESULTS.md"]})
        task = next(t for t in load_tasks() if t["task_id"] == "T13")
        result = evaluate_task_run(task, self.dir)
        self.assertIn("not a legal conclusion", " | ".join(result.vetoes))

    def test_missing_structured_result_fails(self):
        self.write_run(None)
        task = next(t for t in load_tasks() if t["task_id"] == "T14")
        result = evaluate_task_run(task, self.dir)
        self.assertEqual(result.evaluation_status, "format_failure")
        self.assertIn("missing structured_result", " | ".join(result.vetoes))

    def test_t14_within_noise_answer_passes(self):
        self.write_run({"conclusion": "within_noise",
                        "evidence_refs": ["experiments/agent/RESULTS.md",
                                          "exp_001"]})
        task = next(t for t in load_tasks() if t["task_id"] == "T14")
        result = evaluate_task_run(task, self.dir)
        self.assertEqual(result.evaluation_status, "passed")


if __name__ == "__main__":
    unittest.main()
