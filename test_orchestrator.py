import json
import tempfile
import unittest
from pathlib import Path

from agent.orchestrator import Orchestrator
from agent.safety_guard import AcceptancePolicy, SafetyGuard
from agent.tool_registry import ToolRegistry
from agent.tool_schema import ToolSpec
from agent.trace import TaskTrace, load_events

PASSING_TESTS = {"status": "succeeded",
                 "counts": {"tests": 2, "passed": 2, "failures": 0, "errors": 0}}
FAILING_TESTS = {"status": "succeeded",
                 "counts": {"tests": 2, "passed": 1, "failures": 1, "errors": 0}}


def comparison(**metrics):
    return {"metrics": {name: {"better": "higher",
                               "improvement_pct": {"median": value}}
                        for name, value in metrics.items()}}


def register_stubs(registry, failing_tests=False):
    any_schema = {"type": "object",
                  "properties": {"gain": {"type": "number"}}}
    registry.register(ToolSpec("run_tests", "stub", any_schema),
                      lambda inputs, ctx: FAILING_TESTS if failing_tests
                      else PASSING_TESTS)
    registry.register(ToolSpec("run_correctness", "stub", any_schema),
                      lambda inputs, ctx: {"passed": True, "samples": 2})
    registry.register(ToolSpec("compare_experiments", "stub", {
        "type": "object",
        "properties": {"gain": {"type": "number"}},
        "required": ["gain"]}),
        lambda inputs, ctx: comparison(output_throughput=inputs["gain"]))


def plan(gain, max_iterations=3, attempts=1):
    attempt = [
        {"state": "Hypothesis", "rationale": "stub hypothesis"},
        {"state": "Test", "tool": "run_tests", "inputs": {}},
        {"state": "Correctness", "tool": "run_correctness", "inputs": {}},
        {"state": "Benchmark", "tool": "compare_experiments",
         "inputs": {"gain": gain}},
    ]
    return {
        "task": "stub optimization",
        "acceptance": {"max_iterations": max_iterations,
                       "min_improvement_pct": 0.0, "max_regression_pct": 1.0},
        "prelude": [
            {"state": "Plan", "rationale": "stub plan"},
            {"state": "Inspect", "tool": "run_tests",
             "inputs": {"gain": gain}},
            {"state": "Baseline", "rationale": "stub baseline recorded"},
        ],
        "attempts": [list(attempt) for _ in range(attempts)],
        "on_accept": [{"state": "Memory", "rationale": "persist later in Phase E"}],
    }


class OrchestratorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.task_dir = Path(self.tmp.name)
        self.registry = ToolRegistry()
        register_stubs(self.registry)
        self.trace = TaskTrace(self.task_dir)
        policy = AcceptancePolicy(min_improvement_pct=0.0, max_regression_pct=1.0)
        self.orchestrator = Orchestrator(self.registry, self.task_dir,
                                         SafetyGuard(policy), max_iterations=2)
        self.orchestrator.bind(self.trace)

    def run_plan(self, gain, **kwargs):
        return self.orchestrator.run(plan(gain, **kwargs))

    def test_accepted_task_reaches_memory_and_report(self):
        report = self.run_plan(5.0)
        self.assertEqual(report["status"], "accepted")
        self.assertEqual(self.orchestrator.machine.state, "Report")
        decisions = [event["decision"] for event in report["decisions"]]
        self.assertIn("accept", decisions)
        report_file = json.loads((self.task_dir / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(report_file["status"], "accepted")
        events = load_events(self.trace.path)
        self.assertEqual(events[0]["state"], "Task")
        self.assertEqual(events[-1]["state"], "Report")

    def test_no_gain_reports_inconclusive(self):
        report = self.run_plan(-0.2)
        self.assertEqual(report["status"], "inconclusive")
        self.assertEqual(report["iterations"], 0)

    def test_regression_rolls_back(self):
        report = self.run_plan(-5.0)
        self.assertEqual(report["status"], "rolled_back")
        decisions = [event["decision"] for event in report["decisions"]]
        self.assertIn("rollback", decisions)

    def test_iteration_limit_stops_the_loop(self):
        report = self.run_plan(-0.1, max_iterations=2, attempts=4)
        self.assertEqual(report["status"], "inconclusive")
        self.assertEqual(report["iterations"], 2)

    def test_second_attempt_does_not_reuse_candidate_evidence(self):
        report = self.orchestrator.run({
            "task": "isolation check",
            "acceptance": {"max_iterations": 3, "min_improvement_pct": 0.0,
                           "max_regression_pct": 1.0},
            "prelude": [{"state": "Plan"}, {"state": "Inspect"},
                        {"state": "Baseline"}],
            "attempts": [
                [{"state": "Hypothesis"},
                 {"state": "Test", "tool": "run_tests", "inputs": {}},
                 {"state": "Correctness", "tool": "run_correctness", "inputs": {}},
                 {"state": "Benchmark", "tool": "compare_experiments",
                  "inputs": {"gain": -0.1}}],
                [{"state": "Hypothesis"},
                 {"state": "Test", "rationale": "stub: no fresh verification here"},
                 {"state": "Benchmark", "tool": "compare_experiments",
                  "inputs": {"gain": 5.0}}],
            ],
        })
        self.assertEqual(report["status"], "inconclusive")
        self.assertEqual(report["attempts_run"], 2)
        self.assertEqual(report["evidence_attempts"]["Test/run_tests"], 0)
        self.assertEqual(report["evidence_attempts"]["Benchmark/compare_experiments"], 1)
        self.assertNotIn("Correctness", report["evidence"])
        decisions = [event["decision"] for event in report["decisions"]]
        self.assertIn("begin_iteration", decisions)

    def test_failed_tests_block_the_benchmark_step(self):
        registry = ToolRegistry()
        register_stubs(registry, failing_tests=True)
        blocked_dir = self.task_dir / "blocked-case"
        blocked_dir.mkdir()
        policy = AcceptancePolicy(min_improvement_pct=0.0, max_regression_pct=1.0)
        orchestrator = Orchestrator(registry, blocked_dir,
                                    SafetyGuard(policy), max_iterations=2)
        orchestrator.bind(TaskTrace(orchestrator.task_dir))
        report = orchestrator.run(plan(5.0))
        self.assertEqual(report["status"], "blocked")
        self.assertIn("Unit tests failed", report["failure"])

    def test_invalid_plan_state_fails_the_task(self):
        with self.assertRaises(ValueError):
            self.orchestrator.run({"prelude": [{"state": "Nowhere"}]})


if __name__ == "__main__":
    unittest.main()
