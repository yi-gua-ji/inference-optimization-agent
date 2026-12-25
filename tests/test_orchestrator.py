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
        "memory": {"enabled": False},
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
                                         SafetyGuard(policy), max_iterations=2,
                                         memory={"enabled": False})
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
        self.assertEqual(report["attempts_run"], 2)
        self.assertEqual(report["iterations"], 1)

    def test_second_attempt_does_not_reuse_candidate_evidence(self):
        report = self.orchestrator.run({
            "task": "isolation check",
            "acceptance": {"max_iterations": 3, "min_improvement_pct": 0.0,
                           "max_regression_pct": 1.0},
            "memory": {"enabled": False},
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


MEMORY_SAVE_SCHEMA = {"type": "object", "properties": {
    **{name: {"type": "string"} for name in (
        "task_id", "experience_type", "task_type", "hardware", "model",
        "vllm_version", "symptom", "hypothesis", "action", "test_result",
        "correctness_result", "verdict", "failure_reason", "lesson",
        "verification_status", "db_path")},
    "attempt_id": {"type": "integer"},
    "workload": {"type": "object"}, "tags": {"type": "array"},
    "metrics": {"type": "array"}, "evidence": {"type": "array"}}}

MEMORY_SEARCH_SCHEMA = {"type": "object", "properties": {
    "task_type": {"type": "string"}, "tags": {"type": "array"},
    "top_k": {"type": "integer"}, "exclude_task_id": {"type": "string"},
    "model": {"type": "string"}, "hardware": {"type": "string"},
    "workload": {"type": "object"}, "vllm_version": {"type": "string"},
    "db_path": {"type": "string"}}}


def register_memory_stubs(registry, calls, save_error=None):
    def do_search(inputs, ctx):
        calls.append(("search", inputs))
        return {"results": [{"experience_id": "exp_007", "score": 0.45,
                             "lesson": "Small-sample p50 TTFT is unstable.",
                             "verification_status": "observed", "evidence": [],
                             "matched_fields": ["task_type"], "tags": ["ttft"],
                             "task_type": "acceptance_calibration", "hardware": None,
                             "model": None, "verdict": None, "workload": None}],
                "returned": 1}

    def do_save(inputs, ctx):
        calls.append(("save", inputs))
        if save_error:
            raise RuntimeError(save_error)
        return {"experience_id": "exp_099", "created": True}

    registry.register(ToolSpec("search_experience", "stub", MEMORY_SEARCH_SCHEMA),
                      do_search)
    registry.register(ToolSpec("save_experience", "stub", MEMORY_SAVE_SCHEMA),
                      do_save)


class MemoryIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.registry = ToolRegistry()
        register_stubs(self.registry)
        self.calls = []

    def build(self, memory_cfg, task_name="memory-task", memory_stubs=True):
        task_dir = Path(self.tmp.name) / task_name
        task_dir.mkdir()
        if memory_stubs:
            register_memory_stubs(self.registry, self.calls)
        orchestrator = Orchestrator(self.registry, task_dir,
                                    SafetyGuard(AcceptancePolicy()), max_iterations=2,
                                    memory=memory_cfg)
        orchestrator.bind(TaskTrace(task_dir))
        return orchestrator

    def test_retrieval_runs_before_attempts_and_save_after_verdict(self):
        memory_cfg = {"enabled": True, "retrieve": True, "save": True,
                      "query": {"task_type": "optimization_attempt", "tags": ["ttft"]},
                      "task_id": "mem-task", "hardware": "RTX 4090",
                      "model": "Qwen3-8B"}
        orchestrator = self.build(memory_cfg)
        report = orchestrator.run(plan(5.0))
        self.assertEqual(report["status"], "accepted")
        self.assertEqual(report["memory"]["retrieved"], 1)
        self.assertEqual(report["memory"]["saved"], ["exp_099"])
        self.assertEqual([kind for kind, _ in self.calls], ["search", "save"])
        search_inputs = self.calls[0][1]
        self.assertEqual(search_inputs["exclude_task_id"], "mem-task")
        self.assertEqual(search_inputs["top_k"], 5)
        save_record = self.calls[1][1]
        self.assertEqual(save_record["attempt_id"], 0)
        self.assertEqual(save_record["verdict"], "accept")
        self.assertEqual(save_record["verification_status"], "verified")
        self.assertEqual(save_record["task_id"], "mem-task")

    def test_memory_db_path_is_passed_to_retrieval(self):
        db = Path(self.tmp.name) / "custom.sqlite3"
        orchestrator = self.build({"enabled": True, "retrieve": True, "save": False,
                                   "db_path": str(db),
                                   "query": {"tags": ["ttft"]}})
        report = orchestrator.run(plan(5.0))
        self.assertEqual(report["status"], "accepted")
        self.assertEqual(self.calls[0][1].get("db_path"), str(db))

    def test_evidence_snapshot_hashes_are_immutable_and_archived(self):
        import hashlib
        memory_cfg = {"enabled": True, "retrieve": False, "save": True,
                      "task_id": "snap-task"}
        orchestrator = self.build(memory_cfg, task_name="snapshot-task")
        report = orchestrator.run(plan(5.0))
        self.assertEqual(report["status"], "accepted")
        snapshot = orchestrator.task_dir / "evidence" / "attempt-00"
        self.assertTrue(snapshot.is_dir())
        saved = self.calls[0]
        for item in saved[1]["evidence"]:
            frozen = orchestrator.task_dir / item["path"]
            self.assertTrue(frozen.is_file())
            self.assertEqual(hashlib.sha256(frozen.read_bytes()).hexdigest(),
                             item["sha256"])
        archive = orchestrator.task_dir / "archive.sha256"
        expected = hashlib.sha256(orchestrator.trace.path.read_bytes()).hexdigest()
        self.assertTrue(expected in archive.read_text(encoding="utf-8"))

    def test_memory_disabled_skips_retrieval_and_save(self):
        def forbidden(inputs, ctx):
            raise AssertionError("memory tool called while memory is disabled")

        self.registry.register(ToolSpec("search_experience", "stub",
                                        MEMORY_SEARCH_SCHEMA), forbidden)
        self.registry.register(ToolSpec("save_experience", "stub",
                                        MEMORY_SAVE_SCHEMA), forbidden)
        orchestrator = self.build({"enabled": False}, memory_stubs=False)
        report = orchestrator.run(plan(5.0))
        self.assertEqual(report["status"], "accepted")
        self.assertEqual(report["memory"], {"retrieved": 0, "saved": []})

    def test_memory_write_failure_keeps_the_verdict(self):
        task_dir = Path(self.tmp.name) / "failing-memory"
        task_dir.mkdir()
        calls = []
        register_memory_stubs(self.registry, calls, save_error="db locked")
        orchestrator = Orchestrator(self.registry, task_dir,
                                    SafetyGuard(AcceptancePolicy()), max_iterations=2,
                                    memory={"enabled": True, "save": True,
                                            "query": {"tags": ["ttft"]}})
        orchestrator.bind(TaskTrace(task_dir))
        report = orchestrator.run(plan(5.0))
        self.assertEqual(report["status"], "accepted")
        self.assertEqual(report["memory"]["saved"], [])
        decisions = [event["decision"] for event in report["decisions"]]
        self.assertIn("memory_save_failed", decisions)

    def test_failed_task_still_saves_an_experience(self):
        registry = ToolRegistry()
        register_stubs(registry, failing_tests=True)
        task_dir = Path(self.tmp.name) / "failed-memory"
        task_dir.mkdir()
        calls = []
        register_memory_stubs(registry, calls)
        broken = plan(5.0)
        broken["attempts"][0][1] = {"state": "Test", "tool": "run_tests",
                                    "inputs": {}}
        orchestrator = Orchestrator(registry, task_dir,
                                    SafetyGuard(AcceptancePolicy()), max_iterations=2,
                                    memory={"enabled": True, "save": True})
        orchestrator.bind(TaskTrace(task_dir))
        report = orchestrator.run(broken)
        self.assertEqual(report["status"], "blocked")
        self.assertEqual([kind for kind, _ in calls], ["save"])
        self.assertEqual(calls[0][1]["verdict"], "blocked")
        self.assertEqual(calls[0][1]["verification_status"], "observed")


if __name__ == "__main__":
    unittest.main()
