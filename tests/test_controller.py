import json
import tempfile
import unittest
from pathlib import Path

from agent.budget import Budget, BudgetExhausted
from agent.controller import AgentController
from agent.llm.base import LLMInvalidJSON
from agent.llm.mock_client import MockClient
from agent.llm.usage import UsageTracker
from agent.safety_guard import AcceptancePolicy, SafetyGuard
from agent.tool_registry import ToolRegistry
from agent.tool_schema import ToolSpec
from agent.trace import TaskTrace, load_events

from tests.test_orchestrator import register_memory_stubs, register_stubs


def decision(**fields):
    return json.dumps(fields)


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.registry = ToolRegistry()
        register_stubs(self.registry)
        self.calls = []
        register_memory_stubs(self.registry, self.calls)

    def build(self, script, task_name="dynamic-task", **controller_kwargs):
        task_dir = Path(self.tmp.name) / task_name
        task_dir.mkdir()
        llm = MockClient(script=script)
        controller = AgentController(self.registry, task_dir, llm, "stub task",
                                     guard=SafetyGuard(AcceptancePolicy()),
                                     **controller_kwargs)
        controller.orchestrator.bind(TaskTrace(task_dir))
        return controller

    def execute(self, script, **kwargs):
        controller = self.build(script, **kwargs)
        report = controller.run()
        return controller, report

    def test_full_decided_task_reaches_accept_and_finish(self):
        script = [
            decision(action="call_tool", state="Inspect", tool="run_tests",
                     inputs={"gain": 5.0}, rationale="warm up evidence"),
            decision(action="transition", state="Baseline"),
            decision(action="propose_hypothesis", hypothesis="stub hypothesis"),
            decision(action="call_tool", state="Test", tool="run_tests", inputs={}),
            decision(action="call_tool", state="Correctness", tool="run_correctness",
                     inputs={}),
            decision(action="call_tool", state="Benchmark",
                     tool="compare_experiments", inputs={"gain": 5.0}),
            decision(action="request_evaluation"),
            decision(action="finish", summary="accepted optimization"),
        ]
        controller, report = self.execute(script, memory={"enabled": True})
        self.assertEqual(report["status"], "accepted")
        self.assertEqual(report["memory"]["saved"], ["exp_099"])
        states = [event["state"] for event in load_events(controller.orchestrator.trace.path)]
        self.assertEqual(states[0], "Task")
        self.assertEqual(states[-1], "Report")
        decisions = [event["decision"] for event in report["decisions"]]
        self.assertIn("accept", decisions)

    def test_illegal_tool_call_is_fed_back_not_fatal(self):
        script = [
            decision(action="call_tool", tool="does_not_exist", inputs={}),
            decision(action="finish", summary="gave up on tools"),
        ]
        controller, report = self.execute(script)
        self.assertEqual(report["status"], "finished")
        decisions = [event["decision"] for event in report["decisions"]]
        self.assertIn("decision_rejected", decisions)
        # the rejection observation was fed back into the model context
        second_call = controller.llm.calls[1]
        self.assertIn("rejected", second_call["messages"][1]["content"])

    def test_invalid_json_is_retried_within_limit(self):
        script = [
            LLMInvalidJSON("not json"),
            decision(action="finish", summary="ok after retry"),
        ]
        controller, report = self.execute(script)
        self.assertEqual(report["status"], "finished")
        events = load_events(controller.orchestrator.trace.path)
        self.assertIn("decision_rejected", [event["decision"] for event in events
                                            if "decision" in event])

    def test_invalid_decisions_exhausting_budget_stop_the_task(self):
        script = [LLMInvalidJSON("bad1"), LLMInvalidJSON("bad2")]
        controller, report = self.execute(script, invalid_limit=1)
        self.assertEqual(report["status"], "invalid_decisions")
        self.assertIn("bad2", report["failure"])

    def test_llm_budget_exhaustion_stops_the_loop(self):
        script = [decision(action="propose_hypothesis", hypothesis="h")] * 3
        controller = self.build(script, budget=Budget(max_llm_calls=2))
        report = controller.run()
        self.assertEqual(report["status"], "budget_exhausted")
        self.assertEqual(controller.budget.llm_calls, 2)

    def test_tool_budget_only_denies_and_lets_the_model_finish(self):
        script = [
            decision(action="call_tool", state="Inspect", tool="run_tests",
                     inputs={"gain": 1.0}),
            decision(action="call_tool", state="Inspect", tool="run_tests",
                     inputs={"gain": 1.0}),
            decision(action="finish", summary="reporting with existing evidence"),
        ]
        controller = self.build(script, budget=Budget(max_tool_calls=1))
        report = controller.run()
        self.assertEqual(report["status"], "finished")
        self.assertEqual(controller.budget.tool_calls, 1)
        self.assertIn("tool budget exhausted", controller.history[-2]["observation"])

    def test_report_persists_summary_usage_and_models(self):
        from agent.llm.usage import UsageTracker
        script = [decision(action="finish", summary="all done")]
        task_dir = Path(self.tmp.name) / "persist-task"
        task_dir.mkdir()
        usage = UsageTracker()
        controller = AgentController(self.registry, task_dir,
                                     MockClient(script=script, usage=usage),
                                     "stub task", guard=SafetyGuard(AcceptancePolicy()),
                                     memory={"enabled": False}, usage=usage,
                                     model_requested="mock-model")
        controller.orchestrator.bind(TaskTrace(task_dir))
        report = controller.run()
        self.assertEqual(report["status"], "finished")
        self.assertEqual(report["final_summary"], "all done")
        self.assertEqual(report["model_requested"], "mock-model")
        self.assertEqual(report["model_actual"], "mock-model")
        self.assertEqual(report["llm_usage"]["llm_calls"], 1)
        self.assertIn("budget_usage", report)
        stored = json.loads((task_dir / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(stored["final_summary"], "all done")

    def test_iterate_isolates_candidate_evidence_between_attempts(self):
        script = [
            decision(action="call_tool", state="Inspect", tool="run_tests", inputs={}),
            decision(action="transition", state="Baseline"),
            decision(action="propose_hypothesis", hypothesis="first"),
            decision(action="call_tool", state="Test", tool="run_tests", inputs={}),
            decision(action="call_tool", state="Correctness", tool="run_correctness",
                     inputs={}),
            decision(action="call_tool", state="Benchmark",
                     tool="compare_experiments", inputs={"gain": -0.5}),
            decision(action="request_evaluation"),
            decision(action="propose_hypothesis", hypothesis="second"),
            decision(action="call_tool", state="Test", tool="run_tests", inputs={}),
            decision(action="call_tool", state="Correctness", tool="run_correctness",
                     inputs={}),
            decision(action="call_tool", state="Benchmark",
                     tool="compare_experiments", inputs={"gain": 5.0}),
            decision(action="request_evaluation"),
            decision(action="finish", summary="accepted on second attempt"),
        ]
        controller, report = self.execute(script)
        self.assertEqual(report["status"], "accepted")
        self.assertEqual(report["attempts_run"], 2)
        self.assertEqual(report["evidence_attempts"]["Benchmark/compare_experiments"], 1)

    def test_abort_action_ends_the_task(self):
        script = [decision(action="abort", reason="cannot proceed safely")]
        controller, report = self.execute(script)
        self.assertEqual(report["status"], "aborted")
        self.assertEqual(report["failure"], "cannot proceed safely")

    def test_tool_allowlist_blocks_other_tools(self):
        script = [
            decision(action="call_tool", tool="run_benchmark", inputs={}),
            decision(action="finish", summary="done"),
        ]
        controller, report = self.execute(script, allowed_tools=["run_tests"])
        self.assertEqual(report["status"], "finished")
        decisions = [event["decision"] for event in report["decisions"]]
        self.assertIn("decision_rejected", decisions)


if __name__ == "__main__":
    unittest.main()
