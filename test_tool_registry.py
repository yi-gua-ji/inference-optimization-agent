import json
import os
import tempfile
import unittest
from pathlib import Path

from agent.tool_registry import ToolRegistry, default_registry
from agent.tool_schema import ToolSpec
from agent.trace import TaskTrace, load_events


def echo(inputs, ctx):
    return {"echo": inputs}


def boom(inputs, ctx):
    raise RuntimeError("exploded")


SPEC_ECHO = ToolSpec("echo", "returns inputs", {
    "type": "object",
    "properties": {"value": {"type": "integer"}},
    "required": ["value"]})
SPEC_BOOM = ToolSpec("boom", "always fails", {"type": "object", "properties": {}})
SPEC_GPU = ToolSpec("host_gated", "posix only",
                    {"type": "object", "properties": {}}, requires_posix=True)


class ToolRegistryTests(unittest.TestCase):
    def setUp(self):
        self.registry = ToolRegistry()
        self.registry.register(SPEC_ECHO, echo)
        self.registry.register(SPEC_BOOM, boom)
        self.registry.register(SPEC_GPU, echo)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.task_dir = Path(self.tmp.name)
        self.trace = TaskTrace(self.task_dir)

    def test_dispatch_records_success_and_artifact(self):
        result = self.registry.dispatch("echo", {"value": 2}, task_dir=self.task_dir,
                                        trace=self.trace, state="Inspect")
        self.assertEqual(result, {"echo": {"value": 2}})
        artifact = json.loads((self.task_dir / "echo.json").read_text(encoding="utf-8"))
        self.assertEqual(artifact, {"echo": {"value": 2}})
        events = load_events(self.trace.path)
        self.assertEqual([event["event"] for event in events],
                         ["tool_started", "tool_finished"])
        self.assertEqual(events[1]["status"], "succeeded")

    def test_unknown_tool_is_rejected(self):
        with self.assertRaises(ValueError):
            self.registry.dispatch("missing", {}, task_dir=self.task_dir,
                                   trace=self.trace, state="Inspect")

    def test_invalid_inputs_are_rejected_and_traced(self):
        with self.assertRaises(ValueError):
            self.registry.dispatch("echo", {"value": "two"}, task_dir=self.task_dir,
                                   trace=self.trace, state="Inspect")
        self.assertEqual(load_events(self.trace.path)[-1]["status"], "rejected")

    def test_failures_are_traced(self):
        with self.assertRaises(RuntimeError):
            self.registry.dispatch("boom", {}, task_dir=self.task_dir,
                                   trace=self.trace, state="Test")
        event = load_events(self.trace.path)[-1]
        self.assertEqual(event["status"], "failed")
        self.assertIn("exploded", event["failure"])

    @unittest.skipIf(os.name == "posix", "a posix host may run the gated tool")
    def test_posix_gated_tool_is_refused_on_windows(self):
        with self.assertRaises(RuntimeError):
            self.registry.dispatch("host_gated", {}, task_dir=self.task_dir,
                                   trace=self.trace, state="Test")

    def test_duplicate_registration_is_rejected(self):
        with self.assertRaises(ValueError):
            self.registry.register(SPEC_ECHO, echo)

    def test_memory_tools_roundtrip(self):
        registry = default_registry()
        db = self.task_dir / "memory.sqlite3"
        saved = self.registry.dispatch("save_experience", {
            "task_id": "t1", "task_type": "acceptance_calibration", "lesson": "Lesson.",
            "experience_type": "performance", "tags": ["throughput"],
            "db_path": str(db)},
            task_dir=self.task_dir, trace=self.trace, state="Memory")
        self.assertTrue(saved["created"])
        self.assertEqual(saved["experience_id"], "exp_001")
        found = self.registry.dispatch("search_experience", {
            "task_type": "acceptance_calibration", "tags": ["throughput"],
            "db_path": str(db)},
            task_dir=self.task_dir, trace=self.trace, state="Plan")
        self.assertEqual(found["results"][0]["lesson"], "Lesson.")
        self.assertEqual(found["results"][0]["evidence"], [])


if __name__ == "__main__":
    unittest.main()
