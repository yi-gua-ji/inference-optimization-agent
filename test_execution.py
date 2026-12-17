import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from agent.execution.base import REMOTE_TOOLS, RemoteExecutionError
from agent.execution.local_executor import LocalExecutor
from agent.execution.remote_worker import run_job
from agent.execution.ssh_executor import SshExecutor


class RecordingExecutor:
    def __init__(self):
        self.calls = []

    def execute(self, name, inputs, *, task_dir, trace, state, attempt=None):
        self.calls.append((name, inputs, state))
        return {"name": name}


def result_stdout(payload):
    return mock.Mock(returncode=0, stdout=json.dumps(payload))


class ExecutionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.task_dir = Path(self.tmp.name)

    def test_local_executor_uses_the_registry(self):
        calls = []

        class Registry:
            def dispatch(self, name, inputs, *, task_dir, trace, state):
                calls.append((name, inputs, state))
                return "ok"

        executor = LocalExecutor(Registry())
        self.assertEqual(executor.execute("echo", {}, task_dir=self.task_dir,
                                          trace=None, state="Test"), "ok")
        self.assertEqual(calls, [("echo", {}, "Test")])

    def test_non_remote_tools_stay_local(self):
        local = RecordingExecutor()
        executor = SshExecutor(registry=None, host="host", root="/remote",
                               local=local)
        result = executor.execute("search_source", {"query": "x"},
                                  task_dir=self.task_dir, trace=None, state="Inspect")
        self.assertEqual(result, {"name": "search_source"})
        self.assertEqual(local.calls, [("search_source", {"query": "x"}, "Inspect")])

    def test_remote_tool_success_roundtrip(self):
        payload = {"call_id": "c1", "tool": "run_tests", "status": "succeeded",
                   "result": {"status": "succeeded"}, "remote_dir": "/remote/runs"}
        outputs = [mock.Mock(returncode=0), mock.Mock(returncode=0),
                   result_stdout(payload), result_stdout(payload)]
        with mock.patch("agent.execution.ssh_executor.run_command",
                        side_effect=outputs) as run:
            executor = SshExecutor(registry=None, host="host", root="/remote",
                                   local=RecordingExecutor())
            result = executor.execute("run_tests", {}, task_dir=self.task_dir,
                                      trace=None, state="Test")
        self.assertEqual(result["status"], "succeeded")
        self.assertEqual(run.call_count, 4)
        artifact = json.loads((self.task_dir / "run_tests.json").read_text(encoding="utf-8"))
        self.assertEqual(artifact["tool"], "run_tests")

    def test_network_drop_with_existing_result_is_reported(self):
        payload = {"call_id": "c2", "tool": "run_benchmark", "status": "succeeded",
                   "result": {}}
        outputs = [mock.Mock(returncode=0), mock.Mock(returncode=0),
                   mock.Mock(returncode=255, stderr="", stdout=""),
                   result_stdout(payload)]
        with mock.patch("agent.execution.ssh_executor.run_command",
                        side_effect=outputs):
            executor = SshExecutor(registry=None, host="host", root="/remote",
                                   local=RecordingExecutor())
            # New semantics: a dropped connection with a fetchable result
            # returns the result instead of raising - the work is done and
            # the evidence is retrievable.
            result = executor.execute("run_benchmark", {}, task_dir=self.task_dir,
                                      trace=None, state="Benchmark")
        self.assertEqual(result["status"], "succeeded")
        self.assertEqual(result["call_id"], "c2")

    def test_unreachable_host_is_a_structured_error(self):
        outputs = [OSError("network down"), OSError("network down")]
        with mock.patch("agent.execution.ssh_executor.run_command",
                        side_effect=outputs):
            executor = SshExecutor(registry=None, host="host", root="/remote",
                                   local=RecordingExecutor())
            with self.assertRaises(RemoteExecutionError) as ctx:
                executor.execute("run_tests", {}, task_dir=self.task_dir,
                                 trace=None, state="Test")
        self.assertEqual(ctx.exception.status, "unreachable")
        self.assertTrue(ctx.exception.call_id)

    def test_timeout_is_a_structured_error(self):
        outputs = [mock.Mock(returncode=0), mock.Mock(returncode=0),
                   subprocess.TimeoutExpired("ssh", 10), OSError("gone")]
        with mock.patch("agent.execution.ssh_executor.run_command",
                        side_effect=outputs):
            executor = SshExecutor(registry=None, host="host", root="/remote",
                                   local=RecordingExecutor())
            with self.assertRaises(RemoteExecutionError) as ctx:
                executor.execute("run_tests", {}, task_dir=self.task_dir,
                                 trace=None, state="Test")
        self.assertEqual(ctx.exception.status, "timed_out")

    def test_worker_rejects_non_remote_tools(self):
        job = self.task_dir / "job.json"
        job.write_text(json.dumps({"call_id": "c3", "tool": "search_source",
                                   "inputs": {}}), encoding="utf-8")
        payload = run_job(job, self.task_dir)
        self.assertEqual(payload["status"], "rejected")
        recorded = json.loads((self.task_dir / "remote-jobs" / "c3.result.json")
                              .read_text(encoding="utf-8"))
        self.assertEqual(recorded["status"], "rejected")

    def test_worker_is_idempotent_for_existing_results(self):
        result_dir = self.task_dir / "remote-jobs"
        result_dir.mkdir()
        (result_dir / "c4.result.json").write_text(
            json.dumps({"call_id": "c4", "status": "succeeded", "result": {}}),
            encoding="utf-8")
        job = self.task_dir / "job.json"
        job.write_text(json.dumps({"call_id": "c4", "tool": "run_benchmark",
                                   "inputs": {}}), encoding="utf-8")
        payload = run_job(job, self.task_dir)
        self.assertEqual(payload["call_id"], "c4")
        self.assertEqual(payload, json.loads(
            (result_dir / "c4.result.json").read_text(encoding="utf-8")))

    def _fingerprint_path(self, tool, inputs, call_id, result_dir):
        from agent.execution.remote_worker import job_fingerprint
        digest = job_fingerprint({"tool": tool, "inputs": inputs,
                                  "task_id": self.task_dir.name})
        path = result_dir / f"fp-{digest}.json"
        path.write_text(json.dumps({"fingerprint": digest, "call_id": call_id}),
                        encoding="utf-8")
        return path

    def test_worker_reports_already_running_for_identical_content(self):
        result_dir = self.task_dir / "remote-jobs"
        result_dir.mkdir()
        inputs = {"config": "smoke.json"}
        self._fingerprint_path("run_benchmark", inputs, "c5", result_dir)
        (result_dir / "c5.state.json").write_text(
            json.dumps({"call_id": "c5", "status": "running"}), encoding="utf-8")
        job = self.task_dir / "job.json"
        job.write_text(json.dumps({"call_id": "c6", "tool": "run_benchmark",
                                   "inputs": inputs,
                                   "task_id": self.task_dir.name}),
                       encoding="utf-8")
        payload = run_job(job, self.task_dir)
        self.assertEqual(payload["status"], "already_running")
        self.assertEqual(payload["first_call_id"], "c5")
        self.assertFalse((result_dir / "c6.result.json").exists())

    def test_worker_reuses_result_of_identical_content(self):
        result_dir = self.task_dir / "remote-jobs"
        result_dir.mkdir()
        inputs = {"config": "smoke.json"}
        self._fingerprint_path("run_benchmark", inputs, "c7", result_dir)
        (result_dir / "c7.result.json").write_text(
            json.dumps({"call_id": "c7", "status": "succeeded", "result": {"n": 1}}),
            encoding="utf-8")
        job = self.task_dir / "job.json"
        job.write_text(json.dumps({"call_id": "c8", "tool": "run_benchmark",
                                   "inputs": inputs,
                                   "task_id": self.task_dir.name}),
                       encoding="utf-8")
        payload = run_job(job, self.task_dir)
        self.assertEqual(payload["call_id"], "c7")
        self.assertEqual(payload["result"], {"n": 1})

    def test_remote_policy_covers_gpu_tools(self):
        for name in ("run_tests", "run_benchmark", "run_profiler",
                     "run_correctness_collect"):
            self.assertIn(name, REMOTE_TOOLS)


if __name__ == "__main__":
    unittest.main()
