import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path, PurePosixPath

from ioa.agent_runtime import Trace, benchmark_command, run_benchmark


class AgentRuntimeTests(unittest.TestCase):
    def test_docker_command_does_not_mount_workspace_or_expose_ports(self):
        cmd = benchmark_command("task", "sha256:test", 0, 1000, 1000,
                                PurePosixPath("/jobs/task"), PurePosixPath("/deps-host"),
                                PurePosixPath("/model-host"))
        self.assertEqual(cmd[cmd.index("--network") + 1], "none")
        self.assertEqual(cmd[cmd.index("--user") + 1], "1000:1000")
        self.assertIn("--read-only", cmd)
        self.assertNotIn("--privileged", cmd)
        self.assertNotIn("--publish", cmd)
        self.assertEqual([cmd[i + 1] for i, arg in enumerate(cmd) if arg == "--mount"], [
            "type=bind,src=/jobs/task/inputs,dst=/tool,readonly",
            "type=bind,src=/deps-host,dst=/deps,readonly",
            "type=bind,src=/model-host,dst=/model,readonly",
            "type=bind,src=/jobs/task/artifacts,dst=/job/runs",
        ])

    def test_missing_model_records_failed_tool(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            trace = Trace(folder)
            status, result, failure = run_benchmark(
                Namespace(model_dir=folder / "missing", site_packages=folder,
                          config=folder / "config.json", gpu=0), folder, trace,
            )
            self.assertEqual(status, "failed")
            self.assertIsNone(result)
            self.assertIn("missing", failure)
            event = json.loads(trace.path.read_text().splitlines()[-1])
            self.assertEqual(event["tool"], "run_benchmark")
            self.assertEqual(event["status"], "failed")
            self.assertIsNone(event["exit_code"])
