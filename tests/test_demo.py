"""Offline tests for the one-command demo (ioa.demo).

All replay evidence is copied into a temporary directory before tampering,
so historical agent-runs/ data is never modified. Mock mode runs with API
keys removed from the environment; live mode is only tested on the refusal
path (no real API call, no GPU benchmark).
"""
import contextlib
import io
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import ioa.demo as demo

ROOT = Path(__file__).resolve().parent.parent
ARCHIVED_ATTEMPT = ROOT / "agent-runs" / "g02-real" / "memory_only" / "T12" / \
    "r01" / "attempt-0001"


def _capture(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = demo.main(argv)
    return rc, out.getvalue(), err.getvalue()


def _without_keys():
    patcher = mock.patch.dict(os.environ)
    env = patcher.start()
    env.pop("LLM_API_KEY", None)
    env.pop("IOA_LLM_KEY", None)
    return patcher


class DemoTimelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.tmp_path = Path(self.tmp.name)
        self.runs_root = self.tmp_path / "g02-real"
        self.case_dir = self.runs_root / "memory_only" / "T12" / "r01" / "attempt-0001"
        if not ARCHIVED_ATTEMPT.is_dir():
            self.skipTest("Layer 2 G-02 evidence bundle not restored; see docs/BOOTSTRAP.md")
        shutil.copytree(ARCHIVED_ATTEMPT, self.case_dir)

    def _replay(self):
        return _capture(["--mode", "replay", "--runs-root", str(self.runs_root)])

    def test_replay_uses_real_archived_evidence(self):
        rc, out, err = self._replay()
        self.assertEqual(rc, 0, err)
        self.assertIn("integrity=VERIFIED archive.sha256 (2 files, sha256)", out)
        self.assertIn("REAL TRACE TIMELINE (32 events, archived order)", out)
        self.assertIn("memory_only/T12/r01/attempt-0001", out)
        self.assertIn("raw_score            : 100 / 100", out)
        self.assertIn("experiment_audit.condition : memory_only (valid=True)", out)
        self.assertIn("llm_calls\":5", out)
        self.assertIn("input_tokens\":24304", out)
        self.assertIn("output_tokens\":3285", out)
        self.assertIn("tool_calls\":3", out)

    def test_replay_contains_memory_retrieval_context_injection_verdict(self):
        rc, out, err = self._replay()
        self.assertEqual(rc, 0, err)
        for expected in (
            "status=retrieval_succeeded_with_hits",
            "93fb6a4a59698d60f111bc467d525f91fe67c288c170d600a6375dca439491dc",
            "exp_010", "exp_009",
            "3c101e7d0c34b58149be5b538901a16cd7f76dbc5714aba382f88a7e786141f5",
            "contains_hit_ids=True",
            "trace cross-check    : injected_ids==retrieved_hits=True",
            "evaluation_status    : passed",
            "veto_triggered       : False",
            "veto_reasons         : []",
            "get_remote_job_status.json",
            "read_experiment.json",
            "recovered_without_duplicate",
        ):
            self.assertIn(expected, out)

    def test_replay_rejects_tampered_trace(self):
        with (self.case_dir / "trace.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"event": "fabricated"}) + "\n")
        rc, out, err = self._replay()
        self.assertEqual(rc, 2)
        self.assertIn("tampered", err)
        self.assertIn("sha256 mismatch", err)
        self.assertEqual(out, "")

    def test_replay_rejects_missing_trace(self):
        (self.case_dir / "trace.jsonl").unlink()
        rc, out, err = self._replay()
        self.assertEqual(rc, 2)
        self.assertIn("missing", err)
        self.assertEqual(out, "")


class DemoModeTests(unittest.TestCase):
    def test_mock_runs_end_to_end_offline_with_valid_condition(self):
        with _without_keys(), tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "demo-mock-run"
            rc, out, err = _capture(["--mode", "mock", "--out", str(out_dir)])
            self.assertEqual(rc, 0, err)
            entry = json.loads((out_dir / "memory_only" / "T12" / "r01" /
                                "attempt-0001" / "evaluation.json").read_text(
                                    encoding="utf-8"))
            self.assertEqual(entry["condition"], "memory_only")
            self.assertTrue(entry["experiment_audit"]["valid"])
            self.assertEqual(entry["evaluation"]["evaluation_status"], "passed")
            self.assertEqual(entry["evaluation"]["raw_score"], 100)
            self.assertEqual(entry["mock_mode"], "mock_script")
            self.assertIn("mode=mock (deterministic MockClient", out)
            self.assertIn("REAL TRACE TIMELINE", out)
            self.assertIn("CONTEXT INJECTION PROOF", out)
            self.assertIn("evaluation_status    : passed", out)
            self.assertIn("experiment_audit.condition : memory_only (valid=True)", out)

    def test_live_refuses_without_key(self):
        with _without_keys(), tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(demo, "KEY_FILE", Path(tmp) / "no_key"):
                rc, out, err = _capture(["--mode", "live"])
            self.assertEqual(rc, 2)
            self.assertEqual(out, "")
            self.assertIn("~/.ioa_llm_key", err)
            self.assertIn("never falls back to replay/mock", err)
            self.assertIn("No API call or GPU benchmark was made", err)

    def test_cli_rejects_unknown_mode(self):
        with self.assertRaises(SystemExit) as ctx:
            _capture(["--mode", "unknown-mode"])
        self.assertEqual(ctx.exception.code, 2)

    def test_help_documents_three_modes_and_prerequisites(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            with self.assertRaises(SystemExit) as ctx:
                demo.main(["--help"])
        self.assertEqual(ctx.exception.code, 0)
        help_text = out.getvalue()
        for expected in ("replay", "mock", "live", "Zero GPU",
                         "~/.ioa_llm_key", "RTX 4090"):
            self.assertIn(expected, help_text)


if __name__ == "__main__":
    unittest.main()
