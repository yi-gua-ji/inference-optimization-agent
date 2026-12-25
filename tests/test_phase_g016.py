"""Counter-example tests for Phase G-01.6 reliability hardening.

Commit 1 (P0-1 + P0-2): execution_mode frozen identity, dual mode campaign
blocks, live source_manifest.json validation, mode-bound resume evidence and
formal statistics. Commit 2 (P0-3 + P1): attempt isolation, immutable ledger,
long-run safeguards and COMPLETED gating. No real API calls are made.
"""
import hashlib
import json
import os
import shutil
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from experiments.agent import (
    compare_c6_arms, phase_g_audit as audit, run_c6_flash_eval as driver,
    run_g02,
)
from experiments.agent.phase_g_audit import (
    CAMPAIGN_MANIFEST_PATH, EXECUTION_MODES, EXPECTED_ARMS,
    SOURCE_MANIFEST_PATH, build_source_manifest, git_head_commit,
    identity_violations, load_manifest, mode_manifest, validate_manifest,
    verify_resume_evidence,
)
from tests.test_phase_g_audit import make_clean_run

MANIFEST = load_manifest(CAMPAIGN_MANIFEST_PATH)
MOCK_MANIFEST = mode_manifest(MANIFEST, "mock")
REAL_MANIFEST = mode_manifest(MANIFEST, "real")
ROOT = Path(__file__).resolve().parent.parent
# Windows is editing-only: the live frozen source tree (and chunge-only files)
# only exists on chunge. Skip live-source validation tests there.
CHUNGE_SOURCE_READY = (
    build_source_manifest(ROOT)["source_manifest_sha256"]
    == MANIFEST["source_manifest_sha256"])
CHUNGE_ONLY = unittest.skipUnless(
    CHUNGE_SOURCE_READY, "chunge-only: live frozen source tree required")


def _write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8")


def _sha256_tree(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(root).rglob("*")) if p.is_file()}


def _entry(spec, manifest, **overrides):
    mode = manifest["execution_mode"]
    entry = {
        "campaign_id": manifest["campaign_id"],
        "campaign_version": manifest["campaign_version"],
        "git_commit": manifest["git_commit"],
        "execution_mode": mode,
        "source_manifest_sha256": manifest["source_manifest_sha256"],
        "arm_config_sha256": manifest["arm_config_sha256"][spec["arm"]],
        "legacy_version_fields_missing": False,
        "arm": spec["arm"], "run_id": spec["run_id"],
        "task_id": spec["task_id"], "repeat": spec["repeat"],
        "condition": spec["arm"],
        "experiment_audit": {"valid": True, "condition": spec["arm"],
                             "violations": []},
        "evaluation": {"evaluation_status": "passed", "score": 100},
        "cost": {"input_tokens": 1000, "output_tokens": 200,
                 "llm_calls": 1, "tool_calls": 0, "wall_seconds": 1.0},
        "mock_mode": "mock_script" if mode == "mock" else None,
        "mock_script": "mock-scripts/T01.json" if mode == "mock" else None,
    }
    entry.update(overrides)
    return entry


def _populate(out_root, manifest, runs=180):
    out_root = Path(out_root)
    entries = []
    for spec in manifest["task_order"][:runs]:
        run_dir = out_root / spec["run_id"]
        entry = _entry(spec, manifest)
        _write_json(run_dir / "evaluation.json", entry)
        _write_json(run_dir / "repeat_summary.json", {
            "execution_mode": manifest["execution_mode"],
            "campaign_id": manifest["campaign_id"],
            "mock_mode": entry["mock_mode"],
            "run_id": spec["run_id"]})
        (run_dir / "trace.jsonl").write_text(
            json.dumps({"event": "Task", "task_id": spec["run_id"]}) + "\n",
            encoding="utf-8")
        (run_dir / "report.json").write_text(
            json.dumps({"status": "finished", "model_actual":
                        "mock-model" if manifest["execution_mode"] == "mock"
                        else "deepseek-flash"}), encoding="utf-8")
        (run_dir / "budget.json").write_text("{}", encoding="utf-8")
        entries.append(entry)
    _write_json(out_root / "state.json", {
        "execution_mode": manifest["execution_mode"],
        "campaign_id": manifest["campaign_id"],
        "campaign_version": manifest["campaign_version"],
        "source_manifest_sha256": manifest["source_manifest_sha256"],
        "mock_mode": "mock_script" if manifest["execution_mode"] == "mock" else None,
        "completed": [e["run_id"] for e in entries],
        "failed": [], "invalid": [], "attempts": {},
        "cumulative": {"input_tokens": 0, "output_tokens": 0, "actual_cost": None},
    })
    return entries


def _copy_source_tree(tmp):
    """Copy all enumerated source files into a temp root for drift tests."""
    root = Path(tmp) / "root"
    for rel in list(build_source_manifest(ROOT)["files"]) + [
            "experiments/agent/campaign_manifest.json",
            "experiments/agent/source_manifest.json"]:
        src = ROOT / rel
        dst = root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    return root


@CHUNGE_ONLY
class PhaseG016Commit1Tests(unittest.TestCase):
    def test_frozen_manifest_and_dual_mode_identities(self):
        verdict = validate_manifest(MANIFEST, root=ROOT)
        self.assertTrue(verdict["valid"], verdict["violations"])
        self.assertEqual(MANIFEST["git_commit"], audit.GIT_COMMIT_AT_FREEZE)
        self.assertIn(MANIFEST["execution_mode"], EXECUTION_MODES)
        self.assertEqual(git_head_commit(ROOT), None)
        self.assertEqual(verdict["source_manifest_sha256"],
                         MANIFEST["source_manifest_sha256"])
        self.assertNotEqual(MOCK_MANIFEST["campaign_id"], REAL_MANIFEST["campaign_id"])
        self.assertNotEqual(MOCK_MANIFEST["out_root"], REAL_MANIFEST["out_root"])
        self.assertEqual(MOCK_MANIFEST["source_manifest_sha256"],
                         REAL_MANIFEST["source_manifest_sha256"])
        self.assertEqual(MOCK_MANIFEST["campaign_version"],
                         "g02-frozen-20261225-v3-mock")
        self.assertEqual(REAL_MANIFEST["campaign_version"],
                         "g02-frozen-20261225-v3-real")
        self.assertTrue(MOCK_MANIFEST["out_root"].endswith("g02-mock"))
        self.assertTrue(REAL_MANIFEST["out_root"].endswith("g02-real"))

    def test_execution_mode_none_rejected_everywhere(self):
        spec = MANIFEST["task_order"][0]
        for manifest in (REAL_MANIFEST, MOCK_MANIFEST):
            entry = _entry(spec, manifest, execution_mode=None)
            violations = identity_violations(entry, manifest, arm=spec["arm"])
            self.assertIn("identity_execution_mode_missing", violations)
            with tempfile.TemporaryDirectory() as tmp:
                task_dir = Path(tmp) / spec["run_id"]
                make_clean_run(task_dir, spec["arm"])
                _write_json(task_dir / "evaluation.json", entry)
                verdict = verify_resume_evidence(
                    task_dir, entry, spec["arm"], manifest,
                    expected_execution_mode=manifest["execution_mode"])
                self.assertFalse(verdict["valid"])
                self.assertIn("execution_mode_missing", verdict["violations"])
        # Formal statistics independently reject execution_mode=None.
        with tempfile.TemporaryDirectory() as tmp:
            for spec in MANIFEST["task_order"]:
                run_dir = (Path(tmp) / spec["arm"] / spec["task_id"]
                           / f"r{spec['repeat']:02d}")
                _write_json(run_dir / "evaluation.json",
                            _entry(spec, REAL_MANIFEST, execution_mode=None))
            arms_data = {arm: compare_c6_arms.load_arm(
                arm, repeats=3, out_root=tmp, formal=True)
                for arm in EXPECTED_ARMS}
            issues = compare_c6_arms.validate_arms(
                arms_data, formal=True, manifest=REAL_MANIFEST)
            for arm in EXPECTED_ARMS:
                self.assertIn(arm, issues)
                self.assertIn("execution_mode_mismatch", issues[arm])

    def test_real_resuming_180_mock_records_rejected_with_zero_api_gpu_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_root = Path(tmp) / "mock-evidence"
            _populate(out_root, MOCK_MANIFEST, runs=180)
            before = _sha256_tree(out_root)
            with mock.patch.object(run_g02, "allowed_out_roots",
                                   return_value={out_root.resolve()}), \
                 mock.patch.object(run_g02, "build_env",
                                   side_effect=AssertionError("API/ENV MUST NOT RUN")), \
                 mock.patch.object(run_g02, "gpu_lock",
                                   side_effect=AssertionError("GPU LOCK MUST NOT RUN")):
                with self.assertRaises(SystemExit) as ctx:
                    run_g02.main(["--execute-real-180", "--out-root", str(out_root),
                                  "--resume"])
            self.assertIn("MOCK CONTAMINATION", str(ctx.exception))
            self.assertEqual(before, _sha256_tree(out_root))

    def test_180_verified_mock_rehearsal_records_are_rejected_as_real(self):
        rehearsal = ROOT / "agent-runs" / "g02-mock-rehearsal"
        paths = sorted(rehearsal.glob("*/*/r*/evaluation.json")) if rehearsal.is_dir() else []
        if not paths:
            self.skipTest("historical g02-mock-rehearsal not present on this host")
        before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
        for path in paths:
            entry = json.loads(path.read_text(encoding="utf-8"))
            verdict = verify_resume_evidence(
                path.parent, entry, entry["arm"], REAL_MANIFEST,
                expected_execution_mode="real")
            self.assertFalse(verdict["valid"])
            self.assertTrue(any("execution_mode" in v or "mock" in v
                                for v in verdict["violations"]))
        after = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
        self.assertEqual(before, after)

    def test_mock_inheriting_real_evidence_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_root = Path(tmp) / "real-evidence"
            _populate(out_root, REAL_MANIFEST, runs=3)
            before = _sha256_tree(out_root)
            with mock.patch.object(run_g02, "allowed_out_roots",
                                   return_value={out_root.resolve()}), \
                 mock.patch.object(run_g02, "build_env",
                                   side_effect=AssertionError("MOCK MUST NOT RUN")):
                with self.assertRaises(SystemExit) as ctx:
                    run_g02.main(["--dry-run-mock", "--out-root", str(out_root),
                                  "--resume"])
            self.assertIn("STATE IDENTITY MISMATCH", str(ctx.exception))
            self.assertEqual(before, _sha256_tree(out_root))

    def test_cli_mutual_exclusion_and_required_mode(self):
        with self.assertRaises(SystemExit) as ctx:
            run_g02.main(["--dry-run-mock", "--execute-real-180"])
        self.assertEqual(ctx.exception.code, 2)
        with self.assertRaises(SystemExit) as ctx:
            run_g02.main([])
        self.assertIn("--execute-real-180", str(ctx.exception))

    def test_real_refuses_mock_rehearsal_output_root(self):
        mock_root = ROOT / "agent-runs" / "g02-mock-rehearsal"
        with mock.patch.object(run_g02, "build_env",
                               side_effect=AssertionError("API MUST NOT RUN")):
            with self.assertRaises(SystemExit) as ctx:
                run_g02.main(["--execute-real-180", "--out-root", str(mock_root),
                              "--resume"])
        self.assertIn("OUT ROOT NOT PERMITTED", str(ctx.exception))

    def test_source_manifest_drift_runner_controller_missing_and_circular(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _copy_source_tree(tmp)
            self.assertIsNone(git_head_commit(root))
            summary = build_source_manifest(root)
            self.assertEqual(summary["source_manifest_sha256"],
                             MANIFEST["source_manifest_sha256"])
            for rel in (CAMPAIGN_MANIFEST_PATH.name,
                        SOURCE_MANIFEST_PATH.name):
                self.assertNotIn("experiments/agent/" + rel, summary["files"])
            # Editing the two manifests must NOT alter the source hash.
            for rel in ("experiments/agent/campaign_manifest.json",
                        "experiments/agent/source_manifest.json"):
                p = root / rel
                p.write_text(p.read_text(encoding="utf-8") + "\n", encoding="utf-8")
            self.assertEqual(build_source_manifest(root)[
                "source_manifest_sha256"], MANIFEST["source_manifest_sha256"])
            for target in ("experiments/agent/run_g02.py", "agent/controller.py"):
                with self.subTest(target=target):
                    p = root / target
                    p.write_text(p.read_text(encoding="utf-8") + "\n# drift\n",
                                 encoding="utf-8")
                    verdict = validate_manifest(MANIFEST, root=root)
                    self.assertFalse(verdict["valid"])
                    self.assertIn("source_manifest_sha256_mismatch",
                                  verdict["violations"])
                    self.assertTrue(any("arm_config_sha256_mismatch"
                                        in v for v in verdict["violations"]))
                    p.write_text((ROOT / target).read_text(encoding="utf-8"),
                                 encoding="utf-8")
            victim = root / "experiments/agent/phase_g_stats.py"
            victim.unlink()
            verdict = validate_manifest(MANIFEST, root=root)
            self.assertFalse(verdict["valid"])
            self.assertIn("source_manifest_sha256_mismatch", verdict["violations"])
            self.assertTrue(any("source_manifest_missing_files" in v
                                for v in verdict["violations"]))


def _fake_driver_factory(outcomes, manifest):
    """Build a patched driver.run_one writing isolated attempt evidence.

    `outcomes` is a list of dicts consumed in call order:
      {"input_tokens": int, "output_tokens": int, "exit_code": int,
       "failure": str|None, "delay": float}
    """
    state = {"index": 0}

    def fake_run_one(task, oracle_data, args, skills_text, skills_proof, env,
                     snapshot, arm_cfg, attempt_dir=None):
        idx = min(state["index"], len(outcomes) - 1)
        outcome = outcomes[idx]
        state["index"] += 1
        task_dir = Path(attempt_dir)
        task_dir.mkdir(parents=True, exist_ok=True)
        if outcome.get("delay"):
            time.sleep(outcome["delay"])
        spec = {"arm": args.arm, "task_id": task["task_id"],
                "repeat": args.repeat,
                "run_id": f"{args.arm}/{task['task_id']}/r{args.repeat:02d}"}
        entry = _entry(spec, manifest)
        entry["exit_code"] = outcome.get("exit_code", 0)
        entry["wall_seconds"] = outcome.get("wall_seconds", 1.5)
        entry["cost"]["input_tokens"] = outcome.get("input_tokens", 0)
        entry["cost"]["output_tokens"] = outcome.get("output_tokens", 0)
        entry["attempt_id"] = getattr(args, "attempt_id", None)
        report = {
            "status": "finished" if outcome.get("exit_code", 0) == 0 else "crashed",
            "model_requested": "deepseek-flash",
            "model_actual": "mock-model" if manifest["execution_mode"] == "mock"
                            else "deepseek-flash",
            "failure": outcome.get("failure"),
            "stderr_tail": outcome.get("stderr_tail", ""),
            "budget_usage": {"input_tokens": outcome.get("input_tokens", 0),
                             "llm_calls": 1, "tool_calls": 0},
            "llm_usage": {"output_tokens": outcome.get("output_tokens", 0),
                          "calls": []},
        }
        _write_json(task_dir / "report.json", report)
        (task_dir / "task.txt").write_text("task\n", encoding="utf-8")
        (task_dir / "budget.json").write_text("{}", encoding="utf-8")
        (task_dir / "trace.jsonl").write_text(
            json.dumps({"event": "Task", "task_id": entry["run_id"]}) + "\n",
            encoding="utf-8")
        _write_json(task_dir / "memory_retrieval_audit.json",
                    {"status": "memory_off"})
        if outcome.get("exit_code", 0) == 0:
            _write_json(task_dir / "evaluation.json", entry)
        return entry

    return fake_run_one, state


class PhaseG016Commit2Tests(unittest.TestCase):
    def _mock_args(self, tmp, **extra):
        out_root = Path(tmp) / "campaign"
        params = ["--dry-run-mock", "--out-root", str(out_root),
                  "--max-runs", "1", "--retry-limit", "1", "--no-flock",
                  "--allow-partial", "--manifest", str(_tmp_manifest(tmp, **extra))]
        return out_root, params

    @CHUNGE_ONLY
    def test_failed_retry_cost_accumulation_and_attempt_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_root, params = self._mock_args(tmp, heartbeat_interval_seconds=0.05)
            fake, calls = _fake_driver_factory([
                {"input_tokens": 60000, "output_tokens": 5000, "exit_code": -9,
                 "failure": "transport timeout"},
                {"input_tokens": 45000, "output_tokens": 3000, "exit_code": 0},
            ], MOCK_MANIFEST)
            with mock.patch.object(run_g02, "allowed_out_roots",
                                   return_value={out_root.resolve()}), \
                 mock.patch.object(driver, "run_one", side_effect=fake):
                rc = run_g02.main(params)
            self.assertEqual(rc, 0)
            self.assertEqual(calls["index"], 2)
            ledger = run_g02.read_attempt_ledger(out_root, MOCK_MANIFEST)
            self.assertEqual(len(ledger), 2)
            self.assertEqual([e["input_tokens"] for e in ledger], [60000, 45000])
            cumulative = run_g02.rebuild_cumulative_from_ledger(ledger)
            self.assertEqual(cumulative["input_tokens"], 105000)
            self.assertEqual(cumulative["output_tokens"], 8000)
            state = json.loads((out_root / "state.json").read_text(encoding="utf-8"))
            self.assertEqual(state["cumulative"]["input_tokens"], 105000)
            spec = MOCK_MANIFEST["task_order"][0]
            run_dir = out_root / spec["run_id"]
            self.assertTrue((run_dir / "attempt-0001" / "trace.jsonl").is_file())
            self.assertTrue((run_dir / "attempt-0002" / "evaluation.json").is_file())
            summary = json.loads((run_dir / "repeat_summary.json").read_text(
                encoding="utf-8"))
            self.assertEqual(summary["attempt_id"], "attempt-0002")
            self.assertTrue(list((out_root / "failures").glob(
                f"{spec['run_id'].replace('/', '__')}-attempt-0001-*")))
            hb = json.loads((out_root / "heartbeat_live.json").read_text(
                encoding="utf-8"))
            self.assertEqual(hb["phase"], "after_run")
            # Attempt dir isolation: prior attempt evidence is never inherited.
            with self.assertRaises(SystemExit):
                run_g02.assert_clean_attempt_dir(run_dir / "attempt-0002")

    def test_resume_rebuilds_budget_from_ledger_without_double_counting(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_root = Path(tmp) / "campaign"
            entries = []
            for attempt, tokens, reason in (
                    ("attempt-0001", 60000, "infrastructure_failure:crashed"),
                    ("attempt-0002", 45000, None)):
                entries.append({
                    "timestamp": "2026-12-25T00:00:00+00:00",
                    "campaign_id": MOCK_MANIFEST["campaign_id"],
                    "campaign_version": MOCK_MANIFEST["campaign_version"],
                    "execution_mode": "mock",
                    "source_manifest_sha256": MOCK_MANIFEST["source_manifest_sha256"],
                    "run_id": "base/T01/r01", "attempt_id": attempt,
                    "input_tokens": tokens, "output_tokens": 100,
                    "llm_calls": 1, "tool_calls": 0, "wall_seconds": 1.0,
                    "actual_cost": None, "model_requested": "deepseek-flash",
                    "model_actual": "mock-model", "failure_reason": reason,
                    "status": "crashed" if reason else "base"})
            out_root.mkdir(parents=True, exist_ok=True)
            with run_g02.attempt_ledger_path(out_root).open("w", encoding="utf-8") as fh:
                for entry in entries:
                    fh.write(json.dumps(entry) + "\n")
            # Simulate interrupted state save that only counted the success.
            _write_json(out_root / "state.json", dict(
                state_identity(MOCK_MANIFEST),
                completed=["base/T01/r01"], failed=[], invalid=[], attempts={},
                cumulative={"input_tokens": 45000, "output_tokens": 100,
                            "actual_cost": None}))
            ledger = run_g02.read_attempt_ledger(out_root, MOCK_MANIFEST)
            cumulative = run_g02.rebuild_cumulative_from_ledger(ledger)
            self.assertEqual(cumulative["input_tokens"], 105000)
            self.assertEqual(run_g02.consecutive_infra_failures(ledger), 0)

    @CHUNGE_ONLY
    def test_real_rejects_no_flock_and_frozen_overrides(self):
        cases = [
            (["--no-flock"], "REAL MODE FORBIDS --no-flock"),
            (["--max-runs", "1"], "REAL MODE FORBIDS --max-runs"),
            (["--max-iterations", "4"], "REAL MODE FORBIDS --max-iterations"),
            (["--retry-limit", "3"], "REAL MODE FORBIDS --retry-limit"),
            (["--budget-override"], "FROZEN POLICY OVERRIDE REJECTED"),
            (["--policy-override"], "FROZEN POLICY OVERRIDE REJECTED"),
            (["--prompt-override"], "FROZEN POLICY OVERRIDE REJECTED"),
        ]
        for flags, expected in cases:
            with self.subTest(flags=flags), \
                 mock.patch.object(run_g02, "build_env",
                                   side_effect=AssertionError("API MUST NOT RUN")):
                with self.assertRaises(SystemExit) as ctx:
                    run_g02.main(["--execute-real-180"] + flags)
                self.assertIn(expected, str(ctx.exception))

    @CHUNGE_ONLY
    def test_three_consecutive_infrastructure_failures_pause(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_root, params = self._mock_args(tmp)
            params = ["--dry-run-mock", "--out-root", str(out_root),
                      "--max-runs", "3", "--retry-limit", "0", "--no-flock"]
            fake, calls = _fake_driver_factory([
                {"input_tokens": 1000, "exit_code": -9, "failure": "api timeout"},
                {"input_tokens": 1000, "exit_code": -9, "failure": "api timeout"},
                {"input_tokens": 1000, "exit_code": -9, "failure": "api timeout"},
            ], MOCK_MANIFEST)
            with mock.patch.object(run_g02, "allowed_out_roots",
                                   return_value={out_root.resolve()}), \
                 mock.patch.object(driver, "run_one", side_effect=fake):
                rc = run_g02.main(params)
            self.assertEqual(rc, 1)
            self.assertEqual(calls["index"], 3)
            pause = json.loads((out_root / "pause_state.json").read_text(
                encoding="utf-8"))
            self.assertEqual(pause["reason"],
                             "three_consecutive_infrastructure_failures")
            ledger = run_g02.read_attempt_ledger(out_root, MOCK_MANIFEST)
            self.assertEqual(len(ledger), 3)
            self.assertEqual(run_g02.rebuild_cumulative_from_ledger(
                ledger)["input_tokens"], 3000)

    @CHUNGE_ONLY
    def test_auth_failure_pauses_immediately_and_reservation_check(self):
        cfg = MOCK_MANIFEST["budget_config"]
        self.assertTrue(run_g02.reservation_violations(
            {"input_tokens": 17950000, "output_tokens": 0, "wall_seconds": 0},
            10, cfg))
        with tempfile.TemporaryDirectory() as tmp:
            out_root = Path(tmp) / "campaign"
            fake, calls = _fake_driver_factory([
                {"input_tokens": 1000, "exit_code": 1,
                 "failure": "401 unauthorized invalid_api_key"},
            ], MOCK_MANIFEST)
            with mock.patch.object(driver, "run_one", side_effect=fake), \
                 mock.patch.object(run_g02, "allowed_out_roots",
                                   return_value={out_root.resolve()}):
                rc = run_g02.main(["--dry-run-mock", "--out-root", str(out_root),
                                   "--max-runs", "3", "--retry-limit", "0",
                                   "--no-flock", "--manifest",
                                   str(_tmp_manifest(tmp))])
            self.assertEqual(rc, 1)
            self.assertEqual(calls["index"], 1)
            pause = json.loads((out_root / "pause_state.json").read_text(
                encoding="utf-8"))
            self.assertEqual(pause["reason"], "auth_failure")

    @CHUNGE_ONLY
    def test_status_only_and_pause_are_safe_and_read_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_root = Path(tmp) / "campaign"
            with mock.patch.object(run_g02, "allowed_out_roots",
                                   return_value={out_root.resolve()}):
                rc = run_g02.main(["--execute-real-180", "--status-only",
                                   "--out-root", str(out_root)])
                self.assertEqual(rc, 0)
                self.assertFalse(out_root.exists())
                rc = run_g02.main(["--execute-real-180", "--pause",
                                   "--out-root", str(out_root)])
                self.assertEqual(rc, 0)
                self.assertTrue((out_root / "pause.flag").is_file())
                self.assertFalse((out_root / "state.json").exists())

    def test_mixed_mock_evidence_in_real_rejected_by_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = dict(state_identity(REAL_MANIFEST),
                         completed=[s["run_id"] for s in REAL_MANIFEST["task_order"]],
                         failed=[], invalid=[])
            ledger = []
            for spec in REAL_MANIFEST["task_order"]:
                entry = {
                    "execution_mode": "mock" if spec["index"] == 0 else "real",
                    "mock_mode": "mock_script" if spec["index"] == 0 else None,
                    "input_tokens": 0, "output_tokens": 0,
                    "llm_calls": 0, "tool_calls": 0, "wall_seconds": 0.0,
                    "actual_cost": None, "run_id": spec["run_id"],
                    "attempt_id": "attempt-0001", "failure_reason": None,
                }
                ledger.append(entry)
            cumulative = run_g02.rebuild_cumulative_from_ledger(ledger)
            gate = run_g02.completion_gate(REAL_MANIFEST, state,
                                           compare_c6_arms._task_index(), None,
                                           cumulative, Path(tmp) / "events.jsonl",
                                           ledger, "real")
            self.assertFalse(gate["valid"])
            self.assertTrue(any("mock_contamination" in v
                                for v in gate["violations"]))
            self.assertEqual(gate["status"], "REJECTED")

    def test_completed_gating_invalid_missing_and_extra_cells(self):
        def make_state():
            return dict(state_identity(REAL_MANIFEST),
                        completed=[s["run_id"] for s in REAL_MANIFEST["task_order"]],
                        failed=[], invalid=[])

        def make_comparison():
            return {"validation": {"strict_pairing": "passed",
                                   "version_check": "clean",
                                   "execution_mode_check": "passed"},
                    "duplicates": 0, "missing_cells": 0, "extra_cells": 0,
                    "bad_records": 0, "path_mismatches": 0,
                    "contamination": 0, "invalid_count": 0,
                    "invalid_experiment_runs": {a: [] for a in EXPECTED_ARMS}}

        def make_ledger(state):
            return [{"execution_mode": "real", "mock_mode": None,
                     "run_id": rid, "attempt_id": "attempt-0001",
                     "input_tokens": 0, "output_tokens": 0,
                     "llm_calls": 0, "tool_calls": 0, "wall_seconds": 0.0,
                     "actual_cost": None, "failure_reason": None}
                    for rid in state["completed"]]

        events = Path(__file__).resolve().parent.parent / "__no_events_g016.jsonl"
        task_index = compare_c6_arms._task_index()
        state = make_state()
        ledger = make_ledger(state)
        gate = run_g02.completion_gate(
            REAL_MANIFEST, state, task_index, make_comparison(),
            run_g02.rebuild_cumulative_from_ledger(ledger), events, ledger, "real")
        self.assertTrue(gate["valid"], gate["violations"])
        self.assertEqual(gate["status"], "COMPLETED")
        self.assertEqual(gate["complete_paired_blocks"], 45)

        # INVALID_EXPERIMENT cell
        invalid_state = make_state()
        invalid_state["invalid"] = [invalid_state["completed"].pop(0)]
        ledger = make_ledger(invalid_state)
        gate = run_g02.completion_gate(
            REAL_MANIFEST, invalid_state, task_index, make_comparison(),
            run_g02.rebuild_cumulative_from_ledger(ledger), events, ledger, "real")
        self.assertFalse(gate["valid"])
        self.assertTrue(any("invalid_experiment" in v for v in gate["violations"]))

        # Missing cell
        missing_state = make_state()
        missing_state["completed"].pop()
        ledger = make_ledger(missing_state)
        gate = run_g02.completion_gate(
            REAL_MANIFEST, missing_state, task_index, make_comparison(),
            run_g02.rebuild_cumulative_from_ledger(ledger), events, ledger, "real")
        self.assertFalse(gate["valid"])
        self.assertTrue(any("completed_runs_179_of_180" in v
                            for v in gate["violations"]))

        # Extra cell / strict comparison rejection
        extra_state = make_state()
        extra_state["completed"].append("base/T16/r04")
        ledger = make_ledger(extra_state)
        bad_comparison = make_comparison()
        bad_comparison["extra_cells"] = 1
        bad_comparison["validation"]["strict_pairing"] = "rejected"
        gate = run_g02.completion_gate(
            REAL_MANIFEST, extra_state, task_index, bad_comparison,
            run_g02.rebuild_cumulative_from_ledger(ledger), events, ledger, "real")
        self.assertFalse(gate["valid"])
        self.assertTrue(any("extra_cells" in v for v in gate["violations"]))


def state_identity(manifest):
    return {key: manifest[key] for key in run_g02.CAMPAIGN_STATE_FIELDS}


def _tmp_manifest(tmp, **budget_updates):
    """Copy the frozen manifest with only runtime budget knobs adjusted."""
    path = Path(tmp) / "campaign_manifest_test.json"
    full = json.loads(CAMPAIGN_MANIFEST_PATH.read_text(encoding="utf-8-sig"))
    full["budget_config"] = dict(full["budget_config"], **budget_updates)
    _write_json(path, full)
    return path


if __name__ == "__main__":
    unittest.main()
