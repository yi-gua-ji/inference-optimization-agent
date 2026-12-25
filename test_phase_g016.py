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
import unittest
from pathlib import Path
from unittest import mock

from experiments.agent import compare_c6_arms, phase_g_audit as audit, run_g02
from experiments.agent.phase_g_audit import (
    CAMPAIGN_MANIFEST_PATH, EXECUTION_MODES, EXPECTED_ARMS,
    SOURCE_MANIFEST_PATH, build_source_manifest, git_head_commit,
    identity_violations, load_manifest, mode_manifest, validate_manifest,
    verify_resume_evidence,
)
from test_phase_g_audit import make_clean_run

MANIFEST = load_manifest(CAMPAIGN_MANIFEST_PATH)
MOCK_MANIFEST = mode_manifest(MANIFEST, "mock")
REAL_MANIFEST = mode_manifest(MANIFEST, "real")
ROOT = Path(__file__).resolve().parent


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
                         "g02-frozen-20261225-v2-mock")
        self.assertEqual(REAL_MANIFEST["campaign_version"],
                         "g02-frozen-20261225-v2-real")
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


if __name__ == "__main__":
    unittest.main()
