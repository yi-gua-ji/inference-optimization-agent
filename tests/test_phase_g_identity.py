"""Counter-example tests for G-01.5 frozen experiment identity binding.

Covers the verified P0-1 finding (missing campaign_version / arm_config_sha256
in evaluation.json), manifest drift (git commit, memory snapshot, skills),
strict --resume evidence revalidation, and read-only legacy pilot
classification. No real API calls are made.
"""
import argparse
import hashlib
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

from experiments.agent import compare_c6_arms, run_c6_flash_eval as driver
from experiments.agent.phase_g_audit import (
    CAMPAIGN_MANIFEST_PATH, EXPECTED_ARMS, GIT_COMMIT_AT_FREEZE,
    INVALID_CONDITION, LEGACY_IDENTITY_LABEL, classify_identity,
    compute_arm_config_sha256, identity_violations, load_manifest,
    load_config, mode_manifest, validate_manifest, verify_resume_evidence,
)
from tests.test_phase_g_audit import make_clean_run


MANIFEST = load_manifest(CAMPAIGN_MANIFEST_PATH)
TASKS = json.loads((driver.ROOT / "evaluation" / "tasks.json")
                   .read_text(encoding="utf-8-sig"))["tasks"]
TASK_BY_ID = {t["task_id"]: t for t in TASKS}
MOCK_T01 = (driver.ROOT / "agent-runs" / "phase-g-mock" / "mock-scripts"
            / "T01.json")


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write_json(path, payload):
    Path(path).write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _formal_entry(arm="base", out_root=None, manifest=None, **overrides):
    manifest = manifest or MANIFEST
    entry = {
        "campaign_id": manifest["campaign_id"],
        "campaign_version": manifest["campaign_version"],
        "git_commit": manifest["git_commit"],
        "execution_mode": manifest["execution_mode"],
        "source_manifest_sha256": manifest["source_manifest_sha256"],
        "arm_config_sha256": manifest["arm_config_sha256"][arm],
        "legacy_version_fields_missing": False,
        "mock_mode": None, "mock_script": None,
        "arm": arm, "run_id": f"{arm}/T01/r01", "task_id": "T01", "repeat": 1,
        "condition": arm,
        "experiment_audit": {"valid": True, "condition": arm, "violations": []},
        "evaluation": {"evaluation_status": "passed", "score": 100},
    }
    entry.update(overrides)
    return entry


def _temp_root_with_live_files(tmp):
    """Copy frozen inputs into a temp root so drift tests never touch real files."""
    root = Path(tmp) / "root"
    for rel in ("evaluation/tasks.json", "evaluation/oracles/tasks.json",
                "evaluation/evaluator.py", "evaluation/evaluators.py",
                "experiments/agent/llm-deepseek-flash.json",
                "experiments/agent/phase_g_configs.json"):
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(driver.ROOT / rel, target)
    cfg = load_config()
    snap = cfg["snapshot_policy"]
    snap_rel = Path(snap["snapshot_dir"]) / snap["snapshot_filename"]
    target = root / snap_rel
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(driver.ROOT / snap_rel, target)
    for name in ("benchmark_result_interpretation", "correctness_regression",
                 "gpu_profiling_analysis", "inference_bottleneck_diagnosis"):
        src = driver.ROOT / "skills" / name / "SKILL.md"
        dst = root / "skills" / name / "SKILL.md"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    return root


def _run_one_args(tmp, arm="base", **overrides):
    params = dict(arm=arm, memory="off", skills="none", repeat=1,
                  out_root=Path(tmp) / "out", llm_config=driver.DEFAULT_LLM,
                  mock_script=MOCK_T01, max_iterations=3, resume=True,
                  formal=True, manifest=mode_manifest(MANIFEST, "mock"))
    params.update(overrides)
    return argparse.Namespace(**params)


def _mock_env():
    env = dict(os.environ)
    env.pop("LLM_API_KEY", None)
    env["PYTHONIOENCODING"] = "utf-8"
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    return env


CHUNGE_SOURCE_READY = (
    __import__("experiments.agent.phase_g_audit", fromlist=["build_source_manifest"])
    .build_source_manifest(driver.ROOT)["source_manifest_sha256"]
    == MANIFEST["source_manifest_sha256"])


@unittest.skipUnless(CHUNGE_SOURCE_READY,
                     "chunge-only: live frozen source tree required")
class PhaseGIdentityTests(unittest.TestCase):
    def test_frozen_manifest_is_consistent_with_live_files(self):
        verdict = validate_manifest(MANIFEST, root=driver.ROOT)
        self.assertTrue(verdict["valid"], verdict["violations"])
        self.assertEqual(MANIFEST["campaign_version"], "g02-frozen-20261225-v3-real")
        self.assertEqual(MANIFEST["git_commit"], GIT_COMMIT_AT_FREEZE)
        self.assertEqual(MANIFEST["execution_mode"], "real")
        self.assertEqual(MANIFEST["repeats"], 3)
        self.assertEqual(len(MANIFEST["task_order"]), 180)
        self.assertEqual(len({x["run_id"] for x in MANIFEST["task_order"]}), 180)
        self.assertEqual(MANIFEST["memory_snapshot_sha256"],
                         verdict["expected"]["memory_snapshot_sha256"])
        self.assertEqual(MANIFEST["skills_context_sha256"],
                         verdict["expected"]["skills_context_sha256"])
        self.assertEqual(MANIFEST["source_manifest_sha256"],
                         verdict["source_manifest_sha256"])
        mock_identity = MANIFEST["mode_identities"]["mock"]
        real_identity = MANIFEST["mode_identities"]["real"]
        self.assertNotEqual(mock_identity["campaign_id"], real_identity["campaign_id"])
        self.assertNotEqual(mock_identity["out_root"], real_identity["out_root"])
        self.assertEqual(mock_identity["source_manifest_sha256"],
                         real_identity["source_manifest_sha256"])
        for block in range(45):
            items = [x for x in MANIFEST["task_order"] if x["block"] == block]
            self.assertEqual(len(items), 4)
            self.assertEqual({x["arm"] for x in items}, set(EXPECTED_ARMS))
            self.assertEqual([x["index"] for x in items],
                             list(range(items[0]["index"], items[0]["index"] + 4)))
        for arm in EXPECTED_ARMS:
            self.assertEqual(MANIFEST["arm_config_sha256"][arm],
                             verdict["expected_arm_config_sha256"][arm])
            self.assertNotEqual(mock_identity["arm_config_sha256"][arm],
                                real_identity["arm_config_sha256"][arm])

    def test_campaign_version_none_is_invalid_and_not_invisible_to_comparator(self):
        entry = _formal_entry(campaign_version=None)
        self.assertIsNone(compare_c6_arms._field(entry, "campaign_version"))
        self.assertIn("identity_campaign_version_missing",
                      identity_violations(entry, MANIFEST, arm="base"))
        formal = _formal_entry()
        self.assertEqual(
            (compare_c6_arms._field(formal, "campaign_version"),
             compare_c6_arms._field(formal, "arm_config_sha256"),
             (formal.get("experiment_audit") or {}).get("valid")),
            (MANIFEST["campaign_version"],
             MANIFEST["arm_config_sha256"]["base"], True))

    def test_arm_config_sha256_none_is_invalid(self):
        entry = _formal_entry(arm_config_sha256=None)
        self.assertIsNone(compare_c6_arms._field(entry, "arm_config_sha256"))
        self.assertIn("identity_arm_config_sha256_missing",
                      identity_violations(entry, MANIFEST, arm="base"))
        wrong = _formal_entry(arm_config_sha256="0" * 64)
        self.assertIn("identity_arm_config_sha256_mismatch",
                      identity_violations(wrong, MANIFEST, arm="base"))

    def test_different_git_commit_mixed_in_is_invalid(self):
        clean = _formal_entry(run_id="base/T01/r01", task_id="T01")
        mixed = _formal_entry(run_id="base/T02/r01", task_id="T02",
                              git_commit="1" * 40)
        self.assertEqual(identity_violations(clean, MANIFEST, arm="base"), [])
        self.assertEqual(identity_violations(mixed, MANIFEST, arm="base"),
                         ["identity_git_commit_mismatch"])
        with tempfile.TemporaryDirectory() as tmp:
            make_clean_run(tmp, "base")
            _write_json(Path(tmp) / "evaluation.json", mixed)
            verdict = verify_resume_evidence(tmp, mixed, "base", MANIFEST,
                                             expected_execution_mode="real")
            self.assertFalse(verdict["valid"])
            self.assertIn("identity_git_commit_mismatch", verdict["violations"])

    def test_memory_snapshot_sha_changed_refuses_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _temp_root_with_live_files(tmp)
            snap = load_config()["snapshot_policy"]
            snap_path = root / snap["snapshot_dir"] / snap["snapshot_filename"]
            snap_path.chmod(0o644)
            snap_path.write_bytes(snap_path.read_bytes() + b"drift")
            verdict = validate_manifest(MANIFEST, root=root)
            self.assertFalse(verdict["valid"])
            self.assertIn("memory_snapshot_sha256_mismatch", verdict["violations"])
            for arm in EXPECTED_ARMS:
                self.assertIn(f"arm_config_sha256_mismatch:{arm}",
                              verdict["violations"])
        tampered = dict(MANIFEST, memory_snapshot_sha256="0" * 64)
        verdict = validate_manifest(tampered, root=driver.ROOT)
        self.assertIn("memory_snapshot_sha256_mismatch", verdict["violations"])
        expected_sha = compute_arm_config_sha256(
            "full", dict(MANIFEST, memory_snapshot_sha256="0" * 64))
        self.assertNotEqual(expected_sha, MANIFEST["arm_config_sha256"]["full"])

    def test_skills_content_sha_changed_refuses_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _temp_root_with_live_files(tmp)
            skill = root / "skills" / "gpu_profiling_analysis" / "SKILL.md"
            skill.write_text("DRIFT\n" + skill.read_text(encoding="utf-8"),
                             encoding="utf-8")
            verdict = validate_manifest(MANIFEST, root=root)
            self.assertFalse(verdict["valid"])
            self.assertIn("skills_context_sha256_mismatch", verdict["violations"])
            self.assertIn("arm_config_sha256_mismatch:skills_only",
                          verdict["violations"])

    def test_completed_record_evidence_missing_rejected_on_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            make_clean_run(tmp, "base")
            entry = _formal_entry(out_root=tmp)
            _write_json(Path(tmp) / "evaluation.json", entry)
            (Path(tmp) / "report.json").write_text(
                json.dumps({"status": "finished"}), encoding="utf-8")
            (Path(tmp) / "budget.json").write_text("{}", encoding="utf-8")
            verdict = verify_resume_evidence(tmp, entry, "base", MANIFEST,
                                             expected_execution_mode="real")
            self.assertTrue(verdict["valid"], verdict["violations"])
            (Path(tmp) / "report.json").unlink()
            verdict = verify_resume_evidence(tmp, entry, "base", MANIFEST,
                                             expected_execution_mode="real")
            self.assertFalse(verdict["valid"])
            self.assertTrue(any("missing_evidence_files" in v
                                for v in verdict["violations"]))
            self.assertIn("report.json", verdict["missing_evidence_files"])

    def test_resume_with_tampered_identity_reruns_and_rebinds(self):
        self.assertTrue(MOCK_T01.is_file(), "offline mock script missing")
        mock_manifest = mode_manifest(MANIFEST, "mock")
        with tempfile.TemporaryDirectory() as tmp:
            task_dir = Path(tmp) / "out" / "base" / "T01" / "r01"
            task_dir.mkdir(parents=True, exist_ok=True)
            make_clean_run(task_dir, "base")
            (task_dir / "report.json").write_text(
                json.dumps({"status": "finished"}), encoding="utf-8")
            (task_dir / "budget.json").write_text("{}", encoding="utf-8")
            tampered = _formal_entry(arm_config_sha256="f" * 64,
                                     manifest=mock_manifest)
            tampered["mock_mode"] = "mock_script"
            _write_json(task_dir / "evaluation.json", tampered)
            args = _run_one_args(tmp, manifest=mock_manifest)
            arm_cfg = driver.arm_condition(
                {"arm": "base", "memory": "off", "skills": "none"}, None, None)
            result = driver.run_one(TASK_BY_ID["T01"],
                                    {"legal_conclusions": ["p50_ttft_unreliable_for_acceptance"]},
                                    args, "", None, _mock_env(), None, arm_cfg)
            scenes = list((Path(tmp) / "out" / "base" / "resume-failure-scenes")
                          .glob("base__T01__r01-*"))
            self.assertEqual(len(scenes), 1)
            backup = scenes[0] / "evaluation-before-resume-invalidation.json"
            self.assertTrue(backup.is_file())
            self.assertEqual(json.loads(backup.read_text(encoding="utf-8"))
                             ["arm_config_sha256"], "f" * 64)
            self.assertEqual(json.loads((scenes[0] / "evaluation.json")
                                         .read_text(encoding="utf-8"))["condition"],
                             INVALID_CONDITION)
            self.assertTrue((task_dir / "resume_invalidations.jsonl").is_file())
            on_disk = json.loads((task_dir / "evaluation.json").read_text(encoding="utf-8"))
            self.assertEqual(on_disk["campaign_version"], mock_manifest["campaign_version"])
            self.assertEqual(on_disk["arm_config_sha256"],
                             mock_manifest["arm_config_sha256"]["base"])
            self.assertEqual(on_disk["git_commit"], mock_manifest["git_commit"])
            self.assertEqual(on_disk["execution_mode"], "mock")
            self.assertEqual(on_disk["source_manifest_sha256"],
                             mock_manifest["source_manifest_sha256"])
            self.assertIs(on_disk["legacy_version_fields_missing"], False)
            self.assertEqual(on_disk["condition"], "base")
            self.assertEqual(on_disk["experiment_audit"]["condition"], "base")
            self.assertEqual(result["run_id"], "base/T01/r01")
            self.assertEqual(
                (compare_c6_arms._field(on_disk, "campaign_version"),
                 compare_c6_arms._field(on_disk, "arm_config_sha256")),
                (mock_manifest["campaign_version"],
                 mock_manifest["arm_config_sha256"]["base"]))

    def test_resume_valid_formal_record_is_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            task_dir = Path(tmp) / "out" / "base" / "T01" / "r01"
            task_dir.mkdir(parents=True, exist_ok=True)
            make_clean_run(task_dir, "base")
            mock_manifest = mode_manifest(MANIFEST, "mock")
            entry = _formal_entry(out_root=tmp, manifest=mock_manifest)
            entry["mock_mode"] = "mock_script"
            _write_json(task_dir / "evaluation.json", entry)
            (task_dir / "report.json").write_text(
                json.dumps({"status": "finished"}), encoding="utf-8")
            (task_dir / "budget.json").write_text("{}", encoding="utf-8")
            args = _run_one_args(tmp)
            result = driver.run_one(TASK_BY_ID["T01"],
                                    {"legal_conclusions": []}, args, "", None,
                                    _mock_env(), None, "base")
            self.assertEqual(result["run_id"], "base/T01/r01")
            self.assertFalse((task_dir / "resume_invalidations.jsonl").exists())

    def test_legacy_pilot_classified_readonly_without_backfill(self):
        pilot = driver.ROOT / "agent-runs" / "phase-g-pilot-v2"
        paths = sorted(pilot.glob("*/*/r01/evaluation.json")) if pilot.is_dir() else []
        if not paths:
            with tempfile.TemporaryDirectory() as tmp:
                make_clean_run(tmp, "base")
                paths = [Path(tmp) / "evaluation.json"]
                before = {p: _sha256(p) for p in Path(tmp).rglob("*") if p.is_file()}
                self.assertEqual(classify_identity(paths[0]), LEGACY_IDENTITY_LABEL)
                self.assertEqual(classify_identity(tmp), LEGACY_IDENTITY_LABEL)
                after = {p: _sha256(p) for p in Path(tmp).rglob("*") if p.is_file()}
                self.assertEqual(before, after)
            return
        self.assertEqual(len(paths), 16)
        before = {p: _sha256(p) for p in pilot.rglob("*") if p.is_file()}
        for path in paths:
            with self.subTest(path=str(path)):
                self.assertEqual(classify_identity(path), LEGACY_IDENTITY_LABEL)
                self.assertEqual(classify_identity(path.parent), LEGACY_IDENTITY_LABEL)
                entry = json.loads(path.read_text(encoding="utf-8"))
                self.assertIsNone(entry.get("campaign_version"))
                self.assertIsNone(entry.get("arm_config_sha256"))
                violations = identity_violations(entry, MANIFEST, arm=entry["arm"])
                self.assertIn("identity_campaign_version_missing", violations)
                self.assertIn("identity_arm_config_sha256_missing", violations)
        after = {p: _sha256(p) for p in pilot.rglob("*") if p.is_file()}
        self.assertEqual(before, after, "raw pilot data must not be modified")

    def test_g02_runner_refuses_pilot_and_unconfirmed_real_launch(self):
        from experiments.agent import run_g02
        with self.assertRaises(SystemExit) as ctx:
            run_g02.main(["--pilot"])
        self.assertIn("--pilot is DISABLED", str(ctx.exception))
        with self.assertRaises(SystemExit) as ctx:
            run_g02.main([])
        self.assertIn("--execute-real-180", str(ctx.exception))

    def test_g02_runner_refuses_manifest_drift(self):
        from experiments.agent import run_g02
        with tempfile.TemporaryDirectory() as tmp:
            drifted = dict(MANIFEST, skills_context_sha256="0" * 64)
            path = Path(tmp) / "campaign_manifest.json"
            _write_json(path, drifted)
            with self.assertRaises(SystemExit) as ctx:
                run_g02.main(["--dry-run-mock", "--manifest", str(path),
                              "--out-root", str(Path(tmp) / "out")])
            self.assertIn("G02 REFUSING TO START", str(ctx.exception))
            self.assertIn("skills_context_sha256_mismatch", str(ctx.exception))

    def test_g02_task_order_verification_persists_180_entries(self):
        from experiments.agent import run_g02
        with tempfile.TemporaryDirectory() as tmp:
            order = run_g02.verify_task_order(MANIFEST, TASK_BY_ID, tmp)
            self.assertEqual(len(order), 180)
            persisted = json.loads((Path(tmp) / "task_order.json").read_text(encoding="utf-8"))
            self.assertEqual(persisted, MANIFEST["task_order"])
            tampered = dict(MANIFEST, task_order=list(reversed(MANIFEST["task_order"])))
            with self.assertRaises(SystemExit) as ctx:
                run_g02.verify_task_order(tampered, TASK_BY_ID, str(Path(tmp) / "other"))
            self.assertIn("TASK ORDER MISMATCH", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
