"""C4-07 Commit 1+2: candidate source isolation and real-load proof.

All tests run on the Windows host without vllm: the "vllm source" under
test is a synthetic package tree in a tmp dir, so patching, hashing,
manifest writing and the actual-import probe are exercised end-to-end
through the same code paths the GPU server uses with the real vllm tree.
"""
import difflib
import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

from evaluation.acceptance_schema import CandidateManifest
from evaluation.candidate_loader import (
    assert_candidate_loaded,
    load_candidate_source,
    write_serving_wrapper,
)
from evaluation.candidate_workspace import (
    BASELINE_PATCH_SHA,
    SCHED_REL,
    create_candidate,
    load_manifest,
    manifest_from_record,
    sha256_bytes,
    source_root_of,
)
from evaluation.source_identity import (
    SourceIdentityMismatch,
    probe_source_identity,
    scheduler_source_sha256,
    verify_identity,
)

FAKE_SCHED = '''class SchedulerOutput:
    pass


class Scheduler:
    def schedule(self) -> SchedulerOutput:
        return SchedulerOutput()
'''


def make_fake_base(root):
    """A minimal fake vllm source tree with the pinned-revision layout."""
    base = Path(root) / "base-vllm"
    sched = base / SCHED_REL
    sched.parent.mkdir(parents=True)
    for init in (base / "vllm" / "__init__.py",
                 base / "vllm" / "v1" / "__init__.py",
                 base / "vllm" / "v1" / "core" / "__init__.py",
                 base / "vllm" / "v1" / "core" / "sched" / "__init__.py"):
        init.parent.mkdir(parents=True, exist_ok=True)
        init.write_text("", encoding="utf-8")
    (base / "vllm" / "__init__.py").write_text(
        '__version__ = "0.0.0-fake"\n', encoding="utf-8")
    sched.write_text(FAKE_SCHED, encoding="utf-8")
    return base


class FakeVllmMixin(unittest.TestCase):
    """Probes import a fake `vllm` package; purge it again afterwards so
    other tests (and a real vllm on the server) are unaffected."""

    def setUp(self):
        super().setUp()
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self._saved_path = list(sys.path)
        self.addCleanup(self._purge_vllm)

    def _purge_vllm(self):
        sys.path[:] = self._saved_path
        for name in [m for m in sys.modules
                     if m == "vllm" or m.startswith("vllm.")
                     or m == "tests" or m.startswith("tests.")]:
            del sys.modules[name]


class CandidateWorkspaceTests(FakeVllmMixin):
    def setUp(self):
        super().setUp()
        self.base = make_fake_base(self.root)
        self.base_sched_hash = sha256_bytes(
            (self.base / SCHED_REL).read_bytes())

    def test_01_baseline_identity(self):
        manifest = create_candidate(
            "cand-base", "baseline", base_worktree=str(self.base),
            workspace_root=self.root / "ws")
        self.assertEqual(manifest.candidate_type, "baseline")
        self.assertEqual(manifest.patch_sha256, BASELINE_PATCH_SHA)
        # A baseline's source_sha256 IS the real base source hash.
        self.assertEqual(manifest.source_sha256, self.base_sched_hash)
        self.assertEqual(manifest.resulting_source_sha256,
                         self.base_sched_hash)
        self.assertEqual(manifest.base_source_sha256, self.base_sched_hash)
        self.assertEqual(manifest.modified_files, [])
        self.assertTrue(manifest.frozen)
        workspace = Path(manifest.workspace_path)
        self.assertFalse((workspace / "patch.diff").exists())

    def test_02_baseline_rejects_patch(self):
        with self.assertRaises(ValueError):
            create_candidate("cand-bad", "baseline",
                             patch_spec={"noop_marker": True},
                             base_worktree=str(self.base),
                             workspace_root=self.root / "ws")
        with self.assertRaises(ValueError):
            create_candidate("cand-bad", "unknown-type", None,
                             base_worktree=str(self.base),
                             workspace_root=self.root / "ws")

    def test_03_noop_candidate_hash_differs_and_imports(self):
        manifest = create_candidate(
            "cand-noop", "candidate", patch_spec={"noop_marker": True},
            base_worktree=str(self.base), workspace_root=self.root / "ws")
        workspace = Path(manifest.workspace_path)
        sched = source_root_of(workspace) / SCHED_REL
        self.assertNotEqual(manifest.resulting_source_sha256,
                            self.base_sched_hash)
        self.assertEqual(manifest.resulting_source_sha256,
                         sha256_bytes(sched.read_bytes()))
        self.assertEqual(manifest.modified_files, [SCHED_REL])
        text = (source_root_of(workspace) / SCHED_REL).read_text(
            encoding="utf-8")
        self.assertIn("IOA noop candidate marker", text)
        # The noop edit is really just a comment: the importable behavior
        # is unchanged, proven with the fake module tree.
        probe = load_candidate_source(workspace, role="candidate")
        self.assertTrue(probe["vllm_available"], probe.get("load_error"))
        self.assertIn(str(source_root_of(workspace)),
                      probe["scheduler_file"])
        verify_identity(probe, manifest, "candidate")
        imported = assert_candidate_loaded(workspace, manifest, "candidate")
        self.assertEqual(imported["scheduler_sha256"],
                         manifest.resulting_source_sha256)

    def test_04_spin_candidate_resulting_differs_from_base(self):
        manifest = create_candidate(
            "cand-spin", "candidate", patch_spec={"inject_spin_us": 50},
            base_worktree=str(self.base), workspace_root=self.root / "ws")
        self.assertNotEqual(manifest.resulting_source_sha256,
                            self.base_sched_hash)
        self.assertNotEqual(manifest.resulting_source_sha256,
                            manifest.source_sha256)
        text = (source_root_of(Path(manifest.workspace_path))
                / SCHED_REL).read_text(encoding="utf-8")
        self.assertIn("50 / 1e6", text)
        self.assertIn("_ioa_original_schedule", text)

    def test_05_spin_patch_diff_matches_patch_sha256(self):
        manifest = create_candidate(
            "cand-diff", "candidate", patch_spec={"inject_spin_us": 7},
            base_worktree=str(self.base), workspace_root=self.root / "ws")
        workspace = Path(manifest.workspace_path)
        diff_path = workspace / "patch.diff"
        self.assertTrue(diff_path.is_file())
        payload = diff_path.read_text(encoding="utf-8")
        self.assertIn("--- a/" + SCHED_REL, payload)
        self.assertIn("+++ b/" + SCHED_REL, payload)
        self.assertIn("7 / 1e6", payload)
        self.assertEqual(manifest.patch_sha256,
                         sha256_bytes(payload.encode("utf-8")))

    def test_06_identity_mismatch_raises(self):
        manifest = create_candidate(
            "cand-mis", "candidate", patch_spec={"noop_marker": True},
            base_worktree=str(self.base), workspace_root=self.root / "ws")
        workspace = Path(manifest.workspace_path)
        # (a) manifest pinned to a different source hash
        tampered = CandidateManifest(**{**manifest.to_dict(),
                                        "resulting_source_sha256":
                                            "dead" * 16})
        with self.assertRaises(SourceIdentityMismatch):
            assert_candidate_loaded(workspace, tampered, "candidate")
        # (b) probe against a DIFFERENT workspace (the base tree itself);
        # purge cached fake modules so the base tree is really imported.
        self._purge_vllm()
        with self.assertRaises(SourceIdentityMismatch):
            assert_candidate_loaded(self.base, manifest, "candidate")
        # (c) probe without any vllm available at all
        with self.assertRaises(SourceIdentityMismatch):
            verify_identity({"vllm_available": False, "role": "candidate",
                             "load_error": "ModuleNotFoundError: vllm"},
                            manifest, "candidate")
        # (d) probe taken under a different role
        probe = load_candidate_source(workspace, role="probe")
        with self.assertRaises(SourceIdentityMismatch):
            verify_identity(probe, manifest, "candidate")

    def test_07_attempt_auto_increments(self):
        first = create_candidate(
            "cand-att", "candidate", patch_spec={"noop_marker": True},
            base_worktree=str(self.base), workspace_root=self.root / "ws")
        second = create_candidate(
            "cand-att", "candidate", patch_spec={"inject_spin_us": 3},
            base_worktree=str(self.base), workspace_root=self.root / "ws")
        third = create_candidate(
            "cand-att", "baseline", base_worktree=str(self.base),
            workspace_root=self.root / "ws")
        self.assertEqual(first.attempt, 1)
        self.assertEqual(second.attempt, 2)
        self.assertEqual(third.attempt, 3)
        self.assertNotEqual(Path(first.workspace_path),
                            Path(second.workspace_path))
        # Both attempt workspaces still exist and stay individually frozen.
        for manifest in (first, second, third):
            record = json.loads((Path(manifest.workspace_path)
                                 / "manifest.json").read_text("utf-8"))
            self.assertEqual(record["attempt"], manifest.attempt)
            self.assertTrue(record["frozen"])

    def test_08_manifest_fields_complete(self):
        manifest = create_candidate(
            "cand-full", "candidate", patch_spec={"inject_spin_us": 11},
            base_worktree=str(self.base), workspace_root=self.root / "ws",
            base_commit="01efc7ef781391e744ed08c3292817a773d654e6")
        workspace = Path(manifest.workspace_path)
        record, raw = load_manifest(workspace)
        disk = json.loads((workspace / "manifest.json")
                          .read_text("utf-8"))
        self.assertEqual(raw, disk)
        for key in ("candidate_id", "base_commit", "candidate_type",
                    "patch_spec", "attempt", "patch_sha256", "source_sha256",
                    "base_source_sha256", "resulting_source_sha256",
                    "modified_files", "environment_sha256",
                    "workspace_path", "created_utc", "frozen"):
            self.assertIn(key, raw, key)
        self.assertEqual(manifest.candidate_id, "cand-full")
        self.assertEqual(manifest.base_commit,
                         "01efc7ef781391e744ed08c3292817a773d654e6")
        self.assertEqual(manifest.attempt, 1)
        self.assertEqual(manifest.candidate_type, "candidate")
        self.assertEqual(manifest.patch_sha256,
                         raw["patch_sha256"])
        self.assertEqual(manifest.source_sha256, raw["source_sha256"])
        self.assertEqual(manifest.resulting_source_sha256,
                         raw["resulting_source_sha256"])
        self.assertEqual(manifest.modified_files, raw["modified_files"])
        self.assertEqual(manifest.environment_sha256,
                         raw["environment_sha256"])
        self.assertEqual(manifest.workspace_path, raw["workspace_path"])
        self.assertTrue(manifest.frozen)
        # The identity covers the new fields (non-None ones are serialized)
        # and is reproducible from the manifest.json on disk.
        identity = manifest.identity_sha256()
        self.assertEqual(identity, manifest_from_record(raw)
                         .identity_sha256())

    def test_09_legacy_manifest_identity_unchanged(self):
        """Old six-field manifests must keep their exact identity value
        after the schema extension (evidence recorded under them stays
        valid)."""
        legacy = CandidateManifest("cand-001", "base", "patch", "src",
                                   "env", 1)
        payload = json.dumps({"candidate_id": "cand-001",
                              "base_commit": "base",
                              "patch_sha256": "patch",
                              "source_sha256": "src",
                              "environment_sha256": "env",
                              "attempt": 1}, sort_keys=True)
        self.assertEqual(legacy.identity_sha256(),
                         hashlib.sha256(payload.encode()).hexdigest())


class SourceIdentityTests(FakeVllmMixin):
    def test_10_scheduler_source_sha256_pure(self):
        path = self.root / "s.py"
        path.write_bytes(b"x = 1\n")  # bytes, not locale-encoded text
        self.assertEqual(scheduler_source_sha256(path),
                         hashlib.sha256(b"x = 1\n").hexdigest())

    def test_11_probe_structure_without_vllm_guarantees(self):
        probe = probe_source_identity(role="host-check")
        self.assertEqual(probe["role"], "host-check")
        self.assertEqual(probe["pid"], os.getpid())
        self.assertTrue(probe["sys_executable"])
        self.assertTrue(probe["python_version"])
        self.assertIsInstance(probe["vllm_available"], bool)
        if not probe["vllm_available"]:
            self.assertIsNone(probe["scheduler_sha256"])
            self.assertIn("load_error", probe)
        # Never raises, whatever the host has installed.
        probe = probe_source_identity()
        self.assertIn("vllm_available", probe)

    def test_12_probe_fake_worktree_loads_fake_scheduler(self):
        base = make_fake_base(self.root)
        probe = probe_source_identity(worktree=str(base), role="probe")
        self.assertTrue(probe["vllm_available"], probe.get("load_error"))
        self.assertEqual(probe["vllm_version"], "0.0.0-fake")
        self.assertIn(str(base.resolve()), probe["scheduler_file"])
        self.assertEqual(probe["scheduler_sha256"],
                         scheduler_source_sha256(probe["scheduler_file"]))
        self.assertEqual(probe["source_root"], str(base.resolve()))
        self.assertTrue(probe["torch_version"] is None or
                        isinstance(probe["torch_version"], str))


class CandidateLoaderTests(FakeVllmMixin):
    def test_13_serving_wrapper_generated_and_compiles(self):
        base = make_fake_base(self.root)
        manifest = create_candidate(
            "cand-wrap", "candidate", patch_spec={"inject_spin_us": 5},
            base_worktree=str(base), workspace_root=self.root / "ws")
        out = self.root / "serving_wrapper.py"
        written = write_serving_wrapper(Path(manifest.workspace_path), out)
        self.assertEqual(written, out)
        script = out.read_text(encoding="utf-8")
        # Points at the right workspace/source and refuses to start on
        # identity failure (paths are embedded as python string literals).
        self.assertIn(repr(str(Path(manifest.workspace_path).resolve())),
                      script)
        self.assertIn(repr(str(source_root_of(
            Path(manifest.workspace_path)).resolve())), script)
        self.assertIn("python -m vllm", script)
        self.assertIn("source_identity.json", script)
        self.assertIn("SystemExit(3)", script)
        compile(script, str(out), "exec")  # syntactically valid python

    def test_14_serving_wrapper_runs_probe_with_fake_vllm(self):
        """Execute the probe half of the wrapper by simulating its startup
        (without os.execve, which would replace this test process)."""
        try:
            import vllm  # noqa: F401
            self.skipTest("real vllm installed; the fake-vllm probe "
                          "simulation only runs on hosts without vllm")
        except ImportError:
            pass
        base = make_fake_base(self.root)
        manifest = create_candidate(
            "cand-wrap2", "candidate", patch_spec={"noop_marker": True},
            base_worktree=str(base), workspace_root=self.root / "ws")
        workspace = Path(manifest.workspace_path)
        out = write_serving_wrapper(workspace, self.root / "wrap2.py")
        repo_root = str(Path(__file__).resolve().parent.parent)
        source = """
import json, sys
from pathlib import Path
sys.path.insert(0, {repo!r})
from evaluation.source_identity import probe_source_identity
workspace = Path({ws!r})
source_root = Path({src!r})
probe = probe_source_identity(worktree=str(source_root), role="serving")
(workspace / "source_identity.json").write_text(
    json.dumps(probe, indent=2, sort_keys=True, default=str) + chr(10),
    encoding="utf-8")
print(json.dumps(probe, sort_keys=True))
""".format(repo=repo_root,
           ws=str(workspace.resolve()),
           src=str(source_root_of(workspace).resolve()))
        proc_vars = dict(os.environ)
        result = subprocess_run([sys.executable, "-c", source], proc_vars)
        self.assertEqual(result.returncode, 0, result.stderr)
        probe = json.loads((workspace / "source_identity.json")
                           .read_text(encoding="utf-8"))
        self.assertTrue(probe["vllm_available"])
        self.assertEqual(probe["role"], "serving")
        self.assertEqual(probe["scheduler_sha256"],
                         manifest.resulting_source_sha256)


class ApplyPatchFileTests(FakeVllmMixin):
    """F-02 C1: {"apply_patch_file": path} applies a real unified diff.

    The fake base gains a kv_cache_coordinator.py-like file so a diff that
    touches a NON-scheduler file is exercised end-to-end: modified_files,
    the per-file binding in modified_files_sha256, the scheduler identity
    chain staying unchanged (scheduler untouched -> resulting ==
    base scheduler hash), and strict rejection of dirty context."""
    COORD_REL = "vllm/v1/core/kv_cache_coordinator.py"

    COORD_BASE = '''class Coordinator:
    def get_num_blocks_to_allocate(self, request_id, num_tokens,
                                   new_computed_blocks):
        total = 0
        for manager in self.managers:
            total += manager.get_num_blocks_to_allocate(
                request_id, num_tokens, new_computed_blocks)
        return total
'''

    COORD_PATCHED = '''class Coordinator:
    def get_num_blocks_to_allocate(self, request_id, num_tokens,
                                   new_computed_blocks):
        managers = self.managers
        if len(managers) == 1:
            return managers[0].get_num_blocks_to_allocate(
                request_id, num_tokens, new_computed_blocks[0])
        total = 0
        for manager in managers:
            total += manager.get_num_blocks_to_allocate(
                request_id, num_tokens, new_computed_blocks)
        return total
'''

    def setUp(self):
        super().setUp()
        self.base = make_fake_base(self.root)
        coord_dir = self.base / self.COORD_REL
        coord_dir.parent.mkdir(parents=True, exist_ok=True)
        self.base_coord_bytes = self.COORD_BASE.encode("utf-8")
        coord_dir.write_bytes(self.base_coord_bytes)
        self.base_sched_hash = sha256_bytes(
            (self.base / SCHED_REL).read_bytes())
        self.diff_path = self.root / "c1-fastpath.diff"
        self.diff_path.write_text(self.make_diff(), encoding="utf-8")

    def make_diff(self, from_text=None, to_text=None, rel=None):
        rel = rel or self.COORD_REL
        lines = difflib.unified_diff(
            (from_text or self.COORD_BASE).splitlines(keepends=True),
            (to_text or self.COORD_PATCHED).splitlines(keepends=True),
            fromfile="a/" + rel, tofile="b/" + rel)
        payload = "".join(lines)
        if payload and not payload.endswith("\n"):
            payload += "\n"
        return payload

    def test_15_apply_patch_file_modifies_target_and_binds_hashes(self):
        manifest = create_candidate(
            "c1-fastpath", "candidate",
            patch_spec={"apply_patch_file": str(self.diff_path)},
            base_worktree=str(self.base), workspace_root=self.root / "ws",
            base_commit="01efc7ef781391e744ed08c3292817a773d654e6")
        workspace = Path(manifest.workspace_path)
        source = source_root_of(workspace)
        coord = source / self.COORD_REL
        self.assertEqual(manifest.modified_files, [self.COORD_REL])
        # The patched content is really in the workspace...
        self.assertEqual(coord.read_bytes(),
                         self.COORD_PATCHED.encode("utf-8"))
        # ...and the scheduler file is byte-identical to the base, so the
        # whole scheduler identity chain (probe vs resulting hash) stays
        # valid for a non-scheduler patch.
        self.assertEqual(manifest.resulting_source_sha256,
                         self.base_sched_hash)
        self.assertEqual((source / SCHED_REL).read_bytes(),
                         (self.base / SCHED_REL).read_bytes())
        # The coordinator change is cryptographically bound per file.
        self.assertEqual(manifest.modified_files_sha256,
                         {self.COORD_REL: sha256_bytes(coord.read_bytes())})
        self.assertEqual(manifest.base_commit,
                         "01efc7ef781391e744ed08c3292817a773d654e6")
        # A real patch.diff exists and its sha matches the manifest.
        payload = (workspace / "patch.diff").read_text(encoding="utf-8")
        self.assertIn("--- a/" + self.COORD_REL, payload)
        self.assertIn("+++ b/" + self.COORD_REL, payload)
        self.assertIn("managers[0].get_num_blocks_to_allocate", payload)
        self.assertEqual(manifest.patch_sha256,
                         sha256_bytes(payload.encode("utf-8")))
        # The manifest round-trips through manifest_from_record (new
        # optional field included in the identity payload).
        record, raw = load_manifest(workspace)
        self.assertEqual(record.modified_files_sha256,
                         raw["modified_files_sha256"])
        self.assertEqual(record.identity_sha256(),
                         manifest.identity_sha256())

    def test_16_apply_patch_file_scheduler_touching_keeps_semantics(self):
        old_sched = (self.base / SCHED_REL).read_text(encoding="utf-8")
        new_sched = old_sched.replace(
            "        return SchedulerOutput()\n",
            "        marker = 1\n        return SchedulerOutput()\n")
        self.assertNotEqual(old_sched, new_sched)
        sched_diff_path = self.root / "sched.diff"
        sched_diff_path.write_text(self.make_diff(old_sched, new_sched,
                                                  rel=SCHED_REL),
                                   encoding="utf-8")
        manifest = create_candidate(
            "c1-sched", "candidate",
            patch_spec={"apply_patch_file": str(sched_diff_path)},
            base_worktree=str(self.base), workspace_root=self.root / "ws")
        workspace = Path(manifest.workspace_path)
        patched = (source_root_of(workspace) / SCHED_REL).read_bytes()
        self.assertEqual(manifest.modified_files, [SCHED_REL])
        self.assertEqual(manifest.resulting_source_sha256,
                         sha256_bytes(patched))
        self.assertNotEqual(manifest.resulting_source_sha256,
                            self.base_sched_hash)
        self.assertEqual(manifest.modified_files_sha256,
                         {SCHED_REL: sha256_bytes(patched)})
        # probe/verify still holds: the imported scheduler IS the patched one
        probe = load_candidate_source(workspace, role="candidate")
        verify_identity(probe, manifest, "candidate")
        self.assertEqual(probe["scheduler_sha256"],
                         manifest.resulting_source_sha256)

    def test_17_apply_patch_file_rejects_bad_context_and_cleans_up(self):
        # A diff whose context no longer matches the base tree.
        dirty = self.make_diff(
            from_text=self.COORD_BASE.replace("total = 0", "total = 1"))
        dirty_path = self.root / "dirty.diff"
        dirty_path.write_text(dirty, encoding="utf-8")
        with self.assertRaises(ValueError):
            create_candidate(
                "c1-dirty", "candidate",
                patch_spec={"apply_patch_file": str(dirty_path)},
                base_worktree=str(self.base),
                workspace_root=self.root / "ws")
        # No half-built attempt workspace / manifest is left behind (the
        # empty candidate parent dir may remain, as for every attempt).
        self.assertFalse(list((self.root / "ws" / "c1-dirty").glob("attempt-*")))
        # A missing diff file is rejected too.
        with self.assertRaises(ValueError):
            create_candidate(
                "c1-missing", "candidate",
                patch_spec={"apply_patch_file": str(self.root / "nope.diff")},
                base_worktree=str(self.base),
                workspace_root=self.root / "ws2")
        self.assertFalse(list((self.root / "ws2" / "c1-missing").glob("attempt-*")))
        # A /dev/null (file creation) entry is unsupported and rejected.
        creation = self.make_diff().replace(
            "--- a/" + self.COORD_REL, "--- /dev/null")
        creation_path = self.root / "create.diff"
        creation_path.write_text(creation, encoding="utf-8")
        with self.assertRaises(ValueError):
            create_candidate(
                "c1-create", "candidate",
                patch_spec={"apply_patch_file": str(creation_path)},
                base_worktree=str(self.base),
                workspace_root=self.root / "ws3")
        self.assertFalse(list((self.root / "ws3" / "c1-create").glob("attempt-*")))


def subprocess_run(argv, env):
    import subprocess
    return subprocess.run(argv, capture_output=True, text=True,
                          timeout=120, env=env, cwd=os.getcwd())


if __name__ == "__main__":
    unittest.main()
