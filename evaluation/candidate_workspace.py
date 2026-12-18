"""C4-07 Commit 2: isolated candidate source workspaces with real
identity manifests.

`create_candidate` builds a per-attempt workspace under an injectable
root (default <repo>/candidate-workspaces): a full copy of the base
source (skipping .git/__pycache__), an optional controlled patch, a real
unified diff (patch.diff), and a manifest.json that binds every hash and
path. Baselines carry no patch and no diff. The workspace is frozen
(recorded as frozen: true; POSIX chmod best-effort, skipped on Windows).

Runs entirely on local files - testable without vllm or a server.
"""
import dataclasses
import difflib
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

from evaluation.acceptance_schema import CandidateManifest

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WORKSPACE_ROOT = ROOT / "candidate-workspaces"

# Same layout as microbench.inject_candidate (pinned vllm 0.10.2).
SCHED_REL = "vllm/v1/core/sched/scheduler.py"
SCHEDULE_MARKER = "    def schedule(self) -> SchedulerOutput:"
NOOP_MARKER_LINE = "# IOA noop candidate marker (no semantic change)\n"
BASELINE_PATCH_SHA = "baseline-no-patch"


def sha256_bytes(payload):
    return hashlib.sha256(payload).hexdigest()


def scheduler_file_of(source_root):
    path = Path(source_root) / SCHED_REL
    if not path.is_file():
        raise FileNotFoundError(f"no scheduler source at {path}")
    return path


def _next_attempt(candidate_dir):
    """attempt = 1 + max attempt recorded in existing manifest.json files
    (frozen workspaces stay read-only, so each attempt is its own dir)."""
    highest = 0
    if candidate_dir.is_dir():
        for manifest_path in sorted(candidate_dir.glob("attempt-*/manifest.json")):
            try:
                record = json.loads(manifest_path.read_text(encoding="utf-8"))
                highest = max(highest, int(record.get("attempt", 0)))
            except (OSError, ValueError, TypeError):
                continue
    return highest + 1


def _copy_base_source(base_worktree, target):
    ignore = shutil.ignore_patterns(".git", "__pycache__")
    shutil.copytree(str(base_worktree), str(target), symlinks=True,
                    ignore=ignore)


def _apply_patch_spec(source_root, patch_spec):
    """Apply a controlled patch. Supported specs:
      {"inject_spin_us": N} - busy-wait wrap of schedule() (equivalent to
                              microbench.inject_candidate degrade mode)
      {"noop_marker": true} - one no-semantic comment line
    Returns the list of modified repo-relative paths."""
    if patch_spec is None:
        return []
    if not isinstance(patch_spec, dict):
        raise ValueError(f"patch_spec must be a dict or None, got "
                         f"{type(patch_spec).__name__}")
    sched = scheduler_file_of(source_root)
    modified = []
    if "inject_spin_us" in patch_spec:
        # Equivalent implementation of the existing inject logic
        # (microbench.inject_candidate WRAP / degrade mode), as a library
        # function that raises ValueError instead of SystemExit.
        spin_us = patch_spec["inject_spin_us"]
        if not isinstance(spin_us, int) or isinstance(spin_us, bool) \
                or spin_us < 0:
            raise ValueError(f"inject_spin_us must be a non-negative int, "
                             f"got {spin_us!r}")
        text = sched.read_text(encoding="utf-8")
        if SCHEDULE_MARKER not in text:
            raise ValueError(f"schedule() entry not found in {sched}")
        body = ("        import time as _time\n"
                "        _t0 = _time.perf_counter()\n"
                f"        while _time.perf_counter() - _t0 < "
                f"{spin_us} / 1e6:\n"
                "            pass")
        wrapped = (f"    def schedule(self) -> SchedulerOutput:\n{body}\n"
                   "        return self._ioa_original_schedule()\n\n"
                   "    def _ioa_original_schedule(self) "
                   "-> SchedulerOutput:")
        sched.write_text(text.replace(SCHEDULE_MARKER, wrapped, 1),
                         encoding="utf-8")
        modified.append(SCHED_REL)
    elif patch_spec.get("noop_marker"):
        text = sched.read_text(encoding="utf-8")
        if not text.endswith("\n"):
            text += "\n"
        sched.write_text(text + NOOP_MARKER_LINE, encoding="utf-8")
        modified.append(SCHED_REL)
    else:
        raise ValueError(f"unsupported patch_spec keys: "
                         f"{sorted(patch_spec)}")
    return modified


def _write_patch_diff(source_root, base_root, modified_files, out_path):
    """Real unified diff of the modified files vs the base copy."""
    lines = []
    for rel in modified_files:
        base_text = (Path(base_root) / rel).read_text(encoding="utf-8") \
            .splitlines(keepends=True)
        new_text = (Path(source_root) / rel).read_text(encoding="utf-8") \
            .splitlines(keepends=True)
        lines.extend(difflib.unified_diff(
            base_text, new_text, fromfile=f"a/{rel}", tofile=f"b/{rel}"))
    payload = "".join(lines)
    if payload and not payload.endswith("\n"):
        payload += "\n"
    Path(out_path).write_text(payload, encoding="utf-8")
    return payload


def _freeze(workspace):
    """Best-effort write protection. POSIX chmod 0o555/0o444; on Windows
    the chmod tree-walk is skipped entirely (attribute-based protection is
    not reliably testable) - the manifest records frozen: true either way.
    Returns True when chmod was actually applied."""
    if os.name != "posix":
        return False
    try:
        for dirpath, dirnames, filenames in os.walk(workspace, topdown=False):
            for name in filenames:
                try:
                    os.chmod(os.path.join(dirpath, name), 0o444)
                except OSError:
                    pass
            for name in dirnames:
                try:
                    os.chmod(os.path.join(dirpath, name), 0o555)
                except OSError:
                    pass
        os.chmod(workspace, 0o555)
        return True
    except OSError:
        return False


def create_candidate(candidate_id, candidate_type, patch_spec=None,
                     base_worktree="/tmp/micro-src",
                     workspace_root=None, base_commit="unknown",
                     attempt=None):
    """Build an isolated candidate workspace and return its manifest.

    candidate_type: "baseline" (patch_spec must be None) or "candidate".
    Every call creates a NEW attempt directory attempt-NNNN under
    <workspace_root>/<candidate_id>/; attempt auto-increments from the
    manifests already on disk unless explicitly overridden."""
    if candidate_type not in ("baseline", "candidate"):
        raise ValueError(f"unknown candidate_type {candidate_type!r}")
    if candidate_type == "baseline" and patch_spec is not None:
        raise ValueError("a baseline candidate must not carry a patch "
                         f"(got patch_spec={patch_spec!r})")
    if patch_spec is not None and candidate_type != "candidate":
        raise ValueError("a patched workspace requires candidate_type "
                         "'candidate'")
    base_root = Path(base_worktree).resolve()
    base_sched = scheduler_file_of(base_root)  # validate BEFORE copying
    root = Path(workspace_root) if workspace_root else DEFAULT_WORKSPACE_ROOT
    candidate_dir = root / candidate_id
    number = attempt if attempt is not None else _next_attempt(candidate_dir)
    workspace = candidate_dir / f"attempt-{number:04d}"
    if workspace.exists():
        raise FileExistsError(f"attempt workspace already exists: {workspace}")
    source_root = workspace / "source"
    workspace.mkdir(parents=True)  # copytree creates `source` itself
    _copy_base_source(base_root, source_root)

    base_source_sha256 = sha256_bytes(base_sched.read_bytes())
    workspace_sched = scheduler_file_of(source_root)
    modified_files = _apply_patch_spec(source_root, patch_spec)
    resulting_source_sha256 = sha256_bytes(
        workspace_sched.read_bytes())
    if modified_files:
        patch_payload = _write_patch_diff(
            source_root, base_root, modified_files,
            workspace / "patch.diff")
        patch_sha256 = sha256_bytes(patch_payload.encode("utf-8"))
    else:
        patch_payload = None
        patch_sha256 = BASELINE_PATCH_SHA

    environment_sha256 = sha256_bytes(json.dumps(
        {"python": _python_tag(), "platform": os.name},
        sort_keys=True).encode())
    created_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    manifest_record = {
        "candidate_id": candidate_id,
        "base_commit": base_commit,
        "candidate_type": candidate_type,
        "patch_spec": patch_spec,
        "attempt": number,
        "patch_sha256": patch_sha256,
        "source_sha256": base_source_sha256,
        "base_source_sha256": base_source_sha256,
        "resulting_source_sha256": resulting_source_sha256,
        "modified_files": modified_files,
        "environment_sha256": environment_sha256,
        "workspace_path": str(workspace.resolve()),
        "base_worktree": str(base_root),
        "created_utc": created_utc,
        "frozen": True,
    }
    manifest_path = workspace / "manifest.json"
    manifest_path.write_text(json.dumps(manifest_record, indent=2) + "\n",
                             encoding="utf-8")
    _freeze(workspace)  # best-effort; manifest already records frozen: true
    return manifest_from_record(manifest_record)


def _python_tag():
    import platform
    return f"python-{platform.python_version()}"


def manifest_from_record(record):
    """CandidateManifest from a manifest.json-style dict, ignoring
    informational keys that are not dataclass fields."""
    names = {f.name for f in dataclasses.fields(CandidateManifest)}
    return CandidateManifest(**{k: v for k, v in record.items()
                                if k in names})


def load_manifest(workspace_path):
    """Load the frozen manifest of an attempt workspace."""
    path = Path(workspace_path) / "manifest.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    return manifest_from_record(record), record


def source_root_of(workspace_path):
    """The directory that must be prepended to sys.path: the copied
    source tree inside the workspace."""
    workspace = Path(workspace_path)
    source = workspace / "source"
    return source if source.is_dir() else workspace
