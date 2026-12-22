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
import re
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


def _apply_unified_diff(source_root, diff_path):
    """Apply a real unified diff (git-style a/... b/... headers) to the
    copied source tree. Strict and per-file all-or-nothing: every hunk
    must apply at the stated position with exactly matching context,
    otherwise ValueError is raised BEFORE anything is written. Returns
    the sorted list of modified repo-relative paths. Only in-place
    modification is supported (no /dev/null creation/deletion entries,
    no "\ No newline at end of file" markers)."""
    text = Path(diff_path).read_text(encoding="utf-8")
    lines = text.splitlines(keepends=True)
    pending = {}  # rel -> list of (old_start, old_lines, new_lines)
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("--- "):
            old_name = line[4:].strip()
            i += 1
            if i >= len(lines) or not lines[i].startswith("+++ "):
                raise ValueError("malformed diff: +++ header missing after "
                                 f"{old_name!r}")
            new_name = lines[i][4:].strip()
            i += 1
            if not old_name.startswith("a/") \
                    or not new_name.startswith("b/") \
                    or old_name[2:] != new_name[2:]:
                raise ValueError("unsupported diff entry: "
                                 f"{old_name!r} -> {new_name!r}")
            rel = old_name[2:]
            hunks = []
            while i < len(lines) and lines[i].startswith("@@ "):
                match = _HUNK_HEADER_RE.match(lines[i])
                if not match:
                    raise ValueError("malformed hunk header: "
                                     f"{lines[i]!r}")
                old_start = int(match.group(1))
                old_count = int(match.group(2)
                                if match.group(2) is not None else "1")
                new_count = int(match.group(4)
                                if match.group(4) is not None else "1")
                i += 1
                old_body, new_body = [], []
                counted_old = counted_new = 0
                while i < len(lines) and (counted_old < old_count
                                          or counted_new < new_count):
                    body = lines[i]
                    if body.startswith("\\ No newline at end of file"):
                        raise ValueError("no-newline-at-eof markers are not "
                                         "supported in apply_patch_file")
                    tag = body[:1]
                    if tag == " ":
                        old_body.append(body[1:])
                        new_body.append(body[1:])
                        counted_old += 1
                        counted_new += 1
                    elif tag == "-":
                        old_body.append(body[1:])
                        counted_old += 1
                    elif tag == "+":
                        new_body.append(body[1:])
                        counted_new += 1
                    elif body.strip() == "":
                        # an empty context line without its leading space
                        old_body.append("")
                        new_body.append("")
                        counted_old += 1
                        counted_new += 1
                    else:
                        raise ValueError(f"malformed hunk body line: "
                                         f"{body!r}")
                    i += 1
                if counted_old != old_count or counted_new != new_count:
                    raise ValueError(f"hunk line counts do not match the "
                                     f"header in {rel}")
                hunks.append((old_start, old_body, new_body))
            if not hunks:
                raise ValueError(f"no hunks found for {rel}")
            pending[rel] = hunks
        elif line.strip() == "":
            i += 1
        else:
            raise ValueError(f"unexpected line in diff: {line!r}")
    if not pending:
        raise ValueError("diff contains no file entries")
    # Validate and rewrite file by file; each file is only written when
    # ALL of its hunks applied.
    for rel in sorted(pending):
        path = Path(source_root) / rel
        if not path.is_file():
            raise ValueError(f"diff target does not exist: {rel}")
        file_lines = path.read_text(encoding="utf-8") \
            .splitlines(keepends=True)
        offset = 0
        for old_start, old_body, new_body in pending[rel]:
            pos = old_start - 1 + offset
            if file_lines[pos:pos + len(old_body)] != old_body:
                raise ValueError(f"hunk for {rel} does not apply at line "
                                 f"{old_start} (context mismatch)")
            file_lines[pos:pos + len(old_body)] = new_body
            offset += len(new_body) - len(old_body)
        # Byte write with LF endings: write_text would translate \n to
        # os.linesep on Windows and break the manifest's byte hashes.
        path.write_bytes("".join(file_lines).encode("utf-8"))
    return sorted(pending)


_HUNK_HEADER_RE = re.compile(
    r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def _apply_patch_spec(source_root, patch_spec):
    """Apply a controlled patch. Supported specs:
      {"inject_spin_us": N} - busy-wait wrap of schedule() (equivalent to
                              microbench.inject_candidate degrade mode)
      {"noop_marker": true} - one no-semantic comment line
      {"apply_patch_file": path} - apply a real unified diff file to the
                              source tree (strict context matching; may
                              touch non-scheduler files, e.g. the F-02 C1
                              kv_cache_coordinator fast path)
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
    elif "apply_patch_file" in patch_spec:
        patch_file = patch_spec["apply_patch_file"]
        if not isinstance(patch_file, (str, os.PathLike)) \
                or isinstance(patch_file, bytes):
            raise ValueError(f"apply_patch_file must be a path, got "
                             f"{patch_file!r}")
        diff_path = Path(patch_file)
        if not diff_path.is_file():
            raise ValueError(f"apply_patch_file does not exist: {diff_path}")
        modified = _apply_unified_diff(source_root, diff_path)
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
    try:
        modified_files = _apply_patch_spec(source_root, patch_spec)
    except Exception:
        # A failed patch leaves no half-built workspace behind. Windows
        # may transiently hold a handle on freshly created directories,
        # so the removal is retried before giving up.
        for _ in range(5):
            shutil.rmtree(workspace, ignore_errors=True)
            if not workspace.exists():
                break
            time.sleep(0.1)
        raise
    modified_files_sha256 = {
        rel: sha256_bytes((Path(source_root) / rel).read_bytes())
        for rel in modified_files} or None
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
        # Post-patch per-file SHA-256 of every modified repo-relative
        # path. For scheduler-touching patches this is redundant with
        # resulting_source_sha256; it exists so a real diff patch that
        # touches OTHER files (e.g. kv_cache_coordinator.py) is still
        # cryptographically bound while the scheduler identity chain
        # (probe scheduler_sha256 vs resulting_source_sha256) stays
        # byte-compatible with the noop/spin candidates.
        "modified_files_sha256": modified_files_sha256,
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
