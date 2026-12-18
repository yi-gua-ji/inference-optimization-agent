"""C4-07 Commit 1: prove WHICH scheduler source a process actually loaded.

`probe_source_identity` imports vllm (optionally forcing a pinned worktree
to the front of sys.path via microbench.scheduler_fixture._ensure_worktree)
and records the file that WAS imported plus its SHA-256 - not the file that
was supposed to be imported. The probe is a startup-time action, never part
of a timed region.

On hosts without vllm (Windows development) the vllm-dependent fields are
filled with None and `vllm_available` is False instead of crashing; the
real import proof can only be produced on a machine that has vllm.
"""
import hashlib
import importlib
import json
import os
import platform
import sys
from pathlib import Path

# Location of the scheduler module inside a vllm source tree (pinned
# revision vllm 0.10.2, same relative path as microbench.inject_candidate).
SCHED_MODULE = "vllm.v1.core.sched.scheduler"

# Keys recorded in a probe; also used to build the mismatch summary.
PROBE_KEYS = ("sys_executable", "python_version", "vllm_file",
              "scheduler_file", "scheduler_sha256", "source_root",
              "vllm_version", "torch_version", "cuda_version", "pid",
              "role", "vllm_available")


class SourceIdentityMismatch(RuntimeError):
    """Raised when a probe does not prove the manifest's candidate source.

    Carries a summary of the probe so the caller can log WHICH file was
    actually loaded instead of the expected one."""

    def __init__(self, message, probe=None):
        super().__init__(message)
        self.probe_summary = probe_summary(probe) if probe else {}


def probe_summary(probe):
    """A compact, JSON-serializable view of a probe for error records."""
    if not isinstance(probe, dict):
        return {}
    return {key: probe.get(key) for key in PROBE_KEYS}


def sha256_file(path):
    """SHA-256 of the bytes actually on disk at `path`."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def scheduler_source_sha256(path):
    """SHA-256 of a scheduler source file (pure function, trivially
    testable without vllm)."""
    return sha256_file(path)


def _load_vllm(worktree):
    """Import vllm; when `worktree` is given, force it to the front of
    sys.path first (raising if the wheel's scheduler would win)."""
    if worktree:
        from microbench.scheduler_fixture import _ensure_worktree
        _ensure_worktree(str(Path(worktree).resolve()))
    return importlib.import_module("vllm")


def probe_source_identity(worktree=None, role="probe"):
    """Record the runtime identity of the vllm scheduler that THIS process
    would import. Pure-Python fields are always filled; vllm/torch fields
    are None with `vllm_available: False` when the import fails.

    Returns a dict with keys: sys_executable, python_version, vllm_file,
    scheduler_file, scheduler_sha256, source_root, vllm_version,
    torch_version, cuda_version, pid, role, vllm_available, and (on
    failure) load_error."""
    probe = {
        "sys_executable": str(sys.executable),
        "python_version": platform.python_version(),
        "vllm_file": None,
        "scheduler_file": None,
        "scheduler_sha256": None,
        "source_root": str(Path(worktree).resolve()) if worktree else None,
        "vllm_version": None,
        "torch_version": None,
        "cuda_version": None,
        "pid": os.getpid(),
        "role": role,
        "vllm_available": False,
    }
    try:
        vllm = _load_vllm(worktree)
        probe["vllm_file"] = str(Path(vllm.__file__).resolve())
        sched = importlib.import_module(SCHED_MODULE)
        probe["scheduler_file"] = str(Path(sched.__file__).resolve())
        probe["scheduler_sha256"] = scheduler_source_sha256(
            probe["scheduler_file"])
        probe["vllm_version"] = getattr(vllm, "__version__", None)
        if probe["source_root"] is None:
            probe["source_root"] = str(
                Path(vllm.__file__).resolve().parent)
        probe["vllm_available"] = True
    except Exception as exc:  # no vllm on this host, or wrong-source load
        probe["load_error"] = f"{type(exc).__name__}: {exc}"
    try:  # torch/CUDA context is informational, never fatal
        import torch
        probe["torch_version"] = getattr(torch, "__version__", None)
        probe["cuda_version"] = getattr(torch.version, "cuda", None)
    except Exception:
        pass
    return probe


def verify_identity(probe, manifest, role):
    """Raise SourceIdentityMismatch unless the probe proves the manifest's
    candidate source was the one actually imported.

    The expected scheduler hash is manifest.resulting_source_sha256 when
    present (modified candidate), otherwise manifest.source_sha256."""
    if probe.get("role") != role:
        raise SourceIdentityMismatch(
            f"probe role {probe.get('role')!r} does not match the required "
            f"role {role!r}", probe)
    if not probe.get("vllm_available"):
        raise SourceIdentityMismatch(
            "probe did NOT prove the candidate source loaded ("
            f"{probe.get('load_error', 'vllm unavailable')})", probe)
    expected = getattr(manifest, "resulting_source_sha256", None) \
        or manifest.source_sha256
    if not expected:
        raise SourceIdentityMismatch(
            "manifest records no source hash to verify against", probe)
    actual = probe.get("scheduler_sha256")
    if actual != expected:
        raise SourceIdentityMismatch(
            f"scheduler actually imported from "
            f"{probe.get('scheduler_file')} (sha256 {actual}), expected "
            f"sha256 {expected} for candidate "
            f"{getattr(manifest, 'candidate_id', '?')}", probe)
    return True


def identity_json(probe):
    """Stable JSON serialization for source_identity.json artifacts."""
    return json.dumps(probe, indent=2, sort_keys=True, default=str) + "\n"
