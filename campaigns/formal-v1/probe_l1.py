"""L1 build-level identity probe for the noop candidate (REAL vllm import).

Uses probe_source_identity + verify_identity against the frozen noop manifest
and records the scheduler.__file__/SHA that THIS process actually imported.
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path("/home/ycg/experiments/inference-optimization-agent")
os.chdir(str(ROOT))
sys.path.insert(0, str(ROOT))

from evaluation.candidate_workspace import load_manifest, source_root_of  # noqa: E402
from evaluation.source_identity import (  # noqa: E402
    SourceIdentityMismatch, probe_source_identity, verify_identity,
)

ACC = ROOT / "acceptance-runs" / "c4-07-noop-formal-v1"
NOOP = ROOT / "candidate-workspaces" / "noop" / "attempt-0003"
ROLE = "c4-07-formal-l1"


def main():
    manifest, _record = load_manifest(NOOP)
    source = source_root_of(NOOP)
    probe = probe_source_identity(worktree=str(source), role=ROLE)
    verify_ok, error = True, None
    try:
        verify_identity(probe, manifest, ROLE)
    except SourceIdentityMismatch as exc:
        verify_ok, error = False, exc.probe_summary

    passed = bool(verify_ok and probe.get("vllm_available"))
    out = {
        "candidate_identity_sha256": manifest.identity_sha256(),
        "attempt": manifest.attempt,
        "workspace": str(NOOP),
        "workspace_source": str(source),
        "probe": probe,
        "scheduler_file": probe.get("scheduler_file"),
        "scheduler_sha256": probe.get("scheduler_sha256"),
        "expected_scheduler_sha256": (manifest.resulting_source_sha256 or
                                      manifest.source_sha256),
        "verify_identity": verify_ok,
        "verify_error": error,
        "passed": passed,
    }
    l1 = ACC / "l1"
    l1.mkdir(parents=True, exist_ok=True)
    (l1 / "probe_identity.json").write_text(
        json.dumps(out, indent=2, allow_nan=False, default=str) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "passed": passed,
        "scheduler_file": out["scheduler_file"],
        "scheduler_sha256": out["scheduler_sha256"],
    }, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
