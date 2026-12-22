"""F-02 C1: create the frozen scheduler-patch-001 candidate workspace.

Run on the server from the project root:
    python3 acceptance-runs/c4-08-patch001/create_patch001.py
"""
import json
import sys

sys.path.insert(0, ".")
from evaluation.candidate_workspace import create_candidate

ACC = "acceptance-runs/c4-08-patch001"

manifest = create_candidate(
    "scheduler-patch-001", "candidate",
    patch_spec={"apply_patch_file": f"{ACC}/c1-coordinator-fastpath.diff"},
    base_worktree="/tmp/micro-src",
    base_commit="01efc7ef781391e744ed08c3292817a773d654e6")

record = json.load(open(f"{manifest.workspace_path}/manifest.json"))
with open(f"{ACC}/candidate-manifest.json", "w", encoding="utf-8") as fh:
    fh.write(json.dumps(record, indent=2, sort_keys=True) + "\n")
print("workspace:", manifest.workspace_path)
print("candidate_id:", manifest.candidate_id, "attempt:", manifest.attempt)
print("base_source_sha256:", manifest.base_source_sha256)
print("resulting_source_sha256:", manifest.resulting_source_sha256)
print("modified_files:", manifest.modified_files)
print("modified_files_sha256:", manifest.modified_files_sha256)
print("patch_sha256:", manifest.patch_sha256)
print("identity_sha256:", manifest.identity_sha256())
