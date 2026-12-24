"""Build source_identity.json for the frozen scheduler-patch-002 candidate."""
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, ".")
from evaluation.candidate_workspace import load_manifest

ACC = Path("acceptance-runs/c4-08-patch002")
CAND_DIR = Path("candidate-workspaces/scheduler-patch-002/attempt-0001")
manifest, record = load_manifest(str(CAND_DIR))
SRC = CAND_DIR / "source"

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

record_out = {
    "attempt": manifest.attempt,
    "candidate_id": manifest.candidate_id,
    "base_commit": manifest.base_commit,
    "base_worktree": record["base_worktree"],
    "workspace": record["workspace_path"],
    "source_root": str(SRC.resolve()),
    "patch_spec": record["patch_spec"],
    "patch_sha256": manifest.patch_sha256,
    "base_source_sha256": manifest.base_source_sha256,
    "resulting_source_sha256": manifest.resulting_source_sha256,
    "modified_files": manifest.modified_files,
    "modified_files_sha256": manifest.modified_files_sha256,
    "identity_sha256": manifest.identity_sha256(),
    "python_version": sys.version.split()[0],
    "platform": os.name,
    "kv_cache_manager_sha256": sha(
        SRC / "vllm/v1/core/kv_cache_manager.py"),
    "scheduler_sha256": sha(SRC / "vllm/v1/core/sched/scheduler.py"),
    "baseline_kv_cache_manager_sha256": sha(
        Path("/tmp/micro-src/vllm/v1/core/kv_cache_manager.py")),
    "baseline_scheduler_sha256": sha(
        Path("/tmp/micro-src/vllm/v1/core/sched/scheduler.py")),
    "pinned_source_unmodified": (
        sha(Path("/tmp/micro-src/vllm/v1/core/sched/scheduler.py"))
        == manifest.base_source_sha256),
}
(ACC / "source_identity.json").write_text(
    json.dumps(record_out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(json.dumps(record_out, indent=2, sort_keys=True))
