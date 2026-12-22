"""c4-08 build probe: prove WHICH scheduler AND coordinator source a
process actually imports from the frozen scheduler-patch-001 workspace.

Run on the server from the project root:
    python3 acceptance-runs/c4-08-patch001/build_probe.py
"""
import glob
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.getcwd())
from evaluation.candidate_workspace import load_manifest, source_root_of
from evaluation.source_identity import (
    SourceIdentityMismatch,
    probe_source_identity,
    verify_identity,
)

ACC = "acceptance-runs/c4-08-patch001"
COORD_MODULE = "vllm.v1.core.kv_cache_coordinator"

attempts = sorted(glob.glob("candidate-workspaces/scheduler-patch-001/attempt-*"))
if not attempts:
    raise SystemExit("no scheduler-patch-001 attempt dir")
ws = attempts[-1]
manifest, record = load_manifest(ws)
probe = probe_source_identity(worktree=str(source_root_of(ws)),
                              role="c4-08-build")
verify_identity(probe, manifest, "c4-08-build")

# The coordinator is the actually-patched file: import it from the same
# source root and record the hash of the file that WAS imported, bound
# against manifest.modified_files_sha256.
import importlib
coord = importlib.import_module(COORD_MODULE)
coord_file = str(Path(coord.__file__).resolve())
coord_sha256 = hashlib.sha256(open(coord_file, "rb").read()).hexdigest()
expected_coord = manifest.modified_files_sha256[COORD_MODULE.replace(".", "/") + ".py"]
coord_ok = coord_sha256 == expected_coord

out = {
    "workspace": ws,
    "candidate_id": manifest.candidate_id,
    "attempt": manifest.attempt,
    "identity_sha256": manifest.identity_sha256(),
    "base_commit": record.get("base_commit"),
    "resulting_source_sha256": manifest.resulting_source_sha256,
    "scheduler_unchanged_note":
        "apply_patch_file touches kv_cache_coordinator.py only; "
        "resulting_source_sha256 (scheduler scope) equals the base hash "
        "by design and the coordinator is bound via modified_files_sha256",
    "probe": probe,
    "coordinator_file": coord_file,
    "coordinator_sha256": coord_sha256,
    "coordinator_expected_sha256": expected_coord,
    "coordinator_identity_ok": coord_ok,
}
with open(os.path.join(ACC, "source_identity.json"), "w",
          encoding="utf-8") as fh:
    fh.write(json.dumps(out, indent=2, sort_keys=True, default=str) + "\n")
print("C4-08 BUILD IDENTITY-OK", manifest.candidate_id, manifest.attempt,
      "coordinator_identity_ok=", coord_ok)
if not coord_ok:
    raise SystemExit(1)
