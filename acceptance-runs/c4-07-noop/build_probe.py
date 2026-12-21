"""q6_build: probe the actual noop candidate import and verify identity."""
import glob
import json
import os
import sys

sys.path.insert(0, os.getcwd())
from evaluation.candidate_workspace import load_manifest, source_root_of
from evaluation.source_identity import (
    SourceIdentityMismatch,
    probe_source_identity,
    verify_identity,
)

ACC = "acceptance-runs/c4-07-noop"
attempts = sorted(glob.glob("candidate-workspaces/noop/attempt-*"))
if not attempts:
    raise SystemExit("no noop attempt dir")
ws = attempts[-1]
manifest, record = load_manifest(ws)
probe = probe_source_identity(worktree=str(source_root_of(ws)),
                              role="q6-build")
verify_identity(probe, manifest, "q6-build")
out = {
    "workspace": ws,
    "candidate_id": manifest.candidate_id,
    "attempt": manifest.attempt,
    "identity_sha256": manifest.identity_sha256(),
    "resulting_source_sha256": manifest.resulting_source_sha256,
    "probe": probe,
}
with open(os.path.join(ACC, "source_identity.json"), "w",
          encoding="utf-8") as fh:
    fh.write(json.dumps(out, indent=2, sort_keys=True, default=str) + "\n")
print("Q6-BUILD IDENTITY-OK", manifest.candidate_id, manifest.attempt)
