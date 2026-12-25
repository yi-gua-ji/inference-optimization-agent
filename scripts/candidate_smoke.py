"""C4-07 candidate loading verification (server-side)."""
import glob
import json
import os
import sys

sys.path.insert(0, ".")
from evaluation.candidate_loader import assert_candidate_loaded
from evaluation.candidate_workspace import load_manifest
from evaluation.source_identity import SourceIdentityMismatch


def latest_attempt(workspace):
    import glob as _g
    found = sorted(_g.glob(os.path.join(workspace, "**", "manifest.json"), recursive=True))
    if found:
        return os.path.dirname(found[-1])
    dirs = sorted(d for d in glob.glob(os.path.join(workspace, "attempt-*"))
                  if os.path.isdir(d))
    if not dirs:
        raise FileNotFoundError("no attempt dir in " + workspace)
    return dirs[-1]


def probe(cand):
    ws = latest_attempt("candidate-workspaces/" + cand)
    # load_manifest() expects the attempt DIRECTORY and joins
    # "manifest.json" internally; passing the file path would produce
    # "manifest.json/manifest.json" (NotADirectoryError).
    # It returns (manifest, record) -- verify_identity needs the record
    # object, not the tuple.
    manifest, _record = load_manifest(ws)
    p = assert_candidate_loaded(ws, manifest, "verify-" + cand)
    print("IDENTITY-OK", cand, "scheduler_sha256=",
          str(p.get("scheduler_sha256"))[:16], "loaded_from=",
          p.get("scheduler_file"))


def mismatch(cand_a, cand_b):
    ma, _ra = load_manifest(latest_attempt(
        "candidate-workspaces/" + cand_a))
    try:
        assert_candidate_loaded(latest_attempt(
            "candidate-workspaces/" + cand_b), ma, "mismatch")
        print("ERROR: mismatch NOT detected")
        sys.exit(1)
    except SourceIdentityMismatch as exc:
        print("REJECTED-AS-EXPECTED:", type(exc).__name__)


if __name__ == "__main__":
    if sys.argv[1] == "probe":
        probe(sys.argv[2])
    else:
        mismatch(sys.argv[2], sys.argv[3])
