"""P0-4.1: resolve the base_commit provenance for the noop campaign.

The manifest base_commit field was recorded as "unknown" at workspace
creation because /tmp/micro-src is a git ARCHIVE extraction (no .git).
The real pinned revision IS recoverable and is written here as
INFORMATIONAL keys only - the identity-bearing `base_commit` field is
left untouched so every hash-bound artifact stays valid:

  provenance chain:
  1. scheduler_tests.REVISION = 01efc7ef781391e744ed08c3292817a773d654e6
     (the pinned vLLM 0.10.2 scheduler revision of this project).
  2. cache/source/scheduler-source.tar.gz - the ORIGINAL git archive from
     fixture-creation time - carries pax comment
     comment=01efc7ef781391e744ed08c3292817a773d654e6 (independently
     re-verified by this script from the archive bytes).
  3. The L1 fresh archive of this campaign is tagged with the same
     revision and passed all 46 upstream scheduler tests.
  4. Hash chain: baseline scheduler sha256 caafaae5... == noop base
     source sha256; noop resulting scheduler sha256 3041a6e3... ==
     caafaae5 + exactly one comment line (patch_sha256 f96fbc37...).
"""
import json
import os
import stat
import time
import tarfile
from pathlib import Path

ROOT = Path("/home/ycg/experiments/inference-optimization-agent")
sys_path = str(ROOT)
import sys  # noqa: E402
sys.path.insert(0, sys_path)

NOOP_WS = ROOT / "candidate-workspaces" / "noop" / "attempt-0003"
BASE_WS = ROOT / "candidate-workspaces" / "baseline" / "attempt-0005"
ACC = ROOT / "acceptance-runs" / "c4-07-noop-formal-v1"
OLD_ARCHIVE = ROOT / "cache" / "source" / "scheduler-source.tar.gz"

RESOLVED = "01efc7ef781391e744ed08c3292817a773d654e6"
PROVENANCE = (
    "Pinned vLLM 0.10.2 scheduler revision enforced by "
    "scheduler_tests.REVISION. Independently verified: (1) the original "
    "cache/source/scheduler-source.tar.gz (real git archive from "
    "fixture-creation time) carries pax comment "
    "comment=%s; (2) the L1 fresh archive of this campaign is tagged with "
    "the same revision and passed all 46 upstream scheduler tests. Hash "
    "chain: baseline/base scheduler sha256 caafaae52e1984c9cc0bb157e19b114a"
    "b008b51b730412af89a111ee0a70f42a == noop base_source_sha256; noop "
    "resulting_source_sha256 3041a6e3a25902141063cdd3157523844d4eab8d9a235f"
    "03a50805dcd2c02744 = caafaae5... + exactly one comment line "
    "(patch_sha256 f96fbc37509d4d8f7e2edc344027e47601d839e52e99c88a4d9d5be1"
    "23cb5d15). The 'unknown' base_commit was a bookkeeping gap of "
    "create_candidate(base_commit='unknown'), not a hash-chain gap."
    % RESOLVED)
NOTE_KEY = "base_commit_correction_utc"


def make_writable(path):
    os.chmod(path, stat.S_IRUSR | stat.S_IWUSR | stat.S_IRGRP | stat.S_IROTH)


def refreeze(path):
    os.chmod(path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)


def patch_manifest(workspace):
    from evaluation.candidate_workspace import manifest_from_record
    path = workspace / "manifest.json"
    before = json.loads(path.read_text(encoding="utf-8"))
    identity_before = manifest_from_record(before).identity_sha256()
    make_writable(path)
    record = dict(before)
    record["base_commit_resolved"] = RESOLVED
    record["base_commit_provenance"] = PROVENANCE
    record[NOTE_KEY] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    refreeze(path)
    after = json.loads(path.read_text(encoding="utf-8"))
    identity_after = manifest_from_record(after).identity_sha256()
    assert identity_before == identity_after, \
        "identity changed while patching %s" % path
    return {"path": str(path),
            "base_commit_before": before.get("base_commit"),
            "identity_unchanged": identity_before == identity_after,
            "identity": identity_before[:16] + "..."}


def verify_old_archive():
    """Independently re-verify the pax comment of the ORIGINAL git archive."""
    with tarfile.open(str(OLD_ARCHIVE), "r:gz") as archive:
        return archive.pax_headers.get("comment")


def main():
    comment = verify_old_archive()
    assert comment == RESOLVED, \
        "original archive pax comment %r != %s" % (comment, RESOLVED)
    results = [patch_manifest(NOOP_WS), patch_manifest(BASE_WS)]
    frozen_path = ACC / "frozen.json"
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    frozen.setdefault("source_commit", {})
    frozen["source_commit"]["base_commit_resolved"] = RESOLVED
    frozen["source_commit"]["base_commit_provenance"] = PROVENANCE
    frozen["source_commit"]["original_archive_pax_comment"] = comment
    frozen["source_commit"]["base_commit_correction_utc"] = time.strftime(
        "%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    frozen_path.write_text(json.dumps(frozen, indent=2) + "\n",
                           encoding="utf-8")
    print(json.dumps({"original_archive_pax_comment": comment,
                      "manifests": results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
