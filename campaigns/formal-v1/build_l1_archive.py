"""Build a FRESH source archive of the frozen noop candidate for the 46
upstream Scheduler tests.

The archive is built at run time from candidate-workspaces/noop/attempt-0003/source.
The OLD cache/source/scheduler-source.tar.gz is explicitly NOT used. The pax
'comment' carries the pinned scheduler revision tag expected by scheduler_tests.py.
"""
import json
import os
import sys
import tarfile
from pathlib import Path

ROOT = Path("/home/ycg/experiments/inference-optimization-agent")
os.chdir(str(ROOT))
sys.path.insert(0, str(ROOT))

import ioa.scheduler_tests as st  # noqa: E402

ACC = ROOT / "acceptance-runs" / "c4-07-noop-formal-v1"
SRC = ROOT / "candidate-workspaces" / "noop" / "attempt-0003" / "source"
OUT = ACC / "l1" / "noop-source.tar.gz"


def main():
    if not (SRC / "tests" / "v1" / "core" / "test_scheduler.py").is_file():
        raise SystemExit("noop source has no upstream scheduler tests")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        OUT.unlink()
    with tarfile.open(str(OUT), "w:gz",
                      pax_headers={"comment": st.REVISION}) as archive:
        for child in sorted(SRC.iterdir()):
            archive.add(str(child), arcname=child.name, recursive=True)
    # Verify the archive really carries the tag and the candidate scheduler.
    with tarfile.open(str(OUT), "r:gz") as check:
        tag = check.pax_headers.get("comment")
        names = check.getnames()
    tests_present = any(n.endswith("tests/v1/core/test_scheduler.py") for n in names)
    import hashlib
    out = {
        "archive": str(OUT),
        "archive_sha256": hashlib.sha256(OUT.read_bytes()).hexdigest(),
        "built_from": str(SRC),
        "pax_comment": tag,
        "expected_revision": st.REVISION,
        "revision_ok": tag == st.REVISION,
        "upstream_tests_present": tests_present,
        "old_cached_archive_used": False,
        "old_cached_archive": "cache/source/scheduler-source.tar.gz (NOT USED)",
    }
    (ACC / "l1" / "fresh_archive.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0 if (out["revision_ok"] and out["upstream_tests_present"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
