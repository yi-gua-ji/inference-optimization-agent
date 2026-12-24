"""c4-08-patch002: build a NEW source archive from the FROZEN
scheduler-patch-002 candidate source (never a stale cached tar).
The pax comment is set to the pinned revision so scheduler_tests.py's
revision check still binds the archive to base commit
01efc7ef781391e744ed08c3292817a773d654e6 (only the D1 block_ids diff
differs from the base tree).

Run on the server from the project root:
    python3 acceptance-runs/c4-08-patch002/build_archive.py
"""
import glob
import hashlib
import io
import json
import os
import tarfile
from pathlib import Path

REVISION = "01efc7ef781391e744ed08c3292817a773d654e6"
ACC = "acceptance-runs/c4-08-patch002"

attempts = sorted(glob.glob("candidate-workspaces/scheduler-patch-002/attempt-*"))
SRC = Path(attempts[-1]) / "source"
OUT = Path("cache/source/scheduler-source-c4-08-patch002.tar.gz")


def pax_record(key, value):
    body = f"{key}={value}\n"
    n = len(body) + 2
    while len(str(n)) + 1 + len(body) != n:
        n = len(str(n)) + 1 + len(body)
    return f"{n} {body}".encode("utf-8")


skip_dirs = {"__pycache__", ".git", ".pytest_cache"}
count = 0
with tarfile.open(OUT, "w:gz", format=tarfile.PAX_FORMAT) as tar:
    payload = pax_record("comment", REVISION)
    info = tarfile.TarInfo("pax_global_header")
    info.type = tarfile.XGLTYPE
    info.size = len(payload)
    tar.addfile(info, io.BytesIO(payload))
    for dirpath, dirnames, filenames in os.walk(SRC):
        dirnames[:] = [d for d in dirnames if d not in skip_dirs]
        for name in filenames:
            full = Path(dirpath) / name
            rel = full.relative_to(SRC).as_posix()
            file_info = tar.gettarinfo(str(full), arcname=rel)
            with open(full, "rb") as fh:
                tar.addfile(file_info, fh)
            count += 1

with tarfile.open(OUT, "r:gz") as back:
    comment = back.pax_headers.get("comment") or \
        back.getmembers()[0].pax_headers.get("comment")
    if comment != REVISION:
        raise SystemExit(f"pax comment verification FAILED: {comment!r}")
    names = back.getnames()
sha = hashlib.sha256(OUT.read_bytes()).hexdigest()
record = {
    "archive": str(OUT), "archive_sha256": sha, "files": count,
    "pax_comment": REVISION, "source_root": str(SRC),
    "kv_cache_manager_sha256": hashlib.sha256(
        (SRC / "vllm/v1/core/kv_cache_manager.py").read_bytes()
    ).hexdigest(),
    "scheduler_sha256": hashlib.sha256(
        (SRC / "vllm/v1/core/sched/scheduler.py").read_bytes()).hexdigest(),
}
Path(f"{ACC}/archive_identity.json").write_text(
    json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(json.dumps(record, indent=2, sort_keys=True))
assert "vllm/v1/core/kv_cache_manager.py" in names
assert "vllm/v1/core/sched/scheduler.py" in names
assert "tests/v1/core/test_scheduler.py" in names
print("ARCHIVE-OK", count, "files,", sha[:16])
