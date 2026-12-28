"""Restore gitignored raw evidence from the bundled zip archives in evidence/.

Usage:
    python3 scripts/restore_evidence.py [--force]

Verifies SHA-256 against evidence/SHA256SUMS, then extracts:
  - evidence/g02-real-evidence.zip   -> agent-runs/g02-real/
  - evidence/pinned-source-archive.zip -> cache/source/scheduler-source.tar.gz

Idempotent: existing files are kept unless --force is passed.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence"
BUNDLES = ("g02-real-evidence.zip", "pinned-source-archive.zip")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_sums() -> dict[str, str]:
    sums = {}
    for line in (EVIDENCE / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, rel = line.split(None, 1)
        sums[Path(rel).name] = digest
    return sums


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="overwrite existing files")
    args = parser.parse_args(argv)

    sums = load_sums()
    for name in BUNDLES:
        path = EVIDENCE / name
        if not path.is_file():
            print("MISSING BUNDLE:", path)
            return 1
        actual = sha256(path)
        expected = sums.get(name)
        if expected != actual:
            print(f"SHA256 MISMATCH {name}: expected {expected}, got {actual}")
            return 1
        print(f"VERIFIED {name}: {actual}")
        with zipfile.ZipFile(path) as zf:
            members = [m for m in zf.namelist()
                       if m.startswith(("agent-runs/g02-real/", "cache/source/scheduler-source.tar.gz"))]
            extracted = 0
            for member in members:
                dest = ROOT / member
                if dest.is_file() and not args.force:
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(zf.read(member))
                extracted += 1
            print(f"  {extracted} files restored ({len(members)} in bundle)")
    print("STATUS: EVIDENCE READY")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
