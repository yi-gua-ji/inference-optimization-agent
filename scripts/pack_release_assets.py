"""Read-only packer for GitHub Release evidence bundles (run on chunge).

Usage:
    python3 scripts/pack_release_assets.py --out-dir release-assets

Creates zip bundles for the gitignored raw evidence required to reproduce
G-02 and Phase F on a new machine, plus SHA256SUMS. Never modifies or deletes
any source file.
"""
from __future__ import annotations

import argparse
import hashlib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

BUNDLES = {
    "g02-real-evidence.zip": ("agent-runs/g02-real",),
    "pinned-source-archive.zip": ("cache/source/scheduler-source.tar.gz",),
    "phase-f-evidence.zip": (
        "acceptance-runs/c4-07-noop-formal-v1",
        "acceptance-runs/c4-08-patch001",
        "acceptance-runs/c4-08-patch001-l4",
        "acceptance-runs/c4-08-patch002",
        "acceptance-runs/c4-08-patch002-l4",
        "candidate-workspaces",
        "archives",
    ),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def add_path(zf: zipfile.ZipFile, path: Path) -> int:
    if path.is_file():
        if "__pycache__" in path.parts:
            return 0
        zf.write(path, path.relative_to(ROOT).as_posix())
        return 1
    count = 0
    for child in sorted(path.rglob("*")):
        if child.is_file() and "__pycache__" not in child.parts:
            zf.write(child, child.relative_to(ROOT).as_posix())
            count += 1
    return count


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "release-assets")
    args = parser.parse_args(argv)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for name, rels in BUNDLES.items():
        targets = [ROOT / rel for rel in rels]
        missing = [str(p.relative_to(ROOT)) for p in targets if not p.exists()]
        if missing:
            print(f"SKIP {name}: missing {missing}")
            continue
        dest = out_dir / name
        with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            count = sum(add_path(zf, p) for p in targets)
        digest = sha256(dest)
        rows.append(f"{digest}  release-assets/{name}")
        print(f"PACKED {name}: {count} files, {dest.stat().st_size} bytes, sha256={digest}")

    sums = out_dir / "SHA256SUMS"
    sums.write_text("\n".join(rows) + "\n", encoding="utf-8")
    print("WROTE", sums, "entries=", len(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
