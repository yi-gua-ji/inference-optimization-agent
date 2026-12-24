"""Write SHA256SUMS for the patch002 acceptance artifacts (run on server)."""
import hashlib
from pathlib import Path

ACC = Path("acceptance-runs/c4-08-patch002")
SKIP_DIRS = {"__pycache__"}
SKIP_NAMES = {"SHA256SUMS", "make_sha256sums.py", "d1_probe.py",
              "targeted-regression-first.log"}


def main():
    rows = []
    for path in sorted(ACC.rglob("*")):
        if not path.is_file():
            continue
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if path.name in SKIP_NAMES:
            continue
        rel = path.relative_to(ACC).as_posix()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        rows.append(f"{digest}  {rel}")
    payload = "\n".join(rows) + "\n"
    (ACC / "SHA256SUMS").write_text(payload, encoding="utf-8")
    print(len(rows), "entries written to", ACC / "SHA256SUMS")


if __name__ == "__main__":
    main()
