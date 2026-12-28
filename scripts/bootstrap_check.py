"""Check that a fresh checkout has all required assets and valid SHA-256s."""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

LAYER1 = (
    "README.md",
    "pyproject.toml",
    "requirements.txt",
    "requirements-test.txt",
    "requirements-wsl.lock",
    "ioa/demo.py",
    "ioa/scheduler_tests.py",
    "evaluation/tasks.json",
    "evaluation/oracles/tasks.json",
    "evaluation/acceptance_policy_v2.json",
    "experiments/agent/campaign_manifest.json",
    "experiments/agent/source_manifest.json",
    "experiments/agent/PHASE_G02_RESULTS.md",
    "experiments/figures/project_overview.png",
    "experiments/figures/g02_results.png",
    "examples/demo_replay.txt",
    "evidence/g02-real-evidence.zip",
    "evidence/pinned-source-archive.zip",
    "evidence/SHA256SUMS",
    "scripts/restore_evidence.py",
    "data/memory/snapshots/experiences-8a843d1a2872.sqlite3",
    "docs/BOOTSTRAP.md",
    "docs/REPRODUCIBILITY.md",
    "docs/DOCKER.md",
    "docs/TECHNICAL_REPORT.md",
    "docs/RESUME_VARIANTS.md",
    "docs/INTERVIEW_PREP.md",
    "Dockerfile",
    "docker-compose.yml",
)

LAYER2 = (
    "agent-runs/g02-real/G02_RESULTS.json",
    "agent-runs/g02-real/attempt_ledger.json",
    "agent-runs/g02-real/memory_only/T12/r01/attempt-0001/trace.jsonl",
    "agent-runs/g02-real/memory_only/T12/r01/attempt-0001/evaluation.json",
    "cache/source/scheduler-source.tar.gz",
)

EXPECTED_SHA = {
    "data/memory/snapshots/experiences-8a843d1a2872.sqlite3":
        "8a843d1a2872",
    "examples/demo_replay.txt":
        "0a1e42983c735d412c9c3038f484bbe3004f2900773488a3e39a5afba8e09226",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict", action="store_true",
                        help="require Layer 2 raw evidence bundles as well")
    args = parser.parse_args(argv)

    missing_l1 = [p for p in LAYER1 if not (ROOT / p).is_file()]
    missing_l2 = [p for p in LAYER2 if not (ROOT / p).is_file()]
    hash_errors = []
    sums_path = ROOT / "evidence" / "SHA256SUMS"
    if sums_path.is_file():
        for line in sums_path.read_text(encoding="utf-8").splitlines():
            digest, rel = line.split(None, 1)
            name = Path(rel).name
            bundle = ROOT / "evidence" / name
            if bundle.is_file() and sha256(bundle) != digest:
                hash_errors.append(f"evidence/{name}: SHA256SUMS mismatch")
    for rel, expected in EXPECTED_SHA.items():
        path = ROOT / rel
        if path.is_file():
            actual = sha256(path)
            ok = actual.startswith(expected) if len(expected) < 64 else actual == expected
            if not ok:
                hash_errors.append(f"{rel}: expected {expected}..., got {actual}")

    print("Layer 1 (Git):", len(LAYER1) - len(missing_l1), "/", len(LAYER1))
    print("Layer 2 (Release bundles):", len(LAYER2) - len(missing_l2), "/", len(LAYER2))
    print("SHA-256 checks:", "OK" if not hash_errors else "FAILED")
    for err in hash_errors:
        print("  HASH ERROR:", err)
    for rel in missing_l1:
        print("  MISSING L1:", rel)
    bundled_ready = ((ROOT / "evidence/g02-real-evidence.zip").is_file()
                     and (ROOT / "evidence/pinned-source-archive.zip").is_file())
    unrecoverable = [p for p in missing_l2 if not bundled_ready]
    for rel in missing_l2:
        tag = "RECOVERABLE (scripts/restore_evidence.py)" if bundled_ready else "MISSING L2"
        print(f"  {tag}: {rel}")
    if missing_l1 or hash_errors or (args.strict and unrecoverable):
        print("STATUS: INCOMPLETE (see docs/BOOTSTRAP.md)")
        return 1
    print("STATUS: READY" + (" (STRICT)" if args.strict else " (Layer 1; run --strict after evidence restore)"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
