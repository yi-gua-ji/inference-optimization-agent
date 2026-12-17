"""Commit C4-03: four-level acceptance pipeline with resumable state.

Runs ON THE SERVER (same layout conventions as the micro benchmark). Each
completed stage is recorded atomically into acceptance-runs/<campaign>/
state.json together with its evidence record (candidate identity bound),
so an interrupted run resumes without re-executing finished stages.

    python -m evaluation.pipeline --campaign c4-05a \
        --stages L1,L2 --suite smoke
"""
import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

from evaluation.acceptance_evidence import level_record
from evaluation.acceptance_policy import AcceptancePolicy
from evaluation.acceptance_schema import CandidateManifest

ROOT = Path(__file__).resolve().parents[1]
SERVER_ENV = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
              "OPENBLAS_NUM_THREADS": "1", "PYTHONHASHSEED": "42",
              "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
              "HF_HUB_CACHE": "cache/test-fixtures"}
PYTHON = ".venv/bin/python"


def atomic_write(path, payload):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def source_identity():
    scheduler_py = ROOT / "microbench" / "scheduler_fixture.py"
    return hashlib.sha256(scheduler_py.read_bytes()).hexdigest()


def run_stage_l1(run_dir, manifest, suite):
    command = [PYTHON, "scheduler_tests.py",
               "--source-archive", "cache/source/scheduler-source.tar.gz",
               "--site-packages", ".venv/lib/python3.10/site-packages",
               "--fixture-cache", "cache/test-fixtures", "--suite", suite]
    completed = subprocess.run(command, cwd=ROOT, capture_output=True,
                               text=True, timeout=7200,
                               env={**os.environ, **SERVER_ENV})
    passed = completed.returncode == 0
    record = level_record(manifest, "L1",
                          {"passed": passed,
                           "suite": suite,
                           "stdout_tail": completed.stdout[-500:]},
                          execution_status="succeeded" if passed
                          else "failed")
    (run_dir / "L1").mkdir(parents=True, exist_ok=True)
    (run_dir / "L1" / "evidence.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def run_stage_l2(run_dir, manifest, worktree):
    out_dir = run_dir / "L2" / "golden"
    command = [PYTHON, "-m", "microbench.benchmark_scheduler",
               "--worktree", worktree,
               "--golden", "experiments/microbenchmark/golden",
               "--gc-policy", "off_timed", "--samples", "30",
               "--warmup", "10", "--batch-id", "l2-golden",
               "--output", str(out_dir)]
    completed = subprocess.run(command, cwd=ROOT, capture_output=True,
                               text=True, timeout=3600,
                               env={**os.environ, **SERVER_ENV})
    golden_passed = completed.returncode == 0
    invalid = 0
    if golden_passed:
        summary = json.loads(next(out_dir.glob("summary-*.json"))
                             .read_text(encoding="utf-8"))
        invalid = sum(len(v["invalid_sample_ids"]) for v in
                      summary["correctness"].values())
        golden_passed = invalid == 0
    record = level_record(manifest, "L2",
                          {"golden_passed": golden_passed,
                           "invalid_samples": invalid,
                           "model_output_passed": None,
                           "note": "Qwen3-8B output consistency pending "
                                   "(GPU block)"},
                          execution_status="succeeded")
    (run_dir / "L2").mkdir(parents=True, exist_ok=True)
    (run_dir / "L2" / "evidence.json").write_text(
        json.dumps(record, indent=2, allow_nan=False) + "\n",
        encoding="utf-8")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True)
    parser.add_argument("--stages", default="L1,L2")
    parser.add_argument("--suite", default="smoke")
    parser.add_argument("--worktree", default="/tmp/micro-src")
    args = parser.parse_args()
    run_dir = ROOT / "acceptance-runs" / args.campaign
    run_dir.mkdir(parents=True, exist_ok=True)
    state_path = run_dir / "state.json"
    scheduler_sha = hashlib.sha256(
        (ROOT / "microbench" / "scheduler_fixture.py").read_bytes())
    manifest = CandidateManifest(
        candidate_id=args.campaign, base_commit="01efc7ef781391e744ed08c3292"
        "817a773d654e6",
        patch_sha256="no-patch-reference-run",
        source_sha256=scheduler_sha.hexdigest(),
        environment_sha256=hashlib.sha256(
            json.dumps(SERVER_ENV, sort_keys=True).encode()).hexdigest(),
        attempt=1)
    atomic_write(run_dir / "candidate.json", manifest.to_dict())
    state = json.loads(state_path.read_text(encoding="utf-8")) \
        if state_path.is_file() else {"completed_stages": [], "stages": {}}
    identity = manifest.identity_sha256()
    for stage in args.stages.split(","):
        if stage in state["completed_stages"]:
            print(f"[pipeline] {stage} already completed, skipping",
                  flush=True)
            continue
        started = time.monotonic()
        if stage == "L1":
            record = run_stage_l1(run_dir, manifest, args.suite)
        elif stage == "L2":
            record = run_stage_l2(run_dir, manifest, args.worktree)
        else:
            print(f"[pipeline] stage {stage} not driven by this runner "
                  "(L3 uses aa_driver, L4 uses the GPU benchmark)",
                  flush=True)
            continue
        state["stages"][stage] = record
        state["completed_stages"].append(stage)
        state["candidate_identity_sha256"] = identity
        atomic_write(state_path, state)
        print(f"[pipeline] {stage} done in "
              f"{time.monotonic() - started:.1f}s", flush=True)
    print("[pipeline] stages complete for", args.campaign, flush=True)


if __name__ == "__main__":
    main()
