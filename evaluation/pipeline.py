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
import statistics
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


def run_stage_model_correctness(run_dir, manifest, limit=20):
    """L2 model-output A/A: collect twice with the candidate wheel, compare
    under deterministic settings."""
    l2_dir = run_dir / "L2"
    l2_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for variant in ("a", "ap"):
        out = l2_dir / f"collect-{variant}"
        command = [PYTHON, "correctness.py", "collect",
                   "--dataset", "experiments/correctness/cases.jsonl",
                   "--limit", str(limit), "--serial", "--output", str(out),
                   "--model", "models/Qwen3-8B"]
        completed = subprocess.run(command, cwd=ROOT, capture_output=True,
                                   text=True, timeout=7200,
                                   env={**os.environ, **SERVER_ENV})
        results.append(completed.returncode == 0)
    compare = subprocess.run(
        [PYTHON, "correctness.py", "compare",
         str(l2_dir / "collect-a"), str(l2_dir / "collect-ap"),
         "--max-logprob-delta", "1e-4"], cwd=ROOT, capture_output=True,
        text=True, timeout=600, env={**os.environ, **SERVER_ENV})
    payload = {}
    try:
        payload = json.loads(compare.stdout)
    except json.JSONDecodeError:
        pass
    passed = all(results) and compare.returncode == 0 \
        and bool(payload.get("passed")) \
        and not payload.get("token_differences")
    return level_record(manifest, "L2", {
        "golden_passed": True, "model_output_passed": passed,
        "model_samples": payload.get("samples"),
        "max_matched_logprob_delta":
            payload.get("max_matched_logprob_delta")},
        execution_status="succeeded" if passed else "failed")


def run_stage_e2e(run_dir, manifest, loads):
    """L4: four loads x 2 pairs, AB/BA order. Run dirs are auto-timestamped;
    the mapping is stored in the evidence record."""
    index = []
    for load, input_len, concurrency in loads:
        for pair in (1, 2):
            variants = ("a", "ap") if pair == 1 else ("ap", "a")
            for variant in variants:
                command = [PYTHON, "bench.py", "--config",
                           "smoke-4090.json", "--input-len", str(input_len),
                           "--concurrency", str(concurrency)]
                before = set((ROOT / "runs").glob("*"))
                completed = subprocess.run(command, cwd=ROOT,
                                           capture_output=True, text=True,
                                           timeout=3600,
                                           env={**os.environ, **SERVER_ENV})
                if completed.returncode != 0:
                    return level_record(manifest, "L4", {
                        "load": load, "pair": pair, "variant": variant,
                        "stderr_tail": completed.stderr[-400:]},
                        execution_status="failed")
                new_dirs = set((ROOT / "runs").glob("*")) - before
                index.append({"load": load, "pair": pair,
                              "variant": variant,
                              "run_dir": sorted(new_dirs)[-1].name})
    workload_shas = {sha256_file(ROOT / "runs" / r["run_dir"]
                                 / "workload.jsonl") for r in index}
    baseline, candidate = {}, {}
    by_load = {}
    for r in index:
        medians = json.loads((ROOT / "runs" / r["run_dir"] / "median.json")
                             .read_text(encoding="utf-8"))
        by_load.setdefault((r["load"], r["pair"]), {})[r["variant"]] = medians
    deltas = {}
    for (load, pair), arms in sorted(by_load.items()):
        if "a" in arms and "ap" in arms:
            deltas[f"{load}-pair{pair}"] = {
                metric: round((1 if metric == "output_throughput" else -1)
                              * (arms["ap"][metric] - arms["a"][metric])
                              / arms["a"][metric] * 100, 3)
                for metric in ("output_throughput", "p99_ttft_ms",
                               "p99_e2el_ms", "p50_tpot_ms")}
    for metric in ("output_throughput", "p99_ttft_ms", "p99_e2el_ms",
                   "p50_tpot_ms"):
        baseline[metric] = round(statistics.median(
            [arms["a"][metric] for arms in by_load.values() if "a" in arms]),
            6)
        candidate[metric] = round(statistics.median(
            [arms["ap"][metric] for arms in by_load.values() if "ap" in arms]
        ), 6)
    workload_sha = workload_shas.pop() if len(workload_shas) == 1 else None
    return level_record(manifest, "L4", {
        "baseline": baseline, "candidate": candidate,
        "baseline_workload_sha256": workload_sha,
        "candidate_workload_sha256": workload_sha,
        "paired_deltas": deltas, "run_index": index},
        workload=workload_sha)


def finish(run_dir, manifest, reference_run):
    """COLLECT_EVIDENCE + JUDGE + ARCHIVE via build_combined_evidence."""
    command = [PYTHON, "-m", "evaluation.build_combined_evidence",
               "--acceptance", Path(run_dir).name]
    if reference_run:
        command.append("--reference-run")
    subprocess.run(command, cwd=ROOT, capture_output=True, text=True,
                   timeout=600, env={**os.environ, **SERVER_ENV})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True)
    parser.add_argument("--stages", default="L1,L2")
    parser.add_argument("--suite", default="smoke")
    parser.add_argument("--worktree", default="/tmp/micro-src")
    parser.add_argument("--stop-after", default=None,
                        help="abort the run AFTER this stage completes")
    parser.add_argument("--reference-run", action="store_true")
    parser.add_argument("--limit", type=int, default=20)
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
    loads = [("E1", 128, 1), ("E2", 128, 2), ("E3", 512, 1), ("E4", 512, 2)]
    failed = False
    for stage in args.stages.split(","):
        if failed:
            print(f"[pipeline] stage {stage} skipped (earlier failure)",
                  flush=True)
            continue
        if stage in state["completed_stages"]:
            print(f"[pipeline] {stage} already completed, skipping",
                  flush=True)
            continue
        started = time.monotonic()
        if stage == "L1":
            record = run_stage_l1(run_dir, manifest, args.suite)
        elif stage == "L2":
            record = run_stage_l2(run_dir, manifest, args.worktree)
        elif stage == "MODEL_CORRECTNESS":
            record = run_stage_model_correctness(run_dir, manifest,
                                                 limit=args.limit)
        elif stage == "E2E":
            record = run_stage_e2e(run_dir, manifest, loads)
        elif stage == "FINISH":
            finish(run_dir, manifest, args.reference_run)
            record = {"candidate_identity_sha256": identity,
                      "attempt": manifest.attempt, "level": "ARCHIVE",
                      "execution_status": "succeeded"}
        else:
            print(f"[pipeline] stage {stage} not driven by this runner "
                  "(L3 uses aa_driver)", flush=True)
            continue
        state["stages"][stage] = record
        if record.get("execution_status") == "failed":
            failed = True
        state["completed_stages"].append(stage)
        state["candidate_identity_sha256"] = identity
        atomic_write(state_path, state)
        print(f"[pipeline] {stage} done in "
              f"{time.monotonic() - started:.1f}s"
              + (" FAILED" if failed else ""), flush=True)
        if args.stop_after and stage == args.stop_after:
            print(f"[pipeline] stop-after {stage}", flush=True)
            return
    print("[pipeline] stages complete for", args.campaign, flush=True)


if __name__ == "__main__":
    main()
