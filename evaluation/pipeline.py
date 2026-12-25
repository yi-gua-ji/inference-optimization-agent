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

# Stage dependency chain (P0-1 resume hardening): BUILD and L1 feed L2,
# L2 feeds MODEL_CORRECTNESS, which feeds E2E; FINISH closes the run. A
# required stage whose historical record is failed (or has an unknown
# execution status) blocks every downstream stage of THIS resume unless it
# is explicitly re-run in the same invocation and succeeds.
STAGE_CHAIN = ("BUILD", "L1", "L2", "MODEL_CORRECTNESS", "E2E", "FINISH")
KNOWN_STAGES = frozenset(STAGE_CHAIN)
REQUIRED_BEFORE = {
    "BUILD": (),
    "L1": (),
    "L2": ("BUILD", "L1"),
    "MODEL_CORRECTNESS": ("L2",),
    "E2E": ("L2", "MODEL_CORRECTNESS"),
    "FINISH": ("E2E",),
}
# On-disk artifact each completed_stages entry must still have for the
# completion to be trusted on resume (T39: a completed marker without its
# artifact is NOT trusted and the stage re-executes). MODEL_CORRECTNESS
# keeps no dedicated artifact - its state record is the evidence.
STAGE_EVIDENCE = {
    "BUILD": ("L1", "build.json"),
    "L1": ("L1", "evidence.json"),
    "L2": ("L2", "evidence.json"),
    "E2E": ("L4", "evidence.json"),
    "FINISH": ("verdict.json",),
}


def atomic_write(path, payload):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def source_identity():
    scheduler_py = ROOT / "microbench" / "scheduler_fixture.py"
    return hashlib.sha256(scheduler_py.read_bytes()).hexdigest()


def run_stage_l1(run_dir, manifest, suite):
    command = [PYTHON, "-m", "ioa.scheduler_tests",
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
    # A golden failure IS an executed failure: the main loop must gate all
    # later stages on it (T29).
    record = level_record(manifest, "L2",
                          {"golden_passed": golden_passed,
                           "invalid_samples": invalid,
                           "model_output_passed": None,
                           "note": "Qwen3-8B output consistency pending "
                                   "(GPU block)"},
                          execution_status="succeeded" if golden_passed
                          else "failed")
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
        command = [PYTHON, "-m", "ioa.correctness", "collect",
                   "--dataset", "experiments/correctness/cases.jsonl",
                   "--limit", str(limit), "--serial", "--output", str(out),
                   "--model", "models/Qwen3-8B"]
        completed = subprocess.run(command, cwd=ROOT, capture_output=True,
                                   text=True, timeout=7200,
                                   env={**os.environ, **SERVER_ENV})
        results.append(completed.returncode == 0)
    compare = subprocess.run(
        [PYTHON, "-m", "ioa.correctness", "compare",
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
                command = [PYTHON, "-m", "ioa.bench", "--config",
                           "configs/smoke-4090.json", "--input-len", str(input_len),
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
    # Per-load workload identity: each load's a/ap arms must share one
    # workload sha; different loads legitimately differ (T30/T31).
    loads_evidence = {}
    for load, _input_len, _concurrency in loads:
        load_runs = {r["variant"]: r for r in index if r["load"] == load}
        if not ("a" in load_runs and "ap" in load_runs):
            return level_record(manifest, "L4", {"load": load,
                                                 "error": "incomplete pair"},
                                execution_status="failed")
        medians = {}
        for variant, r in load_runs.items():
            medians[variant] = json.loads(
                (ROOT / "runs" / r["run_dir"] / "median.json")
                .read_text(encoding="utf-8"))
        sha_a = sha256_file(ROOT / "runs" / load_runs["a"]["run_dir"]
                            / "workload.jsonl")
        sha_ap = sha256_file(ROOT / "runs" / load_runs["ap"]["run_dir"]
                             / "workload.jsonl")
        if sha_a != sha_ap:
            return level_record(manifest, "L4", {
                "load": load, "workload_sha256_a": sha_a,
                "workload_sha256_ap": sha_ap,
                "error": "workload mismatch within pair"},
                execution_status="failed")
        metrics = ("output_throughput", "p99_ttft_ms", "p99_e2el_ms",
                   "p50_tpot_ms")
        loads_evidence[load] = {
            "baseline": {m: medians["a"][m] for m in metrics},
            "candidate": {m: medians["ap"][m] for m in metrics},
            "baseline_workload_sha256": sha_a,
            "candidate_workload_sha256": sha_ap,
            "run_index": [r for r in index if r["load"] == load]}
    deltas = {}
    by_pair = {}
    for r in index:
        medians = json.loads((ROOT / "runs" / r["run_dir"] / "median.json")
                             .read_text(encoding="utf-8"))
        by_pair.setdefault((r["load"], r["pair"]), {})[r["variant"]] = medians
    for (load, pair), arms in sorted(by_pair.items()):
        if "a" in arms and "ap" in arms:
            deltas[f"{load}-pair{pair}"] = {
                metric: round((1 if metric == "output_throughput" else -1)
                              * (arms["ap"][metric] - arms["a"][metric])
                              / arms["a"][metric] * 100, 3)
                for metric in ("output_throughput", "p99_ttft_ms",
                               "p99_e2el_ms", "p50_tpot_ms")}
    return level_record(manifest, "L4", {
        "loads": loads_evidence, "paired_deltas": deltas,
        "run_index": index})


def finish(run_dir, manifest, reference_run):
    """COLLECT_EVIDENCE + JUDGE + ARCHIVE via build_combined_evidence.
    Returns an evidence record; a failed archive subprocess is an executed
    failure (T33)."""
    command = [PYTHON, "-m", "evaluation.build_combined_evidence",
               "--acceptance", Path(run_dir).name]
    if reference_run:
        command.append("--reference-run")
    completed = subprocess.run(command, cwd=ROOT, capture_output=True,
                               text=True, timeout=600,
                               env={**os.environ, **SERVER_ENV})
    verdict_path = Path(run_dir) / "verdict.json"
    passed = completed.returncode == 0 and verdict_path.is_file()
    return level_record(manifest, "ARCHIVE", {
        "returncode": completed.returncode,
        "verdict_file": str(verdict_path),
        "stderr_tail": completed.stderr[-300:]},
        execution_status="succeeded" if passed else "failed")


def is_failed(record):
    """A stage record marks the run failed when its execution genuinely
    failed (T29/T33: golden mismatch with exit 0 counts; a failed archive
    subprocess counts)."""
    return isinstance(record, dict) \
        and record.get("execution_status") == "failed"


def can_resume(state, identity):
    """Resuming may only inherit evidence collected under the SAME
    candidate identity (T34). A state WITHOUT a recorded identity is only
    fresh when it carries NO historical stage records - otherwise we
    cannot prove whose evidence it holds and the resume is refused."""
    if not isinstance(state, dict):
        return False
    recorded = state.get("candidate_identity_sha256")
    if recorded is None:
        has_history = bool(state.get("completed_stages")
                           or state.get("stages"))
        return not has_history  # fresh run dir, nothing to inherit
    return recorded == identity


def candidate_json_matches(run_dir, identity):
    """True when the persisted candidate.json hashes to exactly this
    identity - the only allowed recovery for a state that lost its
    candidate_identity_sha256 field while holding stage history."""
    path = Path(run_dir) / "candidate.json"
    if not path.is_file():
        return False
    try:
        stored = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(stored, dict):
        return False
    digest = hashlib.sha256(
        json.dumps(stored, sort_keys=True).encode()).hexdigest()
    return digest == identity


def stage_record_status(state, stage):
    """The execution_status of the stage's historical record, or None when
    no (usable) record exists."""
    record = state.get("stages", {}).get(stage)
    if isinstance(record, dict):
        return record.get("execution_status")
    return None


def stage_trusted(state, stage, run_dir):
    """A completed_stages entry is trusted only when its state record says
    succeeded AND its evidence artifact still exists on disk (T39)."""
    if stage not in state.get("completed_stages", []):
        return False
    if stage_record_status(state, stage) != "succeeded":
        return False
    artifact = STAGE_EVIDENCE.get(stage)
    if artifact is not None \
            and not Path(run_dir).joinpath(*artifact).is_file():
        return False
    return True


def required_before_closure(stage):
    """All stages that must have succeeded before `stage` may execute
    (transitive closure of REQUIRED_BEFORE)."""
    required, stack = [], list(REQUIRED_BEFORE[stage])
    while stack:
        name = stack.pop()
        if name not in required:
            required.append(name)
            stack.extend(REQUIRED_BEFORE[name])
    return required


def plan_stages(requested, state, run_dir):
    """Resolve the requested stages into an executable plan (chain order).

    Required stages that are untrusted (completed entry without a succeeded
    record or without its evidence artifact) or never attempted are
    re-executed before their dependent stage. A required stage whose
    historical record is failed/unknown blocks its downstream stage unless
    it is explicitly requested in this invocation (counter-example A).

    Returns (plan, refusal): refusal is a message when the run must not
    start, otherwise None."""
    requested_set = set(requested)
    execute = set()
    for stage in requested:
        if stage_trusted(state, stage, run_dir):
            continue  # genuinely completed; inherited, not re-run
        for prereq in required_before_closure(stage):
            if stage_trusted(state, prereq, run_dir) \
                    or prereq in requested_set:
                continue
            status = stage_record_status(state, prereq)
            if status is not None and status != "succeeded":
                return None, (f"stage {stage} requires {prereq}, whose "
                              f"last record has execution_status "
                              f"'{status}' and it is not re-run in this "
                              f"invocation")
            execute.add(prereq)
        execute.add(stage)
    return [name for name in STAGE_CHAIN if name in execute], None


def sha256_file(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_stage_build(run_dir, manifest, worktree):
    """BUILD: prove the candidate source actually imports and constructs a
    scheduler (L1 build-level evidence, T32-adjacent)."""
    command = [PYTHON, "-c",
               "import sys; sys.path.insert(0, '{wt}'); "
               "from microbench.scheduler_fixture import build_state, "
               "_ensure_worktree; _ensure_worktree('{wt}'); "
               "print('IMPORT-OK')".format(wt=worktree)]
    completed = subprocess.run(command, cwd=ROOT, capture_output=True,
                               text=True, timeout=900,
                               env={**os.environ, **SERVER_ENV})
    passed = completed.returncode == 0 \
        and "IMPORT-OK" in completed.stdout
    record = level_record(manifest, "L1", {
        "passed": passed,
        "loaded_scheduler_path": worktree,
        "stderr_tail": completed.stderr[-300:]},
        execution_status="succeeded" if passed else "failed")
    (run_dir / "L1").mkdir(parents=True, exist_ok=True)
    (run_dir / "L1" / "build.json").write_text(
        json.dumps(record, indent=2, allow_nan=False) + "\n",
        encoding="utf-8")
    return record


def build_manifest(campaign):
    """The CandidateManifest for a campaign; identity binds the current
    scheduler fixture bytes, so tests and main() agree on it."""
    scheduler_sha = hashlib.sha256(
        (ROOT / "microbench" / "scheduler_fixture.py").read_bytes()).hexdigest()
    return CandidateManifest(
        candidate_id=campaign,
        base_commit="01efc7ef781391e744ed08c3292817a773d654e6",
        patch_sha256="no-patch-reference-run",
        source_sha256=scheduler_sha,
        environment_sha256=hashlib.sha256(
            json.dumps(SERVER_ENV, sort_keys=True).encode()).hexdigest(),
        attempt=1)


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
    # P0-1.9 (counter-example D): validate the WHOLE stage list and
    # stop-after BEFORE anything runs - an unknown stage refuses the
    # entire run up front, never mid-loop after earlier stages (GPU work)
    # already executed.
    requested = [s.strip() for s in args.stages.split(",") if s.strip()]
    unknown = [s for s in requested if s not in KNOWN_STAGES]
    if unknown:
        for name in unknown:
            print(f"[pipeline] ERROR: unknown stage '{name}'", flush=True)
        raise SystemExit(3)
    if args.stop_after and args.stop_after not in KNOWN_STAGES:
        print(f"[pipeline] ERROR: unknown --stop-after stage "
              f"'{args.stop_after}'", flush=True)
        raise SystemExit(3)
    run_dir = ROOT / "acceptance-runs" / args.campaign
    run_dir.mkdir(parents=True, exist_ok=True)
    state_path = run_dir / "state.json"
    manifest = build_manifest(args.campaign)
    state = json.loads(state_path.read_text(encoding="utf-8")) \
        if state_path.is_file() else {"completed_stages": [], "stages": {}}
    identity = manifest.identity_sha256()
    if not isinstance(state, dict):
        print("[pipeline] REFUSING resume: state.json is not a JSON "
              "object", flush=True)
        raise SystemExit(2)
    state.setdefault("completed_stages", [])
    state.setdefault("stages", {})
    # P0-1: resume may only inherit evidence under the SAME candidate
    # identity, verified BEFORE any state or candidate.json overwrite.
    if not can_resume(state, identity):
        # A state without a recorded identity but WITH stage history is
        # not a fresh run; allow it only when the persisted candidate.json
        # hashes to exactly this identity (lost-field recovery).
        if state.get("candidate_identity_sha256") is None \
                and candidate_json_matches(run_dir, identity):
            print("[pipeline] identity recovered from candidate.json",
                  flush=True)
        else:
            print(f"[pipeline] REFUSING resume: state belongs to candidate "
                  f"{state.get('candidate_identity_sha256')}, not {identity}",
                  flush=True)
            raise SystemExit(2)
    atomic_write(run_dir / "candidate.json", manifest.to_dict())
    loads = [("E1", 128, 1), ("E2", 128, 2), ("E3", 512, 1), ("E4", 512, 2)]
    plan, refusal = plan_stages(requested, state, run_dir)
    if refusal:
        print(f"[pipeline] REFUSING: {refusal}", flush=True)
        raise SystemExit(2)
    failed = False
    exit_code = 0
    planned = set(plan)
    for stage in STAGE_CHAIN:
        if stage not in planned and stage not in requested:
            continue
        if stage not in planned:
            # Trusted-completed: inherited from state, not re-run.
            print(f"[pipeline] {stage} already completed, skipping",
                  flush=True)
        elif failed:
            print(f"[pipeline] stage {stage} skipped (earlier failure)",
                  flush=True)
        else:
            started = time.monotonic()
            if stage == "BUILD":
                record = run_stage_build(run_dir, manifest, args.worktree)
            elif stage == "L1":
                record = run_stage_l1(run_dir, manifest, args.suite)
            elif stage == "L2":
                record = run_stage_l2(run_dir, manifest, args.worktree)
            elif stage == "MODEL_CORRECTNESS":
                record = run_stage_model_correctness(run_dir, manifest,
                                                     limit=args.limit)
            elif stage == "E2E":
                record = run_stage_e2e(run_dir, manifest, loads)
            else:
                record = finish(run_dir, manifest, args.reference_run)
            state["stages"][stage] = record
            if is_failed(record):
                failed = True
                exit_code = 1
                # A re-run failure also drops a stale completed entry so
                # the next resume re-executes the stage (T36).
                if stage in state["completed_stages"]:
                    state["completed_stages"].remove(stage)
            elif stage not in state["completed_stages"]:
                # FAILED stages never enter the completed set (T36/T39: a
                # failed stage re-runs on resume instead of being skipped).
                state["completed_stages"].append(stage)
            state["candidate_identity_sha256"] = identity
            atomic_write(state_path, state)
            print(f"[pipeline] {stage} done in "
                  f"{time.monotonic() - started:.1f}s"
                  + (" FAILED" if failed else ""), flush=True)
        if args.stop_after and stage == args.stop_after:
            # stop-after must not swallow an earlier failure
            # (counter-example C).
            print(f"[pipeline] stop-after {stage}", flush=True)
            break
    if exit_code:
        raise SystemExit(exit_code)
    print("[pipeline] stages complete for", args.campaign, flush=True)


if __name__ == "__main__":
    main()
