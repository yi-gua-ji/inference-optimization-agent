"""Unified registry that adapts the existing benchmark tools for agent dispatch.

Every tool shares one call path: schema validation, trace events, a JSON
artifact per tool and structured failures. The adapters delegate to the
existing standalone tools instead of duplicating their logic.
"""
import json
import math
import os
import subprocess
import sys
import time
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

from agent.tool_schema import ToolSpec, validate_inputs


class ToolRegistry:
    """Registers tool specs with implementations and dispatches calls."""

    def __init__(self):
        self._tools = {}

    def register(self, spec, fn):
        if spec.name in self._tools:
            raise ValueError(f"Tool already registered: {spec.name}")
        if not callable(fn):
            raise ValueError("Tool implementation must be callable")
        self._tools[spec.name] = (spec, fn)

    def names(self):
        return sorted(self._tools)

    def spec(self, name):
        if name not in self._tools:
            raise ValueError(f"Unknown tool: {name}")
        return self._tools[name][0]

    def dispatch(self, name, inputs, *, task_dir, trace, state):
        """Validate inputs, run the tool and persist one JSON artifact."""
        if name not in self._tools:
            raise ValueError(f"Unknown tool: {name}")
        spec, fn = self._tools[name]
        started = time.monotonic()
        try:
            inputs = validate_inputs(spec, inputs)
        except ValueError as exc:
            trace.record(state, "tool_finished", tool=name, status="rejected",
                         failure=str(exc),
                         duration_seconds=round(time.monotonic() - started, 3))
            raise
        trace.record(state, "tool_started", tool=name, inputs=inputs,
                     timeout_seconds=spec.timeout_seconds)
        try:
            if spec.requires_posix and os.name != "posix":
                raise RuntimeError(
                    f"{name} requires a Linux host with Docker and NVIDIA tooling")
            result = fn(inputs, SimpleNamespace(task_dir=Path(task_dir), trace=trace,
                                                state=state))
        except Exception as exc:
            trace.record(state, "tool_finished", tool=name, status="failed",
                         failure=f"{type(exc).__name__}: {exc}",
                         duration_seconds=round(time.monotonic() - started, 3))
            raise
        artifact = Path(task_dir) / f"{name}.json"
        artifact.write_text(
            json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8")
        trace.record(state, "tool_finished", tool=name, status="succeeded",
                     result=artifact.name,
                     duration_seconds=round(time.monotonic() - started, 3))
        return result


def object_schema(required, optional=()):
    """Build a strict object schema from required and optional string fields."""
    properties = {name: {"type": "string"} for name in (*required, *optional)}
    return {"type": "object", "properties": properties, "required": list(required)}


def _search_source(inputs, ctx):
    from ioa.source_tools import search_source
    return search_source(Path(inputs["worktree"]), inputs["query"],
                         inputs.get("scope", "."))


def _read_source(inputs, ctx):
    from ioa.source_tools import read_source
    return read_source(Path(inputs["worktree"]), inputs["path"],
                       inputs["start"], inputs["count"])


def _git_diff(inputs, ctx):
    from ioa.source_tools import git_diff
    return git_diff(Path(inputs["worktree"]))


def _run_microbenchmark(inputs, ctx):
    """Run the Scheduler microbenchmark on the server CPU against the frozen
    Golden State and judge with the calibrated policy.

    Acceptance rules (Commit 5.1.5-B):
    - the model chooses only preset and scenarios; golden dir, worktree,
      interpreter, CPU affinity and environment are program-controlled;
    - ANY golden mismatch -> CORRECTNESS_FAILURE (a correctness-breaking
      patch can never win);
    - no baseline -> measurement only; incompatible baseline config or a
      baseline with its own correctness failures -> INCONCLUSIVE;
    - smoke/standard presets are exploratory (verdict is EXPLORATORY);
      only formal runs with all checks passed may carry a real verdict.
    """
    import subprocess
    from ioa.agent_runtime import ROOT
    from microbench.presets import (PRESETS, SERVER_CPU, SERVER_ENV,
                                    SERVER_PYTHON, clean_scenarios)
    from microbench.benchmark_scheduler import config_fingerprint
    from microbench.calibration_policy import load_policy
    preset = inputs.get("preset", "smoke")
    warmup, samples = PRESETS[preset]
    requested = inputs.get("scenarios")
    if requested is not None and not requested:
        return {"status": "failed",
                "failure": "scenarios must be a non-empty subset of S1..S6"}
    try:
        scenarios = clean_scenarios(requested
                                    or ["S1", "S2", "S3", "S4", "S5", "S6"])
    except ValueError as exc:
        return {"status": "failed", "failure": str(exc)}
    batch_id = f"mb-{preset}"
    out_dir = Path(ctx.task_dir) / "microbench" / batch_id
    command = ["taskset", "-c", str(SERVER_CPU), SERVER_PYTHON, "-m",
               "microbench.benchmark_scheduler",
               "--worktree", "/tmp/micro-src",
               "--golden", "experiments/microbenchmark/golden",
               "--gc-policy", "off_timed",
               "--scenarios", *scenarios,
               "--samples", str(samples), "--warmup", str(warmup),
               "--batch-id", batch_id, "--output", str(out_dir)]
    completed = subprocess.run(command, cwd=ROOT, capture_output=True,
                               text=True, timeout=3600,
                               env={**os.environ, **SERVER_ENV})
    if completed.returncode != 0:
        return {"status": "failed",
                "failure": "\n".join(
                    completed.stderr.strip().splitlines()[-3:])}
    summary = json.loads(next(out_dir.glob("summary-*.json"))
                         .read_text(encoding="utf-8"))
    policy = load_policy(ROOT / "experiments/microbenchmark/calibration.json")
    # Measurement validity: medians must be finite and strictly positive,
    # and every scenario's correctness reference must match the frozen
    # Golden manifest - applied to the CANDIDATE (phase 1) and the BASELINE
    # (phase 2) alike. Invalid measurements can never yield a win.

    def _median_ok(value):
        # bool is a subclass of int - reject it explicitly; also require a
        # finite, strictly positive measurement.
        return type(value) in (int, float) and math.isfinite(value) \
            and value > 0

    golden_manifest = json.loads(
        (ROOT / "experiments/microbenchmark/golden/manifest.json")
        .read_text(encoding="utf-8"))
    # Phase 1: candidate measurement + correctness for EVERY scenario. The
    # overall verdict is CORRECTNESS_FAILURE on any golden mismatch; per-
    # scenario WIN labels are suppressed so C-4 can never consume a local
    # win from a correctness-breaking run.
    results = {}
    overall = None
    for scenario, record in summary["results"].items():
        entry = {"measurement": {
                     "median_ns": record["stats"]["median_ns"]
                     if _median_ok(record["stats"]["median_ns"]) else None,
                     "scheduled_requests": record["stats"]["scheduled_requests"],
                     "scheduled_tokens": record["stats"]["scheduled_tokens"]},
                 "correctness": {
                     "golden_match": not record["stats"]["invalid_samples"],
                     "invalid_samples": record["stats"]["invalid_samples"]}}
        golden_digest = golden_manifest["scenarios"].get(scenario, {})\
            .get("output_sha256")
        reference = summary.get("correctness", {}).get(scenario, {})\
            .get("reference_sha256")
        if record["stats"]["invalid_samples"] \
                or not _median_ok(record["stats"]["median_ns"]) \
                or not golden_digest or reference != golden_digest:
            entry["verdict"] = "CORRECTNESS_FAILURE"
            overall = "CORRECTNESS_FAILURE"
        results[scenario] = entry
    try:
        evidence = str(out_dir.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        evidence = str(out_dir)
    if overall is None:
        # Phase 2: only a fully correct candidate may be compared against a
        # baseline referenced by REGISTERED CALL ID.
        candidate_call_id = Path(ctx.task_dir).name.replace("remote-", "")
        baseline_ref = inputs.get("baseline_call_id")
        if baseline_ref:
            if baseline_ref == candidate_call_id:
                return {"status": "failed",
                        "failure": "baseline_call_id must differ from the "
                                   "candidate call"}
            baseline_dir = (Path(ctx.task_dir).parent
                            / f"remote-{baseline_ref}")
            baseline_summaries = list(baseline_dir.glob(
                "microbench/*/summary-*.json"))
            job_state = ROOT / "remote-jobs" / f"{baseline_ref}.state.json"
            job_registered = job_state.is_file() and json.loads(
                job_state.read_text(encoding="utf-8")).get("status") \
                == "succeeded"
            if not baseline_summaries or not job_registered:
                for entry in results.values():
                    entry["verdict"] = "INCONCLUSIVE"
                overall = "INCONCLUSIVE"
            else:
                baseline_summary = json.loads(baseline_summaries[0].read_text(
                    encoding="utf-8"))
                if baseline_summary.get("config_sha256") \
                        != summary.get("config_sha256"):
                    for entry in results.values():
                        entry["verdict"] = "INCONCLUSIVE"
                    overall = "INCONCLUSIVE"
                else:
                    base_correctness = baseline_summary.get("correctness") \
                        or {}
                    candidate_scenarios = set(results)
                    # Evidence completeness: correctness records AND result
                    # entries must cover exactly the requested scenarios,
                    # every median must be finite/positive, every
                    # correctness record clean, and the baseline's golden
                    # references must match the candidate's. Any gap ->
                    # INCONCLUSIVE.
                    candidate_refs = {
                        scenario: summary.get("correctness", {})
                        .get(scenario, {}).get("reference_sha256")
                        for scenario in candidate_scenarios}
                    baseline_ok = (
                        bool(base_correctness)
                        and set(base_correctness) == candidate_scenarios
                        and set(baseline_summary["results"])
                        == candidate_scenarios
                        and all(
                            base_record is not None
                            and not base_record["invalid_sample_ids"]
                            and base_record.get("reference_sha256")
                            == candidate_refs[scenario]
                            for scenario, base_record
                            in base_correctness.items())
                        and all(
                            _median_ok(baseline_summary["results"][scenario]
                                       ["stats"]["median_ns"])
                            for scenario in candidate_scenarios))
                    for scenario, entry in results.items():
                        if not baseline_ok:
                            entry["verdict"] = "INCONCLUSIVE"
                            continue
                        base_median = baseline_summary["results"][scenario][
                            "stats"]["median_ns"]
                        improvement = (base_median
                                       - entry["measurement"]["median_ns"]) \
                            / base_median * 100
                        entry["improvement_pct"] = round(improvement, 3)
                        if preset != "formal":
                            entry["verdict"] = "EXPLORATORY"
                        else:
                            from microbench.calibration_policy import verdict
                            try:
                                entry["verdict"] = verdict(scenario,
                                                           improvement,
                                                           policy)
                            except ValueError:
                                entry["verdict"] = "INCONCLUSIVE"
                    if not baseline_ok:
                        overall = "INCONCLUSIVE"
        else:
            for entry in results.values():
                entry["verdict"] = "MEASUREMENT_ONLY"
        if overall is None:
            wins = {entry["verdict"] for entry in results.values()}
            overall = wins.pop() if len(wins) == 1 else "MIXED"
    return {"status": "succeeded", "preset": preset, "batch_id": batch_id,
            "verdict": overall,
            "policy_thresholds": policy["scenarios"],
            "results": results,
            "evidence_refs": [evidence]}


def _run_tests(inputs, ctx):
    from ioa.agent_runtime import DEFAULT_IMAGE
    from ioa.scheduler_tests import run_unit_test
    args = Namespace(source_archive=Path(inputs["source_archive"]),
                     site_packages=Path(inputs["site_packages"]),
                     fixture_cache=Path(inputs["fixture_cache"]),
                     image=inputs.get("image", DEFAULT_IMAGE),
                     suite=inputs.get("suite", "smoke"),
                     gpu=inputs.get("gpu", 0),
                     timeout=inputs.get("timeout", 180))
    return run_unit_test(args, ctx.task_dir, ctx.trace)


def _run_correctness(inputs, ctx):
    from ioa.correctness import run_correctness
    return run_correctness(Path(inputs["baseline"]), Path(inputs["candidate"]),
                           inputs["max_logprob_delta"],
                           inputs.get("max_token_mismatches", 0))


def _run_correctness_collect(inputs, ctx):
    """Collect per-request GPU captures via run_correctness_baseline.py."""
    from ioa.agent_runtime import ROOT
    label = inputs.get("label", "")
    target = ctx.task_dir / ("collect" + (f"-{label}" if label else ""))
    command = [sys.executable, str(ROOT / "ioa" / "run_correctness_baseline.py"), str(target)]
    if inputs.get("pilot"):
        command.append("--pilot")
    if inputs.get("serial"):
        command.append("--serial")
    completed = subprocess.run(command, capture_output=True, text=True,
                               timeout=inputs.get("timeout", 1800))
    if completed.returncode:
        raise RuntimeError(completed.stderr.strip()[-2000:]
                           or f"collector exited with code {completed.returncode}")
    runs = sorted(path.name for path in target.glob("run-*"))
    if not runs:
        raise RuntimeError("collector produced no run directories")
    return {"runs": [f"{target.name}/{name}" for name in runs],
            "log_tail": completed.stdout[-2000:]}


def _run_benchmark(inputs, ctx):
    from ioa.agent_runtime import DEFAULT_IMAGE, run_benchmark
    args = Namespace(config=Path(inputs["config"]),
                     model_dir=Path(inputs["model_dir"]),
                     site_packages=Path(inputs["site_packages"]),
                     image=inputs.get("image", DEFAULT_IMAGE),
                     gpu=inputs.get("gpu", 0),
                     timeout=inputs.get("timeout", 900))
    started = time.monotonic()
    status, result, failure = run_benchmark(args, ctx.task_dir, ctx.trace)
    payload = {"status": status, "result": result, "failure": failure,
               "duration_seconds": round(time.monotonic() - started, 3)}
    # Return the measured medians and the run manifest with the run so the
    # caller sees real numbers and the workload identity.
    if status == "succeeded" and result:
        artifact_dir = ctx.task_dir / Path(result).parent
        manifest_path = artifact_dir / "manifest.json"
        median_path = ctx.task_dir / result
        if median_path.suffix != ".json":
            median_path = median_path / "median.json"
            manifest_path = median_path.parent / "manifest.json"
        if median_path.is_file():
            payload["median_metrics"] = json.loads(
                median_path.read_text(encoding="utf-8"))
        if manifest_path.is_file():
            payload["manifest"] = json.loads(
                manifest_path.read_text(encoding="utf-8"))
    return payload


def _run_profiler(inputs, ctx):
    from ioa.run_profiler import run_profiler
    config = json.loads(Path(inputs["config"]).read_text(encoding="utf-8-sig"))
    config.update(input_len=inputs["input_len"], repeats=1)
    if inputs.get("port") is not None:
        config["port"] = inputs["port"]
    python = inputs.get("python")
    if python:
        # The profiler runs nsys with the output folder as cwd; abspath keeps
        # the venv interpreter un-resolved (resolving would follow the symlink
        # to the system python and lose the venv).
        python = str(Path(python).absolute())
    run_profiler(config, ctx.task_dir, python=python)
    return {"report": "capture.nsys-rep", "sqlite": "capture.sqlite"}


def _compare_experiments(inputs, ctx):
    from ioa.performance_comparison import compare_experiments
    pairs = [(Path(baseline).resolve(), Path(candidate).resolve())
             for baseline, candidate in inputs["pairs"]]
    return compare_experiments(pairs,
                               independent_pairs=inputs.get("independent_pairs", False),
                               confidence=inputs.get("confidence", 0.95))


def _get_remote_job_status(inputs, ctx):
    """Read-only status of remote jobs (call_id filter optional)."""
    from ioa.agent_runtime import ROOT
    jobs_dir = ROOT / "remote-jobs"
    if not jobs_dir.is_dir():
        return {"jobs": []}
    call_id = inputs.get("call_id")
    pattern = f"{call_id}*.state.json" if call_id else "*.state.json"
    jobs = []
    for path in sorted(jobs_dir.glob(pattern), reverse=True):
        try:
            jobs.append(json.loads(path.read_text(encoding="utf-8")))
        except json.JSONDecodeError:
            continue
        if len(jobs) >= int(inputs.get("limit", 10)):
            break
    return {"jobs": jobs}


def _list_runs(inputs, ctx):
    """Read-only listing of runs/ with manifest workload summaries."""
    from ioa.agent_runtime import ROOT
    root = (ROOT / "runs").resolve()
    if not root.is_dir():
        return {"count": 0, "runs": []}
    limit = max(1, min(int(inputs.get("limit", 20)), 50))
    runs = []
    for directory in sorted(root.iterdir(), reverse=True):
        if not directory.is_dir() or len(runs) >= limit:
            continue
        info = {"run": directory.name}
        manifest = directory / "manifest.json"
        if manifest.is_file():
            try:
                data = json.loads(manifest.read_text(encoding="utf-8-sig"))
                for key in ("created_utc", "seed", "model", "gpu"):
                    if key in data:
                        info[key] = data[key]
                config = data.get("config") or {}
                workload = {key: config[key] for key in
                            ("input_len", "output_len", "concurrency",
                             "num_requests") if key in config}
                if workload:
                    info["workload"] = workload
            except (json.JSONDecodeError, OSError):
                info["manifest"] = "unreadable"
        runs.append(info)
    return {"count": len(runs), "runs": runs}


def _read_experiment(inputs, ctx):
    """Read lines from a doc or data file inside experiments/ (read-only)."""
    from ioa.agent_runtime import ROOT
    root = (ROOT / "experiments").resolve()
    path = (ROOT / inputs["path"]).resolve()
    if path != root and root not in path.parents:
        raise ValueError("path must stay inside the experiments/ directory")
    if path.suffix not in (".md", ".json", ".jsonl", ".txt"):
        raise ValueError("only experiment docs and data files are readable")
    if not path.is_file() or path.stat().st_size > 2 * 1024 * 1024:
        raise ValueError("expected an existing text file of at most 2 MiB")
    start, count = inputs["start"], inputs["count"]
    if start < 1 or not 1 <= count <= 120:
        raise ValueError("Line numbers start at 1 and reads are limited to 120 lines")
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return {"path": inputs["path"], "total_lines": len(lines),
            "lines": [{"line": number, "text": text[:1000]}
                      for number, text in enumerate(lines[start - 1:start - 1 + count],
                                                      start=start)]}


def _save_experience(inputs, ctx):
    from agent.memory import tools as memory_tools
    return memory_tools._save_experience(inputs, ctx)


def _search_experience(inputs, ctx):
    from agent.memory import tools as memory_tools
    return memory_tools._search_experience(inputs, ctx)


INT_SCHEMA = {"type": "integer"}
NUM_SCHEMA = {"type": "number"}

TOOL_SPECS = (
    (ToolSpec(
        "search_source", "Literal search in the pinned vLLM worktree",
        {"type": "object",
         "properties": {"worktree": {"type": "string"}, "query": {"type": "string"},
                        "scope": {"type": "string"}},
         "required": ["worktree", "query"]}, 60),
     _search_source),
    (ToolSpec(
        "read_source", "Read at most 120 tracked lines from the worktree",
        {"type": "object",
         "properties": {"worktree": {"type": "string"}, "path": {"type": "string"},
                        "start": INT_SCHEMA, "count": INT_SCHEMA},
         "required": ["worktree", "path", "start", "count"]}, 60),
     _read_source),
    (ToolSpec(
        "git_diff", "Working-tree diff and status of the pinned worktree",
        object_schema(["worktree"]), 60),
     _git_diff),
    (ToolSpec(
        "run_microbenchmark",
        "Run the Scheduler CPU microbenchmark (Golden-validated, off_timed) "
        "and judge against the calibrated per-scenario thresholds",
        {"type": "object",
         "properties": {"scenarios": {"type": "array",
                                      "items": {"type": "string"}},
                        "preset": {"type": "string"},
                        "baseline_call_id": {"type": "string"}},
         "required": ["preset"]},
        3600, requires_posix=True),
     _run_microbenchmark),
    (ToolSpec(
        "run_tests", "Upstream scheduler unit tests in an isolated container",
        {"type": "object",
         "properties": {"source_archive": {"type": "string"},
                        "site_packages": {"type": "string"},
                        "fixture_cache": {"type": "string"},
                        "suite": {"type": "string"}, "image": {"type": "string"},
                        "gpu": INT_SCHEMA, "timeout": INT_SCHEMA},
         "required": ["source_archive", "site_packages", "fixture_cache"]},
        900, requires_posix=True),
     _run_tests),
    (ToolSpec(
        "run_correctness", "Compare two collected per-request regression captures",
        {"type": "object",
         "properties": {"baseline": {"type": "string"}, "candidate": {"type": "string"},
                        "max_logprob_delta": NUM_SCHEMA,
                        "max_token_mismatches": INT_SCHEMA},
         "required": ["baseline", "candidate", "max_logprob_delta"]}, 120),
     _run_correctness),
    (ToolSpec(
        "run_correctness_collect",
        "Capture per-request GPU outputs for the regression corpus in containers",
        {"type": "object",
         "properties": {"label": {"type": "string"}, "pilot": {"type": "boolean"},
                        "serial": {"type": "boolean"}, "timeout": INT_SCHEMA}},
        3600, requires_posix=True),
     _run_correctness_collect),
    (ToolSpec(
        "run_benchmark", "Frozen-workload vLLM benchmark in an isolated container",
        {"type": "object",
         "properties": {"config": {"type": "string"}, "model_dir": {"type": "string"},
                        "site_packages": {"type": "string"},
                        "image": {"type": "string"}, "gpu": INT_SCHEMA,
                        "timeout": INT_SCHEMA},
         "required": ["config", "model_dir", "site_packages"]},
        1800, requires_posix=True),
     _run_benchmark),
    (ToolSpec(
        "run_profiler", "One-round Nsight Systems trace of the benchmark",
        {"type": "object",
         "properties": {"config": {"type": "string"}, "input_len": INT_SCHEMA,
                        "port": INT_SCHEMA, "python": {"type": "string"}},
         "required": ["config", "input_len"]},
        900, requires_posix=True),
     _run_profiler),
    (ToolSpec(
        "compare_experiments", "Paired benchmark comparison with uncertainty bounds",
        {"type": "object",
         "properties": {"pairs": {"type": "array"},
                        "independent_pairs": {"type": "boolean"},
                        "confidence": NUM_SCHEMA},
         "required": ["pairs"]}, 120),
     _compare_experiments),
    (ToolSpec(
        "get_remote_job_status",
        "Read remote job states (PENDING/RUNNING/succeeded/failed) for recovery",
        {"type": "object",
         "properties": {"call_id": {"type": "string"},
                        "limit": INT_SCHEMA}}, 30),
     _get_remote_job_status),
    (ToolSpec(
        "list_runs", "List recorded benchmark runs under runs/ with workload summaries",
        {"type": "object",
         "properties": {"limit": INT_SCHEMA}}, 60),
     _list_runs),
    (ToolSpec(
        "read_experiment", "Read lines from a file inside experiments/ (read-only)",
        {"type": "object",
         "properties": {"path": {"type": "string"}, "start": INT_SCHEMA,
                        "count": INT_SCHEMA},
         "required": ["path", "start", "count"]}, 60),
     _read_experiment),
    (ToolSpec(
        "save_experience", "Persist one structured experience to the SQLite memory",
        {"type": "object",
         "properties": {**{name: {"type": "string"} for name in (
             "task_id", "task_type", "lesson", "experience_type", "hardware",
             "model", "vllm_version", "symptom", "hypothesis", "action",
             "patch_hash", "test_result", "correctness_result", "verdict",
             "failure_reason", "verification_status", "db_path")},
             "attempt_id": INT_SCHEMA,
             "workload": {"type": "object"},
             "tags": {"type": "array"},
             "metrics": {"type": "array"},
             "evidence": {"type": "array"}},
         "required": ["task_id", "task_type", "lesson"]}, 60),
     _save_experience),
    (ToolSpec(
        "search_experience", "Retrieve relevant past experiences by structured match",
        {"type": "object",
         "properties": {**{name: {"type": "string"} for name in (
             "task_type", "model", "hardware", "vllm_version", "db_path",
             "exclude_task_id")},
             "workload": {"type": "object"},
             "tags": {"type": "array"},
             "top_k": INT_SCHEMA,
             "weights": {"type": "object"}}}, 60),
     _search_experience),
)


def default_registry():
    """A registry holding every existing tool of this project."""
    registry = ToolRegistry()
    for spec, fn in TOOL_SPECS:
        registry.register(spec, fn)
    return registry
