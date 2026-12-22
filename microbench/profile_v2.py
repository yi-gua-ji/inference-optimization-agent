"""Phase F-01 Profiling V2: function-level cProfile of Scheduler.schedule()
with a fresh, equivalent state per measured iteration.

This replaces microbench.profile_fixture, which repeatedly called schedule()
on one static scheduler: after warmup the requests had already moved from
`waiting` to `running`, so the profiled call no longer matched the formal
measurement path in benchmark_scheduler.py.

Guarantees:
- F01-P (prefill): build_state() is called for EVERY iteration; construction
  and teardown are outside the cProfile enable/disable bracket.
- F01-D (decode): a legal RUNNING state is established by one unprofiled
  schedule() plus an explicit simulated model-output transition that advances
  num_computed_tokens; no repeated scheduling of a static scheduler.
- F01-M (mixed): RUNNING requests (advanced to decode) and WAITING requests
  coexist; the prefill/decode split actually scheduled is recorded.
- Every measured schedule() output is validated against a Golden expectation
  (scheduled request count / token count, optionally output SHA-256).
  Invalid iterations are recorded and, in strict mode, raise.
- Raw .prof dumps, structured CSV/JSON and a hotspot ranking are persisted
  under profile-v2/{prefill,decode,mixed}/.

cProfile changes per-call cost and wall-clock time. These numbers are ONLY a
relative hotspot ranking for source-level diagnosis; formal TTFT/TPOT/
throughput measurements must be taken without profiling (see bench.py /
benchmark_scheduler.py). The two are never mixed.

    python -m microbench.profile_v2 --worktree <pinned-vllm> \
        --golden experiments/microbenchmark/golden \
        --iterations 200 --warmup 10 --out profile-v2
"""
import argparse
import cProfile
import csv
import io
import json
import pstats
from pathlib import Path

from microbench import workloads as workload_table
from microbench.scheduler_fixture import build_state, summarize_state


VERSION = "microbench.profile_v2 1.0"

# The three F-01 scenarios reuse existing frozen workload/golden scenarios.
# S4: 64 requests x 128 tokens = one full prefill budget (all RUNNING).
# S5: 128 requests x 128 tokens = 64 budget-limited RUNNING + 64 WAITING.
PROFILE_SCENARIOS = {
    "prefill": {"label": "F01-P", "workload": "S4", "kind": "prefill"},
    "decode": {"label": "F01-D", "workload": "S4", "kind": "decode"},
    "mixed": {"label": "F01-M", "workload": "S5", "kind": "mixed"},
}

CSV_FIELDS = (
    "scenario", "label", "function_name", "source_file", "line_number",
    "ncalls", "tottime_s", "cumtime_s", "callers", "caller_chain",
    "time_per_call_s", "cumtime_per_call_s", "time_per_request_s",
    "pct_of_schedule_time", "pct_of_total_tottime",
    "scheduled_requests", "scheduled_tokens",
)

# Functions the review explicitly asked to surface, even when not observed.
WATCHLIST = (
    ("Scheduler.schedule", ("(schedule)",)),
    ("KVCacheManager.allocate_slots", ("kv_cache_manager.py", "allocate_slots")),
    ("get_computed_blocks", ("get_computed_blocks",)),
    ("Request.num_tokens_with_spec", ("num_tokens_with_spec",)),
    ("request_queue operations", ("request_queue.py",)),
    ("token budget calculation", ("token_budget",)),
    ("block allocation", ("block", "allocate")),
)

CPROFILE_NOTE = (
    "cProfile instruments every Python call: tottime/cumtime include profiler "
    "overhead and must NOT be used as wall-clock latency or throughput."
)
SEPARATION_NOTE = (
    "Hotspot ordering here is diagnostic only; formal performance measurement "
    "runs unprofiled (bench.py / benchmark_scheduler.py) and is never mixed "
    "with these numbers."
)
SIMULATION_NOTE = (
    "F01-D/F01-M use an explicit stub transition: one unprofiled schedule() "
    "establishes RUNNING, then simulated_output_tokens generated ids are "
    "appended to output_token_ids and mirrored as pending spec_token_ids, and "
    "num_computed_tokens is advanced by the same count. This mirrors vLLM's "
    "num_tokens_with_spec = prompt + output + pending_spec accounting: the "
    "next schedule() therefore requests exactly one decode token per request. "
    "Boundary: exactly one generated token per request; multi-step decode "
    "evolution, sampling and CUDA execution are NOT simulated. The transition "
    "is validated before profiling."
)


class ProfileValidationError(RuntimeError):
    """Raised when a measured schedule() output disagrees with the Golden."""


def format_location(func):
    """func is the pstats key (filename, line_number, function_name)."""
    return f"{func[0]}:{func[1]}({func[2]})"


def _func_dict(func):
    return {"function_name": func[2], "source_file": func[0],
            "line_number": func[1], "location": format_location(func)}


def _as_int(value):
    # pstats may store recursive call counts as strings in printed form.
    return int(str(value).split("/")[0])


def dominant_caller_chain(func, stats, max_depth=32):
    """Walk pstats' caller map upward, following the dominant (largest
    cumulative time) caller, from the entry `schedule()` down to `func`.

    Returns a list of func tuples ordered entry -> ... -> func. A cycle or a
    missing parent terminates the walk, so the result is always finite.
    """
    chain = [tuple(func)]
    seen = {tuple(func)}
    current = tuple(func)
    for _ in range(max_depth):
        entry = stats.stats.get(current)
        if not entry:
            break
        callers = entry[4] or {}
        if not callers:
            break
        parent = max(callers, key=lambda item: (callers[item][3],
                                                callers[item][1],
                                                format_location(item)))
        if parent in seen:
            break
        chain.append(tuple(parent))
        seen.add(parent)
        if parent[2] == "schedule":
            break
        current = parent
    return list(reversed(chain))


def validate_output(state, golden, digest=None, strict=False):
    """Golden check on scheduling output. The comparison is on the number of
    scheduled requests and total scheduled tokens (plus digest when the Golden
    carries one); set identity/order remain in `state` for records.

    Returns a dict with valid/reasons and observed counts. With strict=True it
    raises ProfileValidationError instead.
    """
    scheduled_requests = len(state["scheduled_request_ids"])
    scheduled_tokens = int(state["total_num_scheduled_tokens"])
    reasons = []
    if golden is not None:
        expected_requests = golden.get("scheduled_requests")
        expected_tokens = golden.get("scheduled_tokens")
        if expected_requests is not None and scheduled_requests != int(expected_requests):
            reasons.append(f"scheduled_requests {scheduled_requests} != golden {expected_requests}")
        if expected_tokens is not None and scheduled_tokens != int(expected_tokens):
            reasons.append(f"scheduled_tokens {scheduled_tokens} != golden {expected_tokens}")
        expected_digest = golden.get("output_sha256")
        if expected_digest and digest is not None and digest != expected_digest:
            reasons.append(f"output_sha256 {digest} != golden {expected_digest}")
    result = {"valid": not reasons, "reasons": reasons,
              "scheduled_requests": scheduled_requests,
              "scheduled_tokens": scheduled_tokens}
    if reasons and strict:
        raise ProfileValidationError("; ".join(reasons))
    return result


def advance_running_requests(scheduler, output, simulated_tokens=1):
    """Simulate the engine's update_from_output() for RUNNING requests.

    Legal transition checks (all outside the profiled region):
      - the request appears in the prefill schedule output;
      - it is present in scheduler.running;
      - num_computed_tokens advances by exactly simulated_tokens and stays
        within [prompt, prompt + max_tokens];
      - generated output ids are appended.
    Returns one record per advanced request; callers keep it in the report as
    the explicit simulation boundary.
    """
    scheduled = dict(getattr(output, "num_scheduled_tokens", {}) or {})
    running = {getattr(req, "request_id", str(req)): req for req in scheduler.running}
    records = []
    for request_id in scheduled:
        req = running.get(request_id)
        if req is None:
            raise ProfileValidationError(
                f"simulated request {request_id} is not in scheduler.running")
        before = int(getattr(req, "num_computed_tokens", 0))
        prompt = int(getattr(req, "num_prompt_tokens", before))
        max_tokens = int(getattr(req, "max_tokens", 0) or 0)
        after = before + simulated_tokens
        if after < prompt or after > prompt + max_tokens:
            raise ProfileValidationError(
                f"illegal num_computed_tokens transition {request_id}: "
                f"{before} -> {after} (prompt={prompt}, max_tokens={max_tokens})")
        append = getattr(req, "append_output_token_ids", None)
        if callable(append):
            append([0] * simulated_tokens)
        else:
            output_ids = getattr(req, "output_token_ids", None)
            if output_ids is None:
                raise ProfileValidationError(
                    f"request {request_id} has no output_token_ids to advance")
            output_ids.extend([0] * simulated_tokens)
        # The generated token still needs a model pass: mirror it as a pending
        # (spec) token so num_tokens_with_spec - num_computed_tokens == 1.
        spec = getattr(req, "spec_token_ids", None)
        if spec is not None:
            spec.extend([0] * simulated_tokens)
        req.num_computed_tokens = after
        records.append({
            "request_id": request_id,
            "num_computed_tokens_before": before,
            "num_computed_tokens_after": after,
            "num_prompt_tokens": prompt,
            "max_tokens": max_tokens,
            "simulated_output_tokens": simulated_tokens,
            "num_tokens_with_spec": getattr(req, "num_tokens_with_spec", None),
        })
    if not records:
        raise ProfileValidationError("no RUNNING request could be advanced to decode")
    return records


def prepare_state(worktree, profile_name, workload, simulated_tokens=1):
    """Build a fresh equivalent scheduler and, for decode/mixed, move it into
    a legal RUNNING state. Everything here happens OUTSIDE cProfile.

    Returns (scheduler, setup) where setup carries the pre-schedule RUNNING
    ids and the validated simulation records used for the ratio report.
    """
    config = PROFILE_SCENARIOS[profile_name]
    scheduler = build_state(worktree, workload)
    setup = {
        "profile": profile_name, "label": config["label"], "kind": config["kind"],
        "running_before_schedule": [], "transition": [],
        "simulated_tokens": 0,
    }
    if config["kind"] == "prefill":
        return scheduler, setup
    # One unprofiled schedule() is the legal way to populate the running queue.
    warm_output = scheduler.schedule()
    warm_state, _ = summarize_state(scheduler, warm_output)
    setup["running_before_schedule"] = list(warm_state["scheduled_request_ids"])
    transition = advance_running_requests(scheduler, warm_output,
                                          simulated_tokens=simulated_tokens)
    setup["transition"] = transition
    setup["simulated_tokens"] = simulated_tokens
    del warm_output
    return scheduler, setup


def freeze_reference(worktree, profile_name, workload):
    """Exploratory-only Golden: freeze the deterministic expectation through
    the same preparation path, outside any profiled region."""
    scheduler, setup = prepare_state(worktree, profile_name, workload)
    output = scheduler.schedule()
    state, digest = summarize_state(scheduler, output)
    golden = {"scheduled_requests": len(state["scheduled_request_ids"]),
              "scheduled_tokens": int(state["total_num_scheduled_tokens"]),
              "output_sha256": digest, "transition": setup["transition"]}
    del output, scheduler
    return golden


def golden_from_manifest(manifest, profile_name):
    """Use an original-source freeze_golden manifest when it covers the
    scenario's workload (currently F01-P / S4)."""
    workload_name = PROFILE_SCENARIOS[profile_name]["workload"]
    record = (manifest.get("scenarios") or {}).get(workload_name)
    if not record or "expected_state" not in record:
        return None
    expected = record["expected_state"]
    return {"scheduled_requests": len(expected["scheduled_request_ids"]),
            "scheduled_tokens": int(expected["total_num_scheduled_tokens"]),
            "output_sha256": record.get("output_sha256")}


def split_scheduled(state, setup):
    """Prefill/decode split for the schedule() actually measured."""
    scheduled = list(state["scheduled_request_ids"])
    running_before = set(setup["running_before_schedule"])
    decode_ids = [rid for rid in scheduled if rid in running_before]
    prefill_ids = [rid for rid in scheduled if rid not in running_before]
    total = len(scheduled)
    return {"decode_requests": len(decode_ids), "prefill_requests": len(prefill_ids),
            "decode_ratio": round(len(decode_ids) / total, 4) if total else 0.0,
            "prefill_ratio": round(len(prefill_ids) / total, 4) if total else 0.0,
            "decode_request_ids": decode_ids, "prefill_request_ids": prefill_ids}


def extract_stats(stats, scheduled_requests):
    """Convert pstats into structured rows with caller chains and normalized
    per-request / percentage columns."""
    all_stats = stats.stats
    if not all_stats:
        return [], {"schedule_cumtime_s": 0.0, "total_tottime_s": 0.0}
    total_tottime = sum(entry[2] for entry in all_stats.values())
    schedule_cumtime = sum(
        entry[3] for func, entry in all_stats.items() if func[2] == "schedule")
    if not schedule_cumtime:
        schedule_cumtime = total_tottime
    requests = max(1, int(scheduled_requests))

    rows = []
    for func, (cc, nc, tt, ct, callers) in all_stats.items():
        nc = _as_int(nc)
        callers_list = []
        for caller, values in sorted(callers.items(),
                                     key=lambda kv: (-kv[1][3], kv[1][1])):
            callers_list.append(dict(_func_dict(caller),
                                     ncalls=_as_int(values[1]),
                                     tottime_s=values[2], cumtime_s=values[3]))
        chain = [dict(_func_dict(item)) for item in
                 dominant_caller_chain(func, stats)]
        rows.append({
            "function_name": func[2], "source_file": func[0],
            "line_number": func[1], "location": format_location(func),
            "ncalls": nc, "tottime_s": tt, "cumtime_s": ct,
            "callers": callers_list, "caller_chain": chain,
            "time_per_call_s": tt / nc if nc else 0.0,
            "cumtime_per_call_s": ct / nc if nc else 0.0,
            "time_per_request_s": tt / requests,
            "pct_of_schedule_time": round(tt / schedule_cumtime * 100, 3)
            if schedule_cumtime else 0.0,
            "pct_of_total_tottime": round(tt / total_tottime * 100, 3)
            if total_tottime else 0.0,
        })
    rows.sort(key=lambda row: (-row["tottime_s"], row["location"]))
    return rows, {"schedule_cumtime_s": schedule_cumtime,
                  "total_tottime_s": total_tottime}


def watchlist_rows(rows):
    """Report the review's required functions explicitly, including absences."""
    result = {}
    for label, needles in WATCHLIST:
        matches = [row for row in rows if all(
            needle in row["location"] for needle in needles)]
        result[label] = {
            "observed": bool(matches),
            "top": [{"location": row["location"], "ncalls": row["ncalls"],
                     "tottime_s": row["tottime_s"],
                     "caller_chain": [item["location"] for item in
                                      row["caller_chain"]]}
                    for row in matches[:5]],
        }
    return result


def write_csv(rows, path, scenario, label, scheduled_requests, scheduled_tokens):
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                "scenario": scenario, "label": label,
                "function_name": row["function_name"],
                "source_file": row["source_file"],
                "line_number": row["line_number"],
                "ncalls": row["ncalls"],
                "tottime_s": row["tottime_s"],
                "cumtime_s": row["cumtime_s"],
                "callers": json.dumps(row["callers"], ensure_ascii=False),
                "caller_chain": json.dumps(row["caller_chain"],
                                           ensure_ascii=False),
                "time_per_call_s": row["time_per_call_s"],
                "cumtime_per_call_s": row["cumtime_per_call_s"],
                "time_per_request_s": row["time_per_request_s"],
                "pct_of_schedule_time": row["pct_of_schedule_time"],
                "pct_of_total_tottime": row["pct_of_total_tottime"],
                "scheduled_requests": scheduled_requests,
                "scheduled_tokens": scheduled_tokens,
            })


def run_scenario(worktree, scenario, iterations, warmup, golden, out_dir,
                 profiler_factory=None, workload=None, simulated_tokens=1,
                 golden_source="provided", strict=True):
    """Profile one F-01 scenario. Writes stats.csv/raw.prof/full.txt into
    out_dir/<scenario>/, returns a JSON-serializable summary.

    In strict mode, invalid iterations still get recorded and written first;
    ProfileValidationError is raised afterwards so the evidence survives.
    """
    if scenario not in PROFILE_SCENARIOS:
        raise KeyError(f"unknown profile scenario: {scenario}")
    if workload is None:
        workload = workload_table.load([PROFILE_SCENARIOS[scenario]["workload"]])[
            PROFILE_SCENARIOS[scenario]["workload"]]
    factory = profiler_factory or cProfile.Profile
    target_dir = Path(out_dir) / scenario
    target_dir.mkdir(parents=True, exist_ok=True)

    for _ in range(warmup):
        warm_scheduler, _ = prepare_state(worktree, scenario, workload,
                                          simulated_tokens=simulated_tokens)
        warm_output = warm_scheduler.schedule()
        del warm_output, warm_scheduler

    profiler = factory()
    records = []
    transitions = []
    for iteration in range(iterations):
        scheduler, setup = prepare_state(worktree, scenario, workload,
                                         simulated_tokens=simulated_tokens)
        if not transitions and setup["transition"]:
            transitions = setup["transition"]
        profiler.enable()
        try:
            output = scheduler.schedule()
        finally:
            profiler.disable()
        state, digest = summarize_state(scheduler, output)
        validation = validate_output(state, golden, digest=digest)
        records.append({
            "iteration": iteration,
            "valid": validation["valid"], "reasons": validation["reasons"],
            "output_sha256": digest,
            "scheduled_requests": validation["scheduled_requests"],
            "scheduled_tokens": validation["scheduled_tokens"],
            "split": split_scheduled(state, setup),
        })
        del output, scheduler

    # Persist every iteration's verdict before a strict abort, so an invalid
    # run leaves evidence on disk instead of vanishing with the exception.
    (target_dir / "validation.json").write_text(
        json.dumps({"scenario": scenario, "label": PROFILE_SCENARIOS[scenario]["label"],
                    "golden": golden, "golden_source": golden_source,
                    "records": records}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")
    profiler.dump_stats(str(target_dir / "raw.prof"))
    stream = io.StringIO()
    stats = pstats.Stats(profiler, stream=stream)
    stats.sort_stats("tottime").print_stats(40)
    (target_dir / "full.txt").write_text(stream.getvalue(), encoding="utf-8")

    valid_records = [record for record in records if record["valid"]]
    scheduled_requests = sum(record["scheduled_requests"]
                             for record in valid_records) or (
        records[0]["scheduled_requests"] if records else 0)
    scheduled_tokens = sum(record["scheduled_tokens"]
                           for record in valid_records) or (
        records[0]["scheduled_tokens"] if records else 0)
    rows, totals = extract_stats(stats, scheduled_requests)
    write_csv(rows, target_dir / "stats.csv", scenario,
              PROFILE_SCENARIOS[scenario]["label"],
              scheduled_requests, scheduled_tokens)

    split_totals = {
        "prefill_requests": sum(r["split"]["prefill_requests"] for r in valid_records),
        "decode_requests": sum(r["split"]["decode_requests"] for r in valid_records),
        "scheduled_requests": scheduled_requests,
    }
    prefill_total = split_totals["prefill_requests"]
    decode_total = split_totals["decode_requests"]
    mix_total = prefill_total + decode_total
    summary = {
        "scenario": scenario, "label": PROFILE_SCENARIOS[scenario]["label"],
        "kind": PROFILE_SCENARIOS[scenario]["kind"], "workload": workload,
        "iterations": iterations, "warmup": warmup,
        "golden": golden, "golden_source": golden_source,
        "validation": {
            "valid_iterations": len(valid_records),
            "invalid_iterations": [r["iteration"] for r in records
                                   if not r["valid"]],
            "invalid_reasons": {r["iteration"]: r["reasons"] for r in records
                                if not r["valid"]},
        },
        "scheduled_requests": scheduled_requests,
        "scheduled_tokens": scheduled_tokens,
        "prefill_decode_split": {
            **split_totals,
            "prefill_ratio": round(prefill_total / mix_total, 4)
            if mix_total else 0.0,
            "decode_ratio": round(decode_total / mix_total, 4)
            if mix_total else 0.0,
        },
        "simulation": {
            "simulated_output_tokens": simulated_tokens if transitions else 0,
            "transition_records": transitions,
            "boundary_note": SIMULATION_NOTE if transitions else
            "F01-P: no simulation; all requests start in WAITING.",
        },
        **totals,
        "top": [{"location": row["location"], "ncalls": row["ncalls"],
                 "tottime_s": row["tottime_s"], "cumtime_s": row["cumtime_s"],
                 "pct_of_schedule_time": row["pct_of_schedule_time"],
                 "caller_chain": [item["location"] for item in
                                  row["caller_chain"]]}
                for row in rows[:20]],
        "watchlist": watchlist_rows(rows),
        "csv": "stats.csv", "prof": "raw.prof",
    }
    invalid = summary["validation"]["invalid_iterations"]
    if invalid and strict:
        raise ProfileValidationError(
            f"{scenario}: {len(invalid)} invalid iteration(s) {invalid}; "
            f"evidence written to {target_dir}")
    return summary


def write_reports(out_dir, summaries):
    """Write root-level summary.json and HOTSPOTS.md."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "tool": VERSION, "scenarios": summaries,
        "notes": {
            "cprofile_overhead": CPROFILE_NOTE,
            "formal_measurement_separation": SEPARATION_NOTE,
            "simulation_boundary": SIMULATION_NOTE,
            "invalid_policy": ("invalid iterations are recorded in "
                               "validation and abort a strict run"),
            "normalization": ("time_per_call_s = tottime/ncalls; "
                              "time_per_request_s = tottime/total scheduled "
                              "requests over all measured iterations; "
                              "pct_of_schedule_time uses schedule() cumtime"),
        },
    }
    (out_dir / "summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")
    lines = ["# CPU Function-level Hotspots (cProfile V2, diagnostic only)",
             "", CPROFILE_NOTE, SEPARATION_NOTE, ""]
    for name, data in summaries.items():
        lines.append(
            f"## {data['label']} {name}: {data['iterations']} iterations, "
            f"schedule cumtime {data['schedule_cumtime_s']:.6f}s")
        lines.append(
            f"scheduled requests {data['scheduled_requests']}, tokens "
            f"{data['scheduled_tokens']}, invalid "
            f"{len(data['validation']['invalid_iterations'])}")
        lines.append(
            f"prefill/decode split: {data['prefill_decode_split']['prefill_ratio']}"
            f"/{data['prefill_decode_split']['decode_ratio']}")
        for item in data["top"][:8]:
            lines.append(
                f"- {item['pct_of_schedule_time']:6.2f}% {item['location']} "
                f"(ncalls {item['ncalls']})")
        lines.append("")
    (out_dir / "HOTSPOTS.md").write_text("\n".join(lines) + "\n",
                                         encoding="utf-8")
    return payload


def run_all(worktree, iterations, warmup, out_dir, golden_dir=None,
            golden_profile=None, scenarios=None, profiler_factory=None,
            simulated_tokens=1, strict=True):
    """Resolve Goldens and profile all requested scenarios."""
    names = scenarios or list(PROFILE_SCENARIOS)
    manifest = None
    if golden_dir:
        manifest = json.loads((Path(golden_dir) / "manifest.json")
                              .read_text(encoding="utf-8"))
    explicit = json.loads(Path(golden_profile).read_text(encoding="utf-8")) \
        if golden_profile else {}
    summaries = {}
    for name in names:
        workload = workload_table.load(
            [PROFILE_SCENARIOS[name]["workload"]])[
                PROFILE_SCENARIOS[name]["workload"]]
        golden = None
        source = "self-reference (exploratory only, NOT an independent Golden)"
        if name in explicit:
            golden = explicit[name]
            source = f"explicit profile golden: {golden_profile}"
        elif manifest is not None and name == "prefill":
            golden = golden_from_manifest(manifest, name)
            if golden is not None:
                source = f"frozen manifest {PROFILE_SCENARIOS[name]['workload']}"
        if golden is None:
            golden = freeze_reference(worktree, name, workload)
        summaries[name] = run_scenario(
            worktree, name, iterations, warmup, golden, out_dir,
            profiler_factory=profiler_factory, workload=workload,
            simulated_tokens=simulated_tokens, golden_source=source,
            strict=strict)
    write_reports(out_dir, summaries)
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worktree", required=True,
                        help="pinned vLLM source tree (on the Linux host)")
    parser.add_argument("--golden", default=None,
                        help="freeze_golden dir; supplies the F01-P Golden")
    parser.add_argument("--golden-profile", default=None,
                        help="JSON mapping prefill/decode/mixed -> "
                             "{scheduled_requests, scheduled_tokens, "
                             "output_sha256}")
    parser.add_argument("--scenarios", default="prefill,decode,mixed")
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--simulated-tokens", type=int, default=1)
    parser.add_argument("--no-strict", action="store_true",
                        help="record invalid iterations without aborting")
    parser.add_argument("--out", default="profile-v2")
    args = parser.parse_args()
    names = [name.strip() for name in args.scenarios.split(",") if name.strip()]
    summaries = run_all(args.worktree, args.iterations, args.warmup, args.out,
                        golden_dir=args.golden,
                        golden_profile=args.golden_profile, scenarios=names,
                        simulated_tokens=args.simulated_tokens,
                        strict=not args.no_strict)
    for name, data in summaries.items():
        print(name, json.dumps({"valid": data["validation"]["valid_iterations"],
                                "invalid": data["validation"]["invalid_iterations"],
                                "requests": data["scheduled_requests"],
                                "tokens": data["scheduled_tokens"],
                                "schedule_cumtime_s": data["schedule_cumtime_s"]}),
              flush=True)
    print("profile-v2 written to", args.out, flush=True)


if __name__ == "__main__":
    main()
