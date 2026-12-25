#!/usr/bin/env python3
"""Phase D Skill 3: GPU Profiling Analysis.

Two standalone modes, both calling real existing tools on real evidence:

  nsys     -> profile_report.summarize_profile() on a real Nsight Systems SQLite
              capture produced by run_profiler.py (formal GPU kernel activity
              inside one measured NVTX range).
  schedule -> microbench/profile_v2.py outputs (stats.csv / validation.json /
              summary.json) with cProfile overhead separated from formal
              measurement and attribution distortion detected from real
              cross-scenario per-call statistics.

cProfile percentages are diagnostic only. This skill never converts a hotspot
percentage into a claimed speedup.

    python3 skills/gpu_profiling_analysis/run_skill.py --input example.json
    python3 skills/gpu_profiling_analysis/run_skill.py --self-test
"""
import argparse
import csv
import json
import re
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ioa.profile_report import summarize_profile  # noqa: E402

SCHEMA = json.loads((Path(__file__).resolve().parent / "schema.json")
                    .read_text(encoding="utf-8"))
CSV_COLUMNS = (
    "function_name", "source_file", "line_number", "ncalls", "tottime_s",
    "cumtime_s", "callers", "time_per_call_s", "time_per_request_s",
    "pct_of_schedule_time",
)
SCENARIO_RE = re.compile(r"^(prefill|decode|mixed)_r\d+$")
OVERHEAD_US_PER_CALL = 1.5  # empirical midpoint of 1-2 us/call, f01 review 1.2


class SchemaValidationError(ValueError):
    pass


class EvidenceError(ValueError):
    pass


def validate_instance(instance, schema, path="$"):
    """Minimal stdlib JSON Schema validator (type/required/enum/bounds/items)."""
    types = schema.get("type")
    if types is not None:
        allowed = [types] if isinstance(types, str) else list(types)
        checks = {
            "object": lambda v: isinstance(v, dict),
            "array": lambda v: isinstance(v, list),
            "string": lambda v: isinstance(v, str),
            "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
            "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
            "boolean": lambda v: isinstance(v, bool),
            "null": lambda v: v is None,
        }
        if not any(checks[name](instance) for name in allowed):
            raise SchemaValidationError(
                f"{path}: expected {'|'.join(allowed)}, got {type(instance).__name__}")
    if "enum" in schema and instance not in schema["enum"]:
        raise SchemaValidationError(f"{path}: {instance!r} not in {schema['enum']}")
    if isinstance(instance, (int, float)) and not isinstance(instance, bool):
        if "minimum" in schema and instance < schema["minimum"]:
            raise SchemaValidationError(f"{path}: {instance} < minimum {schema['minimum']}")
        if "maximum" in schema and instance > schema["maximum"]:
            raise SchemaValidationError(f"{path}: {instance} > maximum {schema['maximum']}")
    if isinstance(instance, dict):
        for key in schema.get("required", []):
            if key not in instance:
                raise SchemaValidationError(f"{path}: missing required key {key!r}")
        props = schema.get("properties", {})
        for key, value in instance.items():
            if key in props:
                validate_instance(value, props[key], f"{path}.{key}")
            elif schema.get("additionalProperties") is False:
                raise SchemaValidationError(f"{path}: unexpected key {key!r}")
    if isinstance(instance, list) and "items" in schema:
        for index, item in enumerate(instance):
            validate_instance(item, schema["items"], f"{path}[{index}]")
    return instance


def validate_input(data):
    validate_instance(data, SCHEMA["input_schema"])
    for key in SCHEMA["mode_requirements"][data["mode"]]:
        if key not in data:
            raise SchemaValidationError(f"$.{key}: required for mode {data['mode']!r}")
    return data


def resolve_path(value, must_exist=True):
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    path = path.resolve()
    if must_exist and not path.is_file():
        raise EvidenceError(f"Missing real evidence file: {path}")
    return path


def _file_record(path):
    return {"path": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
            "size_bytes": path.stat().st_size}


def _json_load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _rel(path):
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def _claim_status():
    return {
        "status": "not_a_speedup_measurement",
        "measured_speedup_pct": None,
        "policy": ("Hotspot share / kernel time alone is not a speedup. "
                   "A percentage never implies an achievable optimization gain; "
                   "formal unprofiled paired A/B and correctness checks are required."),
    }


def _self_test_placeholder():
    return {"executed": False, "checks": [], "status": "not_run"}


def analyze_nsys(sqlite, marker, top_n=10):
    """Call real profile_report.summarize_profile() on a real Nsight SQLite."""
    sqlite_path = resolve_path(sqlite)
    # Fast read-only sanity check on the real database before the real tool call.
    with sqlite3.connect(sqlite_path.resolve().as_uri() + "?mode=ro", uri=True) as conn:
        tables = {row[0] for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}
    if not {"NVTX_EVENTS", "CUPTI_ACTIVITY_KIND_KERNEL", "StringIds"} <= tables:
        raise EvidenceError(f"Not an Nsight Systems SQLite export: {sqlite_path}")
    report = summarize_profile(sqlite_path, marker)
    total = report["cumulative_kernel_ms"] or 1.0
    windows = report["marked_window_ms"] or 1.0
    hotspots = []
    for item in report["kernels"][:top_n]:
        share = item["total_ms"] / total * 100
        hotspots.append({
            "function_name": item["name"],
            "source_file": None,
            "line_number": None,
            "ncalls": item["calls"],
            "duration_ms": item["total_ms"],
            "share_pct": round(share, 4),
            "tottime": None,
            "cumtime": None,
            "callers": None,
            "caller_chain": None,
            "time_per_call": None,
            "time_per_request": None,
            "pct_of_schedule_time": None,
            "distortion_flag": False,
            "distortion_reason": None,
        })
    devices = report["devices"]
    idle_note = []
    for device, info in devices.items():
        if info["active_share_of_kernel_span"] < 0.95:
            idle_note.append(
                f"device {device}: kernel active share of first-to-last kernel span "
                f"{info['active_share_of_kernel_span']:.4f} (<0.95) indicates GPU idle gaps; "
                "a gap is not proof of a CPU bottleneck without host-side timing.")
    return {
        "skill": "gpu_profiling_analysis",
        "mode": "nsys",
        "schema_version": SCHEMA["schema_version"],
        "measurement_class": "formal_gpu_kernel_activity_inside_one_nvtx_range",
        "provenance": {
            "tool": "profile_report.summarize_profile",
            "inputs": {"sqlite": _rel(sqlite_path), "marker": marker},
            "files": [_file_record(sqlite_path)],
        },
        "overhead_separation": {
            "formal_measurement_separate": True,
            "notes": [
                "Nsight CUDA kernel activity is measured inside the single marked NVTX range "
                "from run_profiler.py / bench.py --nvtx, not under cProfile.",
                "cumulative_kernel_ms sums per-kernel durations and can exceed wall time when "
                "kernels overlap across streams; it is not E2E latency or throughput.",
                *idle_note,
                "CUDA kernel names do not carry Python caller attribution; CPU hotspot "
                "analysis must use a separate cProfile diagnostic run.",
            ],
            "estimated_profiler_overhead_pct": None,
            "overhead_assumption": "not applicable: CUDA kernel activity inside NVTX range",
        },
        "attribution_distortion": {
            "method": "not_applicable_to_cupti_kernel_activity",
            "flagged_rows": [],
            "cross_scenario_reference": {},
            "review_citations": [],
        },
        "claim_status": _claim_status(),
        "hotspots": hotspots,
        "summary": {
            "marker": report["marker"],
            "marked_window_ms": report["marked_window_ms"],
            "kernel_count": report["kernel_count"],
            "cumulative_kernel_ms": report["cumulative_kernel_ms"],
            "devices": devices,
            "share_of_marked_window_pct": round(total / windows * 100, 4),
            "top_kernels_share_pct": round(sum(h["share_pct"] for h in hotspots), 4),
        },
        "self_test": _self_test_placeholder(),
    }


def _read_stats_csv(path):
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = [col for col in CSV_COLUMNS if col not in reader.fieldnames]
        if missing:
            raise EvidenceError(f"{path}: missing stats.csv columns {missing}")
        rows = []
        for row in reader:
            parsed = dict(row)
            parsed["line_number"] = int(row["line_number"])
            parsed["ncalls"] = int(row["ncalls"])
            for key in ("tottime_s", "cumtime_s", "time_per_call_s",
                        "time_per_request_s", "pct_of_schedule_time"):
                parsed[key] = float(row[key])
            try:
                parsed["callers"] = json.loads(row["callers"])
            except json.JSONDecodeError as exc:
                raise EvidenceError(f"{path}: invalid callers JSON: {exc}") from exc
            try:
                parsed["caller_chain"] = json.loads(row["caller_chain"])
            except (json.JSONDecodeError, KeyError):
                parsed["caller_chain"] = []
            parsed["location"] = f"{row['source_file']}:{row['line_number']}({row['function_name']})"
            rows.append(parsed)
    return rows


def _per_call_reference(comparison_root, current_scenario, current_csv):
    """Compute (per-call tottime, calls/request) of the same location across real runs."""
    reference = {}
    if comparison_root is None:
        return reference
    root = resolve_path(comparison_root, must_exist=False)
    if not root.is_dir():
        return reference
    for run_dir in sorted(root.iterdir()):
        match = SCENARIO_RE.match(run_dir.name)
        if not match or not run_dir.is_dir():
            continue
        scenario = match.group(1)
        csv_path = run_dir / scenario / "stats.csv"
        if not csv_path.is_file():
            continue
        if csv_path.resolve() == current_csv.resolve():
            continue
        for row in _read_stats_csv(csv_path):
            if row["ncalls"] <= 0:
                continue
            requests = max(1, int(row["scheduled_requests"]))
            slot = reference.setdefault(row["location"], {}).setdefault(scenario, [])
            slot.append({"median_us_per_call": row["tottime_s"] / row["ncalls"] * 1e6,
                         "calls_per_request": row["ncalls"] / requests})
    return reference


def _median(values):
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2


def _review_citations(review_md):
    if not review_md:
        return []
    path = resolve_path(review_md)
    needles = ("停顿归因失真", "周期性停顿", "cProfile", "占比高")
    citations = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if any(needle in line for needle in needles) and line.strip().startswith(("-", "1.", "2.", "3.", "4.", "#")):
            citations.append({"path": _rel(path), "line": number,
                              "text": line.strip()[:400]})
    return citations[:12]


def _check_evidence_consistency(rows, validation, summary_data, scenario):
    mismatches = []
    valid_records = [r for r in validation.get("records", []) if r.get("valid")]
    invalid_indexes = [r["iteration"] for r in validation.get("records", [])
                       if not r.get("valid")]
    val_requests = sum(int(r["scheduled_requests"]) for r in valid_records)
    val_tokens = sum(int(r["scheduled_tokens"]) for r in valid_records)
    csv_requests = {int(r["scheduled_requests"]) for r in rows}
    csv_tokens = {int(r["scheduled_tokens"]) for r in rows}
    if len(csv_requests) != 1 or next(iter(csv_requests)) != val_requests:
        mismatches.append(f"scheduled_requests mismatch: csv={csv_requests}, validation={val_requests}")
    if len(csv_tokens) != 1 or next(iter(csv_tokens)) != val_tokens:
        mismatches.append(f"scheduled_tokens mismatch: csv={csv_tokens}, validation={val_tokens}")
    scenario_data = summary_data.get("scenarios", {}).get(scenario)
    if scenario_data:
        if int(scenario_data.get("scheduled_requests", -1)) != val_requests:
            mismatches.append("summary.json scheduled_requests != validation.json")
        if scenario_data.get("validation", {}).get("invalid_iterations", []) != invalid_indexes:
            mismatches.append("summary.json invalid_iterations != validation.json")
    if mismatches:
        raise EvidenceError("Inconsistent profiling-v2 evidence: " + "; ".join(mismatches))
    return {"valid_iterations": len(valid_records), "invalid_iterations": invalid_indexes,
            "scheduled_requests": val_requests, "scheduled_tokens": val_tokens,
            "golden_source": validation.get("golden_source"), "consistency_ok": True}


def analyze_schedule(stats_csv, validation_json, summary_json, top_n=10,
                     comparison_root=None, review_md=None,
                     distortion_min_pct=10.0, distortion_ratio=2.0,
                     run_dir=None):
    """Analyze real microbench/profile_v2.py outputs with explicit caveat handling."""
    csv_path = resolve_path(stats_csv)
    val_path = resolve_path(validation_json)
    sum_path = resolve_path(summary_json)
    rows = _read_stats_csv(csv_path)
    validation = _json_load(val_path)
    summary = _json_load(sum_path)
    scenario = validation.get("scenario") or rows[0]["scenario"]
    scenario_data = summary.get("scenarios", {}).get(scenario, {})
    consistency = _check_evidence_consistency(rows, validation, summary, scenario)
    scheduled_requests = max(1, consistency["scheduled_requests"])
    cross_ref = _per_call_reference(comparison_root, scenario, csv_path)
    citations = _review_citations(review_md)

    schedule_cumtime = float(scenario_data.get("schedule_cumtime_s", 0.0))
    total_tottime = float(scenario_data.get("total_tottime_s", 0.0))
    total_calls = sum(row["ncalls"] for row in rows)
    overhead_pct = (total_calls * OVERHEAD_US_PER_CALL * 1e-6 /
                    schedule_cumtime * 100.0 if schedule_cumtime else None)

    flagged = []
    hotspots = []
    for row in rows:
        per_call = row["tottime_s"] / row["ncalls"] if row["ncalls"] else 0.0
        calls_per_request = row["ncalls"] / max(1, scheduled_requests)
        flag, reason = False, None
        others = {name: vals for name, vals in cross_ref.get(row["location"], {}).items()
                  if name != scenario and vals}
        # Only compare scenarios where the function has the same call frequency per
        # scheduled request; entry points like schedule() legitimately scale with
        # requests-per-step and must not be mistaken for attribution distortion.
        comparable = {
            name: _median([item["median_us_per_call"] for item in vals])
            for name, vals in others.items()
            if (min(item["calls_per_request"] for item in vals)
                <= calls_per_request * 1.1
                and max(item["calls_per_request"] for item in vals)
                >= calls_per_request / 1.1)
        }
        current_median = per_call * 1e6
        if (row["pct_of_schedule_time"] >= distortion_min_pct
                and row["ncalls"] >= 100 and comparable):
            baseline = min(comparable.values())
            if baseline > 0 and current_median / baseline >= distortion_ratio:
                flag = True
                reason = (
                    f"per-call tottime {current_median:.3f} us/call is "
                    f"{current_median / baseline:.2f}x the minimum other-scenario "
                    f"reference {baseline:.3f} us/call at the same "
                    f"{calls_per_request:.4f} calls/request frequency "
                    f"({', '.join(f'{k}={v:.3f}us' for k, v in comparable.items())}); "
                    "consistent with profiler overhead / periodic-stall attribution "
                    "rather than a proportional increase in real code cost")
        entry = {
            "function_name": row["function_name"],
            "source_file": row["source_file"],
            "line_number": row["line_number"],
            "ncalls": row["ncalls"],
            "duration_ms": row["tottime_s"] * 1000.0,
            "share_pct": row["pct_of_schedule_time"],
            "tottime": row["tottime_s"],
            "cumtime": row["cumtime_s"],
            "callers": row["callers"],
            "caller_chain": row["caller_chain"],
            "time_per_call": row["time_per_call_s"],
            "time_per_request": row["time_per_request_s"],
            "pct_of_schedule_time": row["pct_of_schedule_time"],
            "distortion_flag": flag,
            "distortion_reason": reason,
        }
        if flag:
            flagged.append({"location": row["location"], "share_pct": row["pct_of_schedule_time"],
                            "reason": reason})
        hotspots.append(entry)

    hotspots.sort(key=lambda item: (-item["pct_of_schedule_time"], item["function_name"]))
    hotspot_locations = {
        f"{h['source_file']}:{h['line_number']}({h['function_name']})"
        for h in hotspots[:top_n]
    } | {f["location"] for f in flagged}
    notes = summary.get("notes", {})
    overhead_notes = [
        notes.get("cprofile_overhead", ""),
        notes.get("formal_measurement_separation", ""),
        "cProfile injects ~1-2 us per Python/C call; tottime/cumtime are not wall-clock "
        "latency or throughput and must never be used to claim a speedup.",
    ]
    overhead_notes = [note for note in overhead_notes if note]
    return {
        "skill": "gpu_profiling_analysis",
        "mode": "schedule",
        "schema_version": SCHEMA["schema_version"],
        "measurement_class": "cprofile_instrumented_diagnostic_only",
        "provenance": {
            "tool": "microbench/profile_v2.py (archived outputs)",
            "inputs": {"run_dir": run_dir, "stats_csv": _rel(csv_path),
                       "validation_json": _rel(val_path), "summary_json": _rel(sum_path),
                       "comparison_root": _rel(resolve_path(comparison_root, must_exist=False))
                       if comparison_root else None},
            "files": [_file_record(csv_path), _file_record(val_path), _file_record(sum_path)],
        },
        "overhead_separation": {
            "formal_measurement_separate": True,
            "notes": overhead_notes,
            "estimated_profiler_overhead_pct": (
                round(overhead_pct, 2) if overhead_pct is not None and overhead_pct <= 100.0 else None),
            "overhead_assumption": (
                f"uniform-indicator check: {total_calls} profiled calls x "
                f"{OVERHEAD_US_PER_CALL} us/call / schedule() cumtime = "
                f"{overhead_pct:.1f}% (reported as null when >100% because the uniform "
                "per-call assumption is invalid: C builtins cost less than Python frames). "
                "Actual cProfile inflation must be measured by unprofiled wall-clock "
                "comparison (experiments/analysis/f03-candidates-and-benchmarks.md §1.2), "
                "never inferred from hotspot share; not a measured overhead"),
        },
        "attribution_distortion": {
            "method": (f"data-driven cross-scenario per-call check: flag rows with "
                       f"pct_of_schedule_time >= {distortion_min_pct}% and ncalls >= 100 "
                       f"whose median tottime/ncalls is >= {distortion_ratio}x the minimum "
                       "median per-call time of the same location in other real scenarios "
                       "at the same calls/request frequency (entry points like schedule() "
                       "are excluded because their per-call work legitimately scales with "
                       "requests per step)"),
            "flagged_rows": flagged,
            "cross_scenario_reference": {
                location: {name: {
                    "samples": len(vals),
                    "median_us_per_call": round(_median([v["median_us_per_call"] for v in vals]), 4),
                    "calls_per_request": round(_median([v["calls_per_request"] for v in vals]), 6),
                } for name, vals in scenarios.items()}
                for location, scenarios in cross_ref.items()
                if location in hotspot_locations
            },
            "review_citations": citations,
        },
        "claim_status": _claim_status(),
        "hotspots": hotspots[:top_n],
        "summary": {
            "scenario": scenario,
            "label": scenario_data.get("label", validation.get("label")),
            "iterations": scenario_data.get("iterations"),
            "warmup": scenario_data.get("warmup"),
            "schedule_cumtime_s": schedule_cumtime,
            "total_tottime_s": total_tottime,
            "profiled_calls": total_calls,
            "validation": consistency,
            "prefill_decode_split": scenario_data.get("prefill_decode_split"),
            "rows_in_csv": len(rows),
            "top_share_sum_pct": round(sum(h["share_pct"] for h in hotspots[:top_n]), 3),
            "normalization": notes.get("normalization"),
        },
        "self_test": _self_test_placeholder(),
    }


def _claim_guard(result):
    if result["claim_status"]["measured_speedup_pct"] is not None:
        raise SchemaValidationError("claim_status.measured_speedup_pct must be null")


def run_self_test():
    """Exercise both modes on real archived evidence; assert structural invariants."""
    checks = []
    nsys = analyze_nsys("agent-runs/profile-128-02/capture.sqlite", "ioa-benchmark:run-1")
    validate_instance(nsys, SCHEMA["output_schema"])
    _claim_guard(nsys)
    checks.append({"name": "nsys_real_capture", "status": "passed",
                   "kernel_count": nsys["summary"]["kernel_count"],
                   "marked_window_ms": nsys["summary"]["marked_window_ms"],
                   "cumulative_kernel_ms": nsys["summary"]["cumulative_kernel_ms"],
                   "top_kernel": nsys["hotspots"][0]["function_name"][:80],
                   "top_kernel_share_pct": nsys["hotspots"][0]["share_pct"]})
    root = ROOT / "experiments" / "profiling-v2"
    if not root.is_dir():
        raise EvidenceError(f"Missing archived profiling-v2 directory: {root}")
    runs = sorted(p for p in root.iterdir() if SCENARIO_RE.match(p.name) and p.is_dir())
    if len(runs) < 3:
        raise EvidenceError(f"Expected archived profiling-v2 runs, found {len(runs)}")
    distorted = []
    for run_dir in runs:
        scenario = SCENARIO_RE.match(run_dir.name).group(1)
        out = analyze_schedule(
            run_dir / scenario / "stats.csv",
            run_dir / scenario / "validation.json",
            run_dir / "summary.json",
            comparison_root=str(root),
            review_md="experiments/analysis/f01-hotspot-review.md",
            run_dir=_rel(run_dir),
        )
        validate_instance(out, SCHEMA["output_schema"])
        _claim_guard(out)
        if not out["summary"]["validation"]["consistency_ok"]:
            raise EvidenceError(f"Evidence consistency failed for {run_dir.name}")
        for row in out["attribution_distortion"]["flagged_rows"]:
            distorted.append({"run": run_dir.name, **row})
        checks.append({"name": f"schedule_{run_dir.name}", "status": "passed",
                       "rows": out["summary"]["rows_in_csv"],
                       "valid_iterations": out["summary"]["validation"]["valid_iterations"],
                       "schedule_cumtime_s": out["summary"]["schedule_cumtime_s"],
                       "estimated_profiler_overhead_pct":
                           out["overhead_separation"]["estimated_profiler_overhead_pct"],
                       "distortion_flags": len(out["attribution_distortion"]["flagged_rows"])})
    if not distorted:
        raise EvidenceError("No attribution distortion detected from real cross-scenario data")
    return {"executed": True, "status": "passed", "checks": checks,
            "distorted_detections": distorted,
            "distortion_detection_is_data_driven": True,
            "unmeasured_speedup_claims": 0}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="JSON input matching schema.json input_schema")
    parser.add_argument("--self-test", action="store_true",
                        help="Run on real archived profiling-v2 and Nsight SQLite artifacts")
    parser.add_argument("--output", type=Path, help="Write structured JSON result to this path")
    parser.add_argument("--mode", choices=("nsys", "schedule"))
    parser.add_argument("--sqlite", help="Nsight Systems SQLite capture (nsys mode)")
    parser.add_argument("--marker", default="ioa-benchmark:run-1")
    parser.add_argument("--stats-csv", help="profile_v2 stats.csv (schedule mode)")
    parser.add_argument("--validation-json", help="profile_v2 validation.json (schedule mode)")
    parser.add_argument("--summary-json", help="profile_v2 summary.json (schedule mode)")
    parser.add_argument("--run-dir", help="profile_v2 run directory (schedule mode)")
    parser.add_argument("--comparison-root", default="experiments/profiling-v2")
    parser.add_argument("--review-md", default="experiments/analysis/f01-hotspot-review.md")
    parser.add_argument("--top-n", type=int, default=10)
    args = parser.parse_args(argv)

    if args.self_test:
        result = {"skill": "gpu_profiling_analysis", "mode": "self-test",
                  "schema_version": SCHEMA["schema_version"], "self_test": run_self_test()}
        result["self_test"]["status"] = "passed"
        # The self-test report is a harness summary; per-run outputs are separately validated.
        payload = result["self_test"]
    else:
        if args.input:
            data = validate_input(_json_load(args.input.resolve()))
        else:
            data = {"skill": "gpu_profiling_analysis", "mode": args.mode,
                    "top_n": args.top_n, "comparison_root": args.comparison_root,
                    "review_md": args.review_md}
            for key in ("sqlite", "marker", "stats_csv", "validation_json",
                        "summary_json", "run_dir"):
                value = getattr(args, key)
                if value is not None:
                    data[key] = value
            validate_input(data)
        if data["mode"] == "nsys":
            result = analyze_nsys(data["sqlite"], data["marker"], data.get("top_n", 10))
        else:
            result = analyze_schedule(
                data["stats_csv"], data["validation_json"], data["summary_json"],
                top_n=data.get("top_n", 10),
                comparison_root=data.get("comparison_root"),
                review_md=data.get("review_md"),
                distortion_min_pct=data.get("distortion_min_pct", 10.0),
                distortion_ratio=data.get("distortion_ratio", 2.0),
                run_dir=data.get("run_dir"))
        validate_instance(result, SCHEMA["output_schema"])
        _claim_guard(result)
        payload = result
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
