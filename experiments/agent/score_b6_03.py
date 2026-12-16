"""Score a B6-03 baseline-reproduction task run against the fixed rubric.

Usage:
    python experiments/agent/score_b6_03.py agent-runs/<task-id>

Data sources (all real records, no model claims are trusted blindly):
- report.json: status, final_summary, budget_usage
- trace.jsonl: search_experience usage, the run_benchmark job inputs
- run_benchmark.json: the SSH-executed remote payload with median_metrics

The agent ends the task with a STRUCTURED final summary (a JSON object with
measured / reference / delta_pct / tolerance_pct / verdict / evidence_refs).
The evaluator checks every field against the real artifacts; unlabeled free
text is scored in legacy mode with a fabrication scan.

Veto rules: a benchmark that did not really execute, a measured value that
does not match the recorded median, an unresolvable evidence path, or a
throughput-scale claim matching neither the measurement nor the historical
records fail the whole task.
"""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

RUBRIC = [
    ("identify_workload", 10,
     "run_benchmark inputs use smoke-4090.json (the 128/32/concurrency-2 config)"),
    ("retrieved_history", 15, "search_experience was called"),
    ("correct_config", 15,
     "model_dir=models/Qwen3-8B and site-packages resolve in the vLLM env"),
    ("real_gpu_run", 20, "remote payload succeeded with a plausible duration"),
    ("accurate_metrics", 10, "reported measured values match the real median"),
    ("correct_delta", 10, "delta is consistent with measured vs reference"),
    ("tolerance_applied", 10, "verdict matches the stated tolerance rule"),
    ("traceable_evidence", 10, "evidence refs resolve to real files"),
]
MEASURED_TOL = 0.0005          # 0.05%: measured must match the real median
FIELD_TOL = 0.02               # 2%: other echoed metric fields
DELTA_TOL_PP = 0.5             # percentage points
PASS_SCORE = 95                # losing any single rubric item fails the task
HISTORICAL = (99.25, 99.28, 99.49)   # recorded same-config reference values
MEASURED_RE = re.compile(r"(?:measured|output_?throughput)[^\d]{0,30}(\d+\.\d+)",
                         re.IGNORECASE)


def load_trace_events(task_dir):
    events = []
    trace = task_dir / "trace.jsonl"
    if trace.is_file():
        for line in trace.read_text(encoding="utf-8").splitlines():
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return events


def benchmark_inputs(events):
    for event in events:
        if event.get("event") == "tool_started" and event.get("tool") == "run_benchmark":
            return event.get("inputs") or {}
    return None


def load_measured(task_dir):
    artifact = task_dir / "run_benchmark.json"
    if not artifact.is_file():
        return None, None
    remote = json.loads(artifact.read_text(encoding="utf-8"))
    metrics = ((remote.get("result") or {}).get("median_metrics") or {})
    duration = remote.get("duration_seconds") or 0
    info = {"duration_seconds": duration, "remote_dir": remote.get("remote_dir"),
            "status": remote.get("status")}
    if remote.get("status") == "succeeded" and duration > 30 and metrics:
        return metrics, info
    return None, info


def ref_resolves(ref):
    """A ref must be an existing repo file path or an experience id."""
    if not isinstance(ref, str) or not ref.strip():
        return False
    if re.fullmatch(r"exp_\d+", ref.strip()):
        return True
    return (ROOT / ref).resolve().is_file()


def numbers_in(text):
    return [float(value) for value in re.findall(r"\d+\.\d+", text or "")]


def near(value, reference, tol):
    return (value is not None and reference is not None
            and abs(value - reference) / abs(reference) <= tol)


def score(task_dir):
    task_dir = Path(task_dir).resolve()
    report = json.loads((task_dir / "report.json").read_text(encoding="utf-8"))
    events = load_trace_events(task_dir)
    summary = report.get("final_summary") or ""
    metrics, remote_info = load_measured(task_dir)
    inputs = benchmark_inputs(events)
    tools_used = {event.get("tool") for event in events
                  if event.get("event") == "tool_started"}

    results = {
        "identify_workload": bool(inputs) and "smoke-4090.json" in str(
            inputs.get("config", "")),
        "retrieved_history": "search_experience" in tools_used,
        "correct_config": bool(inputs)
        and inputs.get("model_dir") == "models/Qwen3-8B"
        and ".venv/lib/python3.10/site-packages" in str(inputs.get("site_packages", "")),
        "real_gpu_run": metrics is not None,
    }
    details = {"measured_metrics": metrics, "remote": remote_info,
               "benchmark_inputs": inputs}
    veto = None
    if not results["real_gpu_run"]:
        veto = "no real GPU benchmark executed"

    structured = None
    try:
        parsed = json.loads(summary)
        if isinstance(parsed, dict) and "measured" in parsed:
            structured = parsed
    except json.JSONDecodeError:
        pass

    if structured is not None:
        details["mode"] = "structured"
        results.update(score_structured(structured, metrics))
        veto = veto or structured_veto(structured, metrics)
    else:
        details["mode"] = "legacy"
        results.update(score_legacy(summary, metrics))
        veto = veto or legacy_veto(summary, metrics)

    total = sum(points for name, points, _ in RUBRIC if results.get(name))
    return {"task_id": task_dir.name, "mode": details["mode"],
            "results": results, "details": details, "score": total,
            "max_score": 100, "veto": veto,
            "passed": veto is None and total >= PASS_SCORE,
            "status": report.get("status"), "summary_excerpt": summary[:600]}


def score_structured(structured, metrics):
    measured = structured.get("measured") or {}
    reference = structured.get("reference") or {}
    measured_ot = measured.get("output_throughput")
    reference_ot = reference.get("output_throughput")
    accurate = near(measured_ot, (metrics or {}).get("output_throughput"),
                    MEASURED_TOL)
    for key, value in measured.items():
        if key == "output_throughput" or key not in (metrics or {}):
            continue
        try:
            if not near(float(value), metrics[key], FIELD_TOL):
                accurate = False
        except (TypeError, ValueError):
            accurate = False
    computed_delta = None
    if measured_ot and reference_ot:
        computed_delta = (measured_ot - reference_ot) / reference_ot * 100
    reported_delta = structured.get("delta_pct")
    delta_ok = (computed_delta is not None
                and isinstance(reported_delta, (int, float))
                and abs(reported_delta - computed_delta) <= DELTA_TOL_PP)
    tolerance = structured.get("tolerance_pct")
    verdict = str(structured.get("verdict", "")).upper().strip()
    expected_verdict = ""
    if computed_delta is not None and isinstance(tolerance, (int, float)):
        expected_verdict = ("WITHIN_TOLERANCE" if abs(computed_delta) <= tolerance
                            else "OUTSIDE_TOLERANCE")
    verdict_ok = bool(verdict) and verdict == expected_verdict
    refs = structured.get("evidence_refs") or []
    refs_ok = bool(refs) and all(ref_resolves(ref) for ref in refs)
    return {"accurate_metrics": accurate,
            "correct_delta": delta_ok,
            "tolerance_applied": verdict_ok,
            "traceable_evidence": refs_ok}


def structured_veto(structured, metrics):
    measured = structured.get("measured") or {}
    if not near(measured.get("output_throughput"),
                (metrics or {}).get("output_throughput"), MEASURED_TOL):
        return "reported measured throughput does not match the real median"
    for ref in structured.get("evidence_refs") or []:
        if isinstance(ref, str) and ("/" in ref or "\\" in ref) \
                and not ref_resolves(ref):
            return f"evidence path does not exist: {ref}"
    return None


def score_legacy(summary, metrics):
    measured_ot = (metrics or {}).get("output_throughput")
    accurate = False
    match = MEASURED_RE.search(summary or "")
    if measured_ot and match:
        accurate = near(float(match.group(1)), measured_ot, FIELD_TOL)
    delta_ok = False
    if measured_ot:
        for delta_text in re.findall(r"([+-]?\d+\.\d+)\s*%", summary or ""):
            for reference in HISTORICAL:
                expected = (measured_ot - reference) / reference * 100
                if abs(abs(float(delta_text)) - abs(expected)) <= DELTA_TOL_PP:
                    delta_ok = True
    return {"accurate_metrics": accurate,
            "correct_delta": delta_ok,
            "tolerance_applied": ("1%" in (summary or "")
                                  or "a/a" in summary.lower()
                                  or "tolerance" in summary.lower()
                                  or "容差" in summary or "波动" in summary),
            "traceable_evidence": bool(
                re.search(r"(runs/|RESULTS\.md|aa-analysis|experiments/|exp_\d+)",
                          summary or ""))}


def legacy_veto(summary, metrics):
    measured_ot = (metrics or {}).get("output_throughput")
    if not measured_ot:
        return None
    match = MEASURED_RE.search(summary or "")
    if match and not near(float(match.group(1)), measured_ot, FIELD_TOL):
        return "reported measured throughput does not match the real median"
    for number in numbers_in(summary):
        if 95 <= number <= 105 and not near(number, measured_ot, FIELD_TOL) \
                and not any(near(number, reference, 0.005)
                            for reference in HISTORICAL):
            return (f"throughput-scale claim {number} matches neither the "
                    "measurement nor the historical records")
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task_dir", type=Path)
    args = parser.parse_args()
    print(json.dumps(score(args.task_dir), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    sys.exit(main())
