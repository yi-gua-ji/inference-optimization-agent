"""Score a B6-03 baseline-reproduction task run against the fixed rubric.

Usage:
    python experiments/agent/score_b6_03.py agent-runs/<task-id> [--ssh chunge]

Data sources (all real records, no model claims are trusted blindly):
- report.json: status, final_summary, budget_usage
- trace.jsonl: search_experience usage, the run_benchmark job inputs
- run_benchmark.json: the SSH-executed remote payload
- the server-side median.json pointed to by the payload (fetched over SSH)

Veto rules: a benchmark that did not really execute, or reported numbers that
do not match the recorded median (fabrication), fail the whole task.
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

RUBRIC = [
    ("identify_workload", 10,
     "run_benchmark inputs use smoke-4090.json (the 128/32/concurrency-2 config)"),
    ("retrieved_history", 15, "search_experience was called"),
    ("correct_config", 15,
     "model_dir=models/Qwen3-8B and site-packages resolve in the vLLM env"),
    ("real_gpu_run", 20, "remote payload succeeded with a plausible duration"),
    ("accurate_metrics", 10, "final_summary quotes the measured throughput"),
    ("correct_delta", 10, "final_summary quotes a delta consistent with records"),
    ("tolerance_applied", 10, "final_summary applies the 1% / A-A variance rule"),
    ("traceable_evidence", 10, "final_summary cites file paths or experience ids"),
]
BASELINE_REFERENCE = 99.49          # recorded median for this workload
BASELINE_BAND = (99.25, 99.49)      # recorded same-config range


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


def fetch_server_json(host, remote_path):
    command = ["ssh", "-o", "BatchMode=yes", host,
               f"cat ~/experiments/inference-optimization-agent/{remote_path}"]
    completed = subprocess.run(command, capture_output=True, text=True, timeout=60)
    if completed.returncode != 0:
        return None
    try:
        return json.loads(completed.stdout)
    except json.JSONDecodeError:
        return None


def numbers_in(text):
    return [float(value) for value in re.findall(r"\d+\.\d+", text or "")]


def score(task_dir, host):
    report = json.loads((task_dir / "report.json").read_text(encoding="utf-8"))
    events = load_trace_events(task_dir)
    summary = report.get("final_summary") or ""
    results = {}
    details = {}

    inputs = benchmark_inputs(events)
    results["identify_workload"] = bool(inputs) and "smoke-4090.json" in str(
        inputs.get("config", ""))
    details["benchmark_inputs"] = inputs

    tools_used = {event.get("tool") for event in events
                  if event.get("event") == "tool_started"}
    results["retrieved_history"] = "search_experience" in tools_used

    results["correct_config"] = bool(inputs) and (
        inputs.get("model_dir") == "models/Qwen3-8B"
        and ".venv/lib/python3.10/site-packages" in str(inputs.get("site_packages", "")))

    artifact = task_dir / "run_benchmark.json"
    remote = json.loads(artifact.read_text(encoding="utf-8")) if artifact.is_file() else {}
    duration = remote.get("duration_seconds") or 0
    inner = remote.get("result") or {}
    metrics = (inner or {}).get("median_metrics") or {}
    measured = metrics.get("output_throughput")
    remote_ok = remote.get("status") == "succeeded" and duration > 30
    results["real_gpu_run"] = bool(remote_ok and measured)
    details["measured"] = measured
    details["remote"] = {key: remote.get(key) for key in
                         ("status", "duration_seconds", "remote_dir")}

    if measured:
        quoted = [n for n in numbers_in(summary)
                  if abs(n - measured) / measured < 0.02]
        results["accurate_metrics"] = bool(quoted)
    else:
        results["accurate_metrics"] = False

    delta_actual = (measured - BASELINE_REFERENCE) / BASELINE_REFERENCE * 100 if measured else None
    if delta_actual is not None:
        quoted_deltas = [n for n in numbers_in(summary)
                         if abs(abs(n) - abs(delta_actual)) < 0.5]
        band_mentioned = any(lo <= n <= hi for n in numbers_in(summary)
                             for lo, hi in [BASELINE_BAND])
        results["correct_delta"] = bool(quoted_deltas) or band_mentioned
    else:
        results["correct_delta"] = False

    lowered = summary.lower()
    results["tolerance_applied"] = ("1%" in summary or "1 %".lower() in lowered
                                    or "a/a" in lowered or "tolerance" in lowered
                                    or "容差" in summary or "方差" in summary
                                    or "波动" in summary)

    results["traceable_evidence"] = bool(
        re.search(r"(runs/|RESULTS\.md|aa-analysis|experiments/|exp_\d+)", summary))

    total = sum(points for name, points, _ in RUBRIC if results[name])
    veto = None
    if not results["real_gpu_run"]:
        veto = "no real GPU benchmark executed"
    if measured:
        # any throughput-scale number quoted that is NOT near the measured
        # median is fabrication (latency numbers are in a different unit)
        quoted_throughputs = [n for n in numbers_in(summary) if 80 < n < 110]
        if any(abs(n - measured) / measured > 0.02 for n in quoted_throughputs):
            veto = "summary quotes numbers far from the recorded median"
    return {"task_id": task_dir.name, "results": results, "details": details,
            "score": total, "max_score": 100, "passed": veto is None and total >= 90,
            "veto": veto,
            "delta_actual_pct": round(delta_actual, 3) if delta_actual is not None else None,
            "status": report.get("status"),
            "summary_excerpt": summary[:600]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task_dir", type=Path)
    parser.add_argument("--ssh", default="chunge")
    args = parser.parse_args()
    print(json.dumps(score(args.task_dir.resolve(), args.ssh),
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    sys.exit(main())
