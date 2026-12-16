"""Microbenchmark runner (C3-02/03): measure Scheduler.schedule() with a
fresh, equivalent scheduler state per timed sample.

Usage (server, vLLM worktree active):
    python -m microbench.benchmark_scheduler --worktree <vllm> \
        --scenarios S1 S4 --samples 50 --warmup 10
"""
import argparse
import json
import time
from pathlib import Path

from microbench import workloads as workload_table
from microbench.scheduler_fixture import build_state, summarize_state


def measure(worktree, workload, warmup, samples):
    """Return per-call latency list (ns) + correctness digest of the first
    scheduled result. Every timed call rebuilds an equivalent state."""
    for _ in range(warmup):
        scheduler = build_state(worktree, workload)
        scheduler.schedule()
    latencies = []
    digest = None
    state = None
    for _ in range(samples):
        scheduler = build_state(worktree, workload)
        start = time.perf_counter_ns()
        output = scheduler.schedule()
        elapsed = time.perf_counter_ns() - start
        state, digest = summarize_state(scheduler, output)
        latencies.append(elapsed)
    return latencies, state, digest


def percentile(values, fraction):
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(round(fraction * (len(ordered) - 1))))
    return ordered[index]


def statistics(latencies, workload, state):
    ordered = sorted(latencies)
    median = ordered[len(ordered) // 2]
    mean = sum(ordered) / len(ordered)
    mad = sorted(abs(v - median) for v in ordered)[len(ordered) // 2]
    scheduled_requests = state["total"] if False else len(
        state["scheduled_request_ids"])
    scheduled_tokens = state["total_num_scheduled_tokens"]
    return {"median_ns": median, "mean_ns": round(mean),
            "p95_ns": percentile(ordered, 0.95), "p99_ns": percentile(ordered, 0.99),
            "mad_ns": mad, "scheduled_requests": scheduled_requests,
            "scheduled_tokens": scheduled_tokens,
            "ns_per_request": round(median / scheduled_requests, 1) if scheduled_requests else None,
            "ns_per_token": round(median / scheduled_tokens, 1) if scheduled_tokens else None,
            "samples": len(ordered)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worktree", required=True)
    parser.add_argument("--scenarios", nargs="+", default=list(
        workload_table.SCENARIOS))
    parser.add_argument("--samples", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    results = {}
    for name in args.scenarios:
        workload = workload_table.load([name])[name]
        latencies, state, digest = measure(args.worktree, workload,
                                           args.warmup, args.samples)
        stats = statistics(latencies, workload, state)
        results[name] = {"workload": workload, "stats": stats,
                         "state": state, "output_sha256": digest}
        print(name, json.dumps(stats), flush=True)
    if args.output:
        Path(args.output).write_text(
            json.dumps({"workload_table_sha256": workload_table.fingerprint(),
                        "results": results}, indent=2) + "\n",
            encoding="utf-8")


if __name__ == "__main__":
    main()
