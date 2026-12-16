"""Microbenchmark runner (C3-02/03): measure Scheduler.schedule() with a
fresh, equivalent scheduler state per timed sample.

Measurement guarantees (Commit 3.5 / 4.2):
- raw per-sample latencies are persisted (samples.jsonl), never only summaries;
- the expected logical state is frozen from a dedicated reference build
  BEFORE timing, so a batch that consistently schedules wrongly cannot pass
  against its own first sample;
- set identity AND scheduling order are recorded separately; samples whose
  digest differs are marked invalid and excluded from statistics;
- the previous sample's output/scheduler are explicitly released outside the
  timed region (refcount destructors must not pollute the next measurement);
- median/MAD use statistics.median (unbiased for even counts); p95/p99 use
  true nearest-rank (ceil(f*N)-1);
- batch output directories are created once and never appended to.

Usage (server, vLLM worktree active):
    taskset -c 8 python -m microbench.benchmark_scheduler --worktree <vllm> \
        --scenarios S1 S4 --samples 500 --warmup 50 --output <dir>
"""
import argparse
import json
import math
import statistics
import time
from pathlib import Path

from microbench import workloads as workload_table
from microbench.scheduler_fixture import build_state, summarize_state


def frozen_reference(worktree, workload):
    """A dedicated reference build freezes the expected logical state before
    any timed measurement."""
    scheduler = build_state(worktree, workload)
    output = scheduler.schedule()
    state, digest = summarize_state(scheduler, output)
    del output, scheduler
    return state, digest


def measure(worktree, workload, warmup, samples, reference_digest):
    """Timed samples; construction and validation outside the clock."""
    for _ in range(warmup):
        scheduler = build_state(worktree, workload)
        scheduler.schedule()
        del scheduler
    records = []
    for sample_id in range(samples):
        scheduler = build_state(worktree, workload)
        start = time.perf_counter_ns()
        output = scheduler.schedule()
        elapsed = time.perf_counter_ns() - start
        state, digest = summarize_state(scheduler, output)
        del output, scheduler
        valid = digest == reference_digest
        records.append({"sample_id": sample_id, "elapsed_ns": elapsed,
                        "scheduled_requests": len(
                            state["scheduled_request_ids"]),
                        "scheduled_tokens": state["total_num_scheduled_tokens"],
                        "output_sha256": digest, "valid": valid,
                        "state": state})
    return records


def percentile(values, fraction):
    """True nearest-rank: ceil(f * N) - 1 on the sorted list."""
    ordered = sorted(values)
    index = max(0, math.ceil(fraction * len(ordered)) - 1)
    return ordered[index]


def compute_statistics(records):
    valid = [record["elapsed_ns"] for record in records if record["valid"]]
    center = statistics.median(valid)
    mad = statistics.median(abs(value - center) for value in valid)
    invalid = [record["sample_id"] for record in records if not record["valid"]]
    scheduled_requests = records[0]["scheduled_requests"]
    scheduled_tokens = records[0]["scheduled_tokens"]
    return {"median_ns": center, "mean_ns": round(statistics.mean(valid)),
            "p95_ns": percentile(valid, 0.95), "p99_ns": percentile(valid, 0.99),
            "mad_ns": mad, "valid_samples": len(valid),
            "invalid_samples": len(invalid), "invalid_sample_ids": invalid,
            "scheduled_requests": scheduled_requests,
            "scheduled_tokens": scheduled_tokens,
            "ns_per_request": round(center / scheduled_requests, 1)
            if scheduled_requests else None,
            "ns_per_token": round(center / scheduled_tokens, 1)
            if scheduled_tokens else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worktree", required=True)
    parser.add_argument("--scenarios", nargs="+", default=list(
        workload_table.SCENARIOS))
    parser.add_argument("--samples", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--batch-id", default="batch-001")
    parser.add_argument("--output", required=True,
                        help="Output directory for samples.jsonl/summary.json")
    args = parser.parse_args()
    out_dir = Path(args.output)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"refusing to touch existing batch dir: {out_dir}")
    out_dir.mkdir(parents=True)
    summary = {}
    correctness = {}
    records_out = []
    for name in args.scenarios:
        workload = workload_table.load([name])[name]
        _, reference_digest = frozen_reference(args.worktree, workload)
        records = measure(args.worktree, workload, args.warmup,
                          args.samples, reference_digest)
        stats = compute_statistics(records)
        correctness[name] = {"reference_sha256": reference_digest,
                             "invalid_sample_ids": stats["invalid_sample_ids"]}
        summary[name] = {"workload": workload, "stats": stats,
                         "output_sha256": reference_digest}
        records_out.extend(dict(record, batch_id=args.batch_id,
                                scenario=name) for record in records)
        print(name, json.dumps(stats), flush=True)
    (out_dir / "samples.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records_out),
        encoding="utf-8")
    (out_dir / f"summary-{args.batch_id}.json").write_text(json.dumps(
        {"batch_id": args.batch_id,
         "workload_table_sha256": workload_table.fingerprint(),
         "results": summary, "correctness": correctness}, indent=2) + "\n",
        encoding="utf-8")
    (out_dir / "correctness.json").write_text(json.dumps(
        correctness, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
