"""Microbenchmark runner (C3-02/03): measure Scheduler.schedule() with a
fresh, equivalent scheduler state per timed sample.

Measurement guarantees (Commit 3.5):
- raw per-sample latencies are persisted (samples.jsonl), never only summaries;
- every sample's logical result is checked against the first sample's frozen
  digest - set identity AND scheduling order are checked separately, and
  mismatched samples are marked invalid and excluded from statistics;
- median/MAD use statistics.median (unbiased for even sample counts);
  p95/p99 use the nearest-rank index method.

Usage (server, vLLM worktree active):
    python -m microbench.benchmark_scheduler --worktree <vllm> \
        --scenarios S1 S4 --samples 500 --warmup 50 --output <dir>
"""
import argparse
import json
import statistics
import time
from pathlib import Path

from microbench import workloads as workload_table
from microbench.scheduler_fixture import build_state, summarize_state


def measure(worktree, workload, warmup, samples):
    """Return (records, summary). One record per timed sample; invalid
    samples keep their data but are excluded from statistics."""
    for _ in range(warmup):
        scheduler = build_state(worktree, workload)
        scheduler.schedule()
    records = []
    reference_digest = None
    for sample_id in range(samples):
        scheduler = build_state(worktree, workload)
        start = time.perf_counter_ns()
        output = scheduler.schedule()
        elapsed = time.perf_counter_ns() - start
        state, digest = summarize_state(scheduler, output)
        if reference_digest is None:
            reference_digest = digest
        valid = digest == reference_digest
        records.append({"sample_id": sample_id, "elapsed_ns": elapsed,
                        "scheduled_requests": len(
                            state["scheduled_request_ids"]),
                        "scheduled_tokens": state["total_num_scheduled_tokens"],
                        "output_sha256": digest, "valid": valid,
                        "state": state})
    return records, reference_digest


def percentile(values, fraction):
    """Nearest-rank percentile on the sorted sample list."""
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(round(fraction * (len(ordered) - 1))))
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
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    samples_handle = (out_dir / "samples.jsonl").open("a", encoding="utf-8")
    correctness = {}
    try:
        for name in args.scenarios:
            workload = workload_table.load([name])[name]
            records, digest = measure(args.worktree, workload,
                                      args.warmup, args.samples)
            stats = compute_statistics(records)
            correctness[name] = {"reference_sha256": digest,
                                 "invalid_sample_ids": stats["invalid_sample_ids"]}
            summary[name] = {"workload": workload, "stats": stats,
                             "output_sha256": digest}
            for record in records:
                samples_handle.write(json.dumps({
                    "batch_id": args.batch_id, "scenario": name,
                    "sample_id": record["sample_id"],
                    "elapsed_ns": record["elapsed_ns"],
                    "scheduled_requests": record["scheduled_requests"],
                    "scheduled_tokens": record["scheduled_tokens"],
                    "output_sha256": record["output_sha256"],
                    "valid": record["valid"]}) + "\n")
            samples_handle.flush()
            print(name, json.dumps(stats), flush=True)
    finally:
        samples_handle.close()
    (out_dir / f"summary-{args.batch_id}.json").write_text(json.dumps(
        {"batch_id": args.batch_id,
         "workload_table_sha256": workload_table.fingerprint(),
         "results": summary, "correctness": correctness}, indent=2) + "\n",
        encoding="utf-8")
    (out_dir / "correctness.json").write_text(json.dumps(
        correctness, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
