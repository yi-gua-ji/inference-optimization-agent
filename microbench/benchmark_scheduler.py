"""Microbenchmark runner (C3-02/03): measure Scheduler.schedule() with a
fresh, equivalent scheduler state per timed sample.

Measurement guarantees (Commit 4.2):
- raw per-sample latencies are persisted (samples.jsonl), never only summaries;
- correctness: every sample is validated against the independent Golden
  State (--golden, mandatory for official runs) or, for exploratory runs,
  a dedicated reference build; set identity AND scheduling order are
  recorded separately; digest-mismatched samples are marked invalid and
  excluded from statistics;
- the previous sample's output/scheduler are explicitly released outside
  the timed region (refcount destructors must not pollute the next one);
- --gc-policy: default keeps Python runtime behaviour; off_timed disables
  auto-GC inside the timed region and restores it in a finally block - the
  official local-performance acceptance mode;
- the run's config fingerprint (workloads, warmup/samples, gc policy,
  golden manifest, runner source) is written into the summary so campaign
  drivers can verify batch identity before reusing anything;
- batch output directories are created once and never appended to.

Usage:
    taskset -c 8 python -m microbench.benchmark_scheduler --worktree <vllm> \
        --golden <dir> --gc-policy off_timed --samples 500 --warmup 50 \
        --output <dir>
"""
import argparse
import gc
import hashlib
import json
import math
import statistics
import time
from pathlib import Path

from microbench import workloads as workload_table
from microbench.scheduler_fixture import build_state, summarize_state


def frozen_reference(worktree, workload):
    """A dedicated reference build freezes the expected logical state before
    any timed measurement (exploratory mode only)."""
    scheduler = build_state(worktree, workload)
    output = scheduler.schedule()
    state, digest = summarize_state(scheduler, output)
    del output, scheduler
    return state, digest


def measure(worktree, workload, warmup, samples, reference_digest,
            gc_policy="default"):
    """Timed samples; construction and validation outside the clock."""
    for _ in range(warmup):
        scheduler = build_state(worktree, workload)
        scheduler.schedule()
        del scheduler
    records = []
    for sample_id in range(samples):
        scheduler = build_state(worktree, workload)
        gc_was_enabled = gc.isenabled()
        if gc_policy == "off_timed":
            gc.disable()
        try:
            start = time.perf_counter_ns()
            output = scheduler.schedule()
            elapsed = time.perf_counter_ns() - start
        finally:
            if gc_was_enabled:
                gc.enable()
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
    if not valid:
        # Every sample failed the Golden check: report it explicitly instead
        # of crashing on an empty median.
        return {"median_ns": None, "mean_ns": None, "p95_ns": None,
                "p99_ns": None, "mad_ns": None, "valid_samples": 0,
                "invalid_samples": len(records),
                "invalid_sample_ids": [record["sample_id"]
                                       for record in records],
                "scheduled_requests": records[0]["scheduled_requests"],
                "scheduled_tokens": records[0]["scheduled_tokens"],
                "ns_per_request": None, "ns_per_token": None}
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


def config_fingerprint(samples, warmup, scenarios, gc_policy,
                       golden_manifest_sha256):
    payload = {"scenarios": scenarios, "samples": samples,
               "warmup": warmup, "gc_policy": gc_policy,
               "golden_manifest_sha256": golden_manifest_sha256,
               "workload_table_sha256": workload_table.fingerprint(),
               "runner_sha256": hashlib.sha256(
                   Path(__file__).read_bytes()).hexdigest()}
    return {"config_sha256": hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode()).hexdigest(),
        "config": payload}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worktree", required=True)
    parser.add_argument("--scenarios", nargs="+", default=list(
        workload_table.SCENARIOS))
    parser.add_argument("--samples", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--gc-policy", choices=["default", "off_timed"],
                        default="default")
    parser.add_argument("--golden", default=None,
                        help="frozen golden dir; official runs MUST pass it")
    parser.add_argument("--batch-id", default="batch-001")
    parser.add_argument("--output", required=True,
                        help="Output directory for samples.jsonl/summary.json")
    args = parser.parse_args()
    golden_sha = None
    scenarios_digests = None
    if args.golden:
        manifest_path = Path(args.golden) / "manifest.json"
        golden_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        scenarios_digests = {name: record["output_sha256"] for name, record
                             in manifest["scenarios"].items()}
    fingerprint = config_fingerprint(args.samples, args.warmup,
                                     args.scenarios, args.gc_policy,
                                     golden_sha)
    out_dir = Path(args.output)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"refusing to touch existing batch dir: {out_dir}")
    out_dir.mkdir(parents=True)
    summary = {}
    correctness = {}
    records_out = []
    for name in args.scenarios:
        workload = workload_table.load([name])[name]
        if scenarios_digests is not None:
            reference_digest = scenarios_digests[name]
        else:
            _, reference_digest = frozen_reference(args.worktree, workload)
        records = measure(args.worktree, workload, args.warmup,
                          args.samples, reference_digest, args.gc_policy)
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
        {"batch_id": args.batch_id, **fingerprint,
         "workload_table_sha256": workload_table.fingerprint(),
         "results": summary, "correctness": correctness}, indent=2) + "\n",
        encoding="utf-8")
    (out_dir / "correctness.json").write_text(json.dumps(
        correctness, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
