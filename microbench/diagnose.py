"""Diagnostics runner (C3-04.2-D1/D3): per-sample wall vs thread CPU time,
GC event recording via gc.callbacks, optional GC policies, and golden-state
validation. Raw samples are written as JSONL; full states are NOT retained
in memory (only first + invalid samples) to avoid allocator feedback into GC.

    taskset -c 8 python -m microbench.diagnose --worktree /tmp/micro-src \
        --scenarios S5 --samples 100 --gc-policy default \
        --golden experiments/microbenchmark/golden --output <dir>
"""
import argparse
import gc
import json
import statistics
import time
from pathlib import Path

from microbench import workloads as workload_table
from microbench.scheduler_fixture import build_state, summarize_state


class GcRecorder:
    """Records gen0/1/2 events with absolute monotonic timestamps."""

    def __init__(self):
        self.events = []
        self._open = None

    def start(self):
        gc.callbacks.append(self._callback)

    def stop(self):
        if self._callback in gc.callbacks:
            gc.callbacks.remove(self._callback)

    def _callback(self, phase, info):
        now = time.perf_counter_ns()
        if phase == "start":
            self._open = (now, info.get("generation"))
        else:
            start_ns, generation = self._open or (now, info.get("generation"))
            self.events.append({
                "start_ns": start_ns, "end_ns": now,
                "duration_ns": now - start_ns, "generation": generation,
                "collected": info.get("collected", 0),
                "uncollectable": info.get("uncollectable", 0)})
            self._open = None

    def overlap_by_generation(self, start_ns, end_ns):
        overlap = {0: 0, 1: 0, 2: 0}
        for event in self.events:
            low = max(event["start_ns"], start_ns)
            high = min(event["end_ns"], end_ns)
            if high > low:
                overlap[event["generation"]] += high - low
        return overlap


def measure(worktree, workload, warmup, samples, golden_digest,
            gc_policy, diagnose):
    recorder = GcRecorder() if diagnose else None
    if recorder:
        recorder.start()
    gc_was_enabled = gc.isenabled()
    records = []
    try:
        for _ in range(warmup):
            scheduler = build_state(worktree, workload)
            scheduler.schedule()
            del scheduler
        for sample_id in range(samples):
            scheduler = build_state(worktree, workload)
            if gc_policy == "off_timed":
                gc.disable()
            try:
                wall_start = time.perf_counter_ns()
                cpu_start = time.thread_time_ns()
                output = scheduler.schedule()
                elapsed = time.perf_counter_ns() - wall_start
                cpu = time.thread_time_ns() - cpu_start
            finally:
                if gc_policy == "off_timed":
                    gc.enable()
            state, digest = summarize_state(scheduler, output)
            del output, scheduler
            overlap = (recorder.overlap_by_generation(wall_start,
                                                      wall_start + elapsed)
                       if recorder else None)
            records.append({
                "sample_id": sample_id, "wall_start_ns": wall_start,
                "wall_end_ns": wall_start + elapsed, "elapsed_ns": elapsed,
                "thread_cpu_ns": cpu,
                "gc_overlap_ns": (sum(overlap.values())
                                  if overlap is not None else None),
                "gc_overlap_by_generation": overlap,
                "output_sha256": digest,
                "matches_golden": digest == golden_digest,
                "valid": digest == golden_digest,
                "state": state if sample_id == 0 else None})
    finally:
        if recorder:
            recorder.stop()
        if gc_was_enabled and not gc.isenabled():
            gc.enable()
    return records, recorder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worktree", required=True)
    parser.add_argument("--scenarios", nargs="+", default=["S5"])
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--gc-policy", choices=["default", "off_timed"],
                        default="default")
    parser.add_argument("--golden", required=True,
                        help="directory with frozen golden digests")
    parser.add_argument("--batch-id", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    scenarios = json.loads((Path(args.golden) / "manifest.json")
                           .read_text(encoding="utf-8"))["scenarios"]
    out_dir = Path(args.output)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"refusing to touch existing batch dir: {out_dir}")
    out_dir.mkdir(parents=True)
    all_records = []
    summary = {}
    for name in args.scenarios:
        workload = workload_table.load([name])[name]
        records, recorder = measure(
            args.worktree, workload, args.warmup, args.samples,
            scenarios[name]["output_sha256"], args.gc_policy, diagnose=True)
        valid = [r["elapsed_ns"] for r in records if r["valid"]]
        center = statistics.median(valid)
        spikes = [{"sample_id": r["sample_id"], "elapsed_ns": r["elapsed_ns"],
                   "thread_cpu_ns": r["thread_cpu_ns"],
                   "gc_overlap_ns": sum((r.get("gc_overlap_by_generation")
                                         or {}).values())}
                  for r in records if r["elapsed_ns"] > 5 * center]
        print(name, json.dumps({
            "median_ns": center,
            "mad_ns": statistics.median(abs(v - center) for v in valid),
            "spikes": len(spikes),
            "spike_ids": [s["sample_id"] for s in spikes]}), flush=True)
        summary[name] = {"median_ns": center, "spikes": len(spikes),
                         "spike_ids": [s["sample_id"] for s in spikes]}
        all_records.extend(dict(record, batch_id=args.batch_id,
                                scenario=name) for record in records)
        # Per-scenario artifacts: GC events and spikes never overwrite
        # another scenario's (D3.5 fix).
        scenario_dir = out_dir / name
        scenario_dir.mkdir()
        if recorder:
            (scenario_dir / "gc-events.jsonl").write_text(
                "".join(json.dumps(event) + "\n" for event in
                        recorder.events), encoding="utf-8")
        if spikes:
            (scenario_dir / "spikes.json").write_text(
                json.dumps(spikes, indent=2) + "\n", encoding="utf-8")
    (out_dir / "samples.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in all_records), encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps(
        {"batch_id": args.batch_id, "gc_policy": args.gc_policy,
         "results": summary}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
