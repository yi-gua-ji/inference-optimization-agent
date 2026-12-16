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

    def overlap_ns(self, start_ns, end_ns):
        total = 0
        for event in self.events:
            low = max(event["start_ns"], start_ns)
            high = min(event["end_ns"], end_ns)
            if high > low:
                total += high - low
        return total


def measure(worktree, workload, warmup, samples, golden_digest,
            gc_policy, diagnose):
    recorder = GcRecorder() if diagnose else None
    if recorder:
        recorder.start()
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
            wall_start = time.perf_counter_ns()
            cpu_start = time.thread_time_ns()
            output = scheduler.schedule()
            elapsed = time.perf_counter_ns() - wall_start
            cpu = time.thread_time_ns() - cpu_start
            if gc_policy == "off_timed":
                gc.enable()
            state, digest = summarize_state(scheduler, output)
            del output, scheduler
            gc_overlap = (recorder.overlap_ns(wall_start, wall_start + elapsed)
                          if recorder else None)
            records.append({
                "sample_id": sample_id, "elapsed_ns": elapsed,
                "thread_cpu_ns": cpu, "gc_overlap_ns": gc_overlap,
                "output_sha256": digest,
                "matches_golden": digest == golden_digest,
                "valid": digest == golden_digest,
                "state": state if sample_id == 0 else None})
    finally:
        if recorder:
            recorder.stop()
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
    golden = json.loads((Path(args.golden) / "manifest.json")
                        .read_text(encoding="utf-8"))
    out_dir = Path(args.output)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"refusing to touch existing batch dir: {out_dir}")
    out_dir.mkdir(parents=True)
    all_records = []
    for name in args.scenarios:
        workload = workload_table.load([name])[name]
        records, recorder = measure(
            args.worktree, workload, args.warmup, args.samples,
            golden["scenarios"][name]["output_sha256"], args.gc_policy,
            diagnose=True)
        valid = [r["elapsed_ns"] for r in records if r["valid"]]
        spikes = [{"sample_id": r["sample_id"], "elapsed_ns": r["elapsed_ns"],
                   "thread_cpu_ns": r["thread_cpu_ns"],
                   "gc_overlap_ns": r["gc_overlap_ns"]}
                  for r in records
                  if r["elapsed_ns"] > 5 * statistics.median(valid)]
        print(name, json.dumps({
            "median_ns": statistics.median(valid),
            "mad_ns": statistics.median(abs(v - statistics.median(valid))
                                        for v in valid),
            "spikes": len(spikes), "spike_ids": [s["sample_id"]
                                                 for s in spikes]}), flush=True)
        all_records.extend(dict(record, batch_id=args.batch_id,
                                scenario=name) for record in records)
        if spikes:
            (out_dir / f"spikes-{name}.json").write_text(
                json.dumps(spikes, indent=2) + "\n", encoding="utf-8")
    (out_dir / "samples.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in all_records), encoding="utf-8")
    if all(r.get("gc_overlap_ns") is not None for r in all_records):
        (out_dir / "gc-events.json").write_text(json.dumps(
            recorder.events if recorder else [], indent=2) + "\n",
            encoding="utf-8")


if __name__ == "__main__":
    main()
