"""Compare measured run medians, without inferring correctness or significance."""
import argparse
import hashlib
import json
from pathlib import Path

from ioa.bench import METRICS, summarize


def load_measurements(folder):
    meta = json.loads((folder / "manifest.json").read_text(encoding="utf8"))
    config = meta["config"]
    rows = [json.loads((folder / f"run-{i}.json").read_text(encoding="utf8"))
            for i in range(1, config["repeats"] + 1)]
    workload = meta.get("workload")
    if workload and hashlib.sha256((folder / "workload.jsonl").read_bytes()).hexdigest() != workload["sha256"]:
        raise ValueError("Workload file hash differs from manifest")
    meta["input_tokens"] = rows[0]["total_input_tokens"]
    medians = summarize(config, rows, workload["input_lengths"] if workload else None)
    return meta, medians, rows


def load_run(folder):
    meta, medians, _ = load_measurements(folder)
    return meta, medians


def compare(base, patch):
    a, b = base[0], patch[0]
    if a.get("workload") != b.get("workload"):
        raise ValueError("Incompatible frozen workloads")
    for key in ("config", "gpu", "server", "client", "torch", "python", "input_tokens"):
        if a[key] != b[key]:
            raise ValueError(f"Incompatible {key}")
    return {k: round(100 * (patch[1][k] / base[1][k] - 1), 3) for k in METRICS}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("patch", type=Path)
    args = parser.parse_args()
    before, after = load_run(args.baseline), load_run(args.patch)
    print("vLLM", before[0]["vllm"], "->", after[0]["vllm"])
    print("Metric                      Baseline       Patch     Change")
    for name, delta in compare(before, after).items():
        print(f"{name:24} {before[1][name]:11.3f} {after[1][name]:11.3f} {delta:+9.3f}%")
