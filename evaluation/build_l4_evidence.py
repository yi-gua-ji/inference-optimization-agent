"""Build the L4 evidence record from the c4-05a GPU run log (run dirs are
mapped from the log timestamps) and print per-load paired deltas.

    python -m evaluation.build_l4_evidence --log c4-05a-gpu.log
"""
import argparse
import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METRICS = ("output_throughput", "p99_ttft_ms", "p99_e2el_ms")


def load_median(run_dir):
    return json.loads((ROOT / "runs" / run_dir / "median.json")
                      .read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", default="c4-05a-gpu.log")
    args = parser.parse_args()
    log = (ROOT / args.log).read_text(encoding="utf-8")
    entries = []
    pending = None
    for line in log.splitlines():
        start = re.match(r"L4 (\S+) pair(\d+) (\w+) start (\S+)", line)
        if start:
            pending = {"load": start.group(1), "pair": start.group(2),
                       "variant": start.group(3), "time": start.group(4)}
            continue
        run_dir = re.match(r"(runs/\S+)", line)
        if run_dir and pending:
            pending["run_dir"] = run_dir.group(1).split("/")[-1]
            entries.append(pending)
            pending = None
    per_load = {}
    for entry in entries:
        if "run_dir" not in entry:
            continue
        medians = load_median(entry["run_dir"])
        key = (entry["load"], entry["pair"])
        per_load.setdefault(key, {})[entry["variant"]] = medians
    print(f"{len(entries)} runs parsed")
    for (load, pair), arms in sorted(per_load.items()):
        if "a" not in arms or "ap" not in arms:
            print(f"{load} pair{pair}: INCOMPLETE {sorted(arms)}")
            continue
        deltas = {}
        for metric in METRICS:
            base, cand = arms["a"][metric], arms["ap"][metric]
            direction = 1 if metric == "output_throughput" else -1
            deltas[metric] = round(direction * (cand - base) / base * 100, 3)
        print(f"{load} pair{pair}: "
              + " ".join(f"{m} {d:+.2f}%" for m, d in deltas.items()))


if __name__ == "__main__":
    main()
