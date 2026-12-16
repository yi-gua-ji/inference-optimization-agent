"""Resume-capable paired A/A calibration driver (Commit 4.2).

Runs benchmark_scheduler processes in pairs (A, A-prime of the same frozen
version). Progress is persisted to <base>/state.json after EVERY step, so an
interrupted run resumes where it stopped - completed batches are skipped,
never re-executed. Per-pair deltas are computed as soon as both processes of
a pair are done.

    nohup python -m microbench.aa_driver --worktree /tmp/micro-src \
        --pairs 10 --samples 500 --warmup 50 --cpu 8 \
        --base experiments/microbenchmark/aa-calibration > aa.log 2>&1 &
"""
import argparse
import json
import subprocess
from pathlib import Path

ENV = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
       "OPENBLAS_NUM_THREADS": "1", "PYTHONHASHSEED": "42",
       "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
       "HF_HUB_CACHE": "cache/test-fixtures"}


def load_state(base):
    state_path = Path(base) / "state.json"
    if state_path.is_file():
        return json.loads(state_path.read_text(encoding="utf-8"))
    return {"completed_batches": [], "pairs": {}}


def save_state(base, state):
    Path(base).mkdir(parents=True, exist_ok=True)
    (Path(base) / "state.json").write_text(
        json.dumps(state, indent=2) + "\n", encoding="utf-8")


def run_batch(args, base, batch_id):
    out_dir = Path(base) / f"batch-{batch_id}"
    command = ["python", "-m", "microbench.benchmark_scheduler",
               "--worktree", args.worktree,
               "--scenarios", *args.scenarios.split(","),
               "--samples", str(args.samples),
               "--warmup", str(args.warmup),
               "--batch-id", batch_id, "--output", str(out_dir)]
    if args.cpu is not None:
        command = ["taskset", "-c", str(args.cpu), *command]
    print(f"[aa] running {batch_id} (samples={args.samples})", flush=True)
    completed = subprocess.run(command, env={**__import__("os").environ,
                                             **ENV},
                               capture_output=True, text=True, timeout=7200)
    if completed.returncode != 0:
        print(f"[aa] {batch_id} FAILED:\n{completed.stderr[-800:]}",
              flush=True)
        return False
    print(f"[aa] {batch_id} done", flush=True)
    return True


def pair_delta(base, pair_id):
    pair = f"pair{pair_id:02d}"
    summary = {}
    for variant in ("a", "ap"):
        path = Path(base) / f"batch-{pair}-{variant}" / \
            f"summary-{pair}-{variant}.json"
        summary[variant] = json.loads(path.read_text(encoding="utf-8"))
    deltas = {}
    for scenario in summary["a"]["results"]:
        a = summary["a"]["results"][scenario]["stats"]["median_ns"]
        ap = summary["ap"]["results"][scenario]["stats"]["median_ns"]
        deltas[scenario] = {
            "median_a_ns": a, "median_ap_ns": ap,
            "latency_change_pct": round((ap - a) / a * 100, 3),
            "improvement_pct": round((a - ap) / a * 100, 3), "better": "lower"}
    payload = {"pair": pair, "per_scenario": deltas,
               "note": "A/A of the same frozen version: deltas measure noise"}
    (Path(base) / f"{pair}-delta.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def batch_already_done(base, batch_id):
    """A batch with a persisted summary counts as completed even when the
    state file was lost - this is what makes interrupted runs resumable."""
    return (Path(base) / f"batch-{batch_id}" /
            f"summary-{batch_id}.json").is_file()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worktree", required=True)
    parser.add_argument("--base", required=True)
    parser.add_argument("--pairs", type=int, default=10)
    parser.add_argument("--samples", type=int, default=500)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--scenarios", default="S1,S2,S3,S4,S5,S6")
    parser.add_argument("--cpu", type=int, default=None,
                        help="pin the process to one logical CPU")
    args = parser.parse_args()
    state = load_state(args.base)
    for pair_id in range(1, args.pairs + 1):
        pair = f"pair{pair_id:02d}"
        for variant in ("a", "ap"):
            batch_id = f"{pair}-{variant}"
            if batch_id in state["completed_batches"] or \
                    batch_already_done(args.base, batch_id):
                print(f"[aa] {batch_id} already completed, skipping",
                      flush=True)
                continue
            ok = run_batch(args, args.base, batch_id)
            if not ok:
                state.setdefault("failed_batches", []).append(batch_id)
                save_state(args.base, state)
                print(f"[aa] stopping; rerun the same command to resume",
                      flush=True)
                return
            state["completed_batches"].append(batch_id)
            save_state(args.base, state)
        if f"{pair}-delta" not in state.get("computed_deltas", []):
            payload = pair_delta(args.base, pair_id)
            state.setdefault("computed_deltas", []).append(f"{pair}-delta")
            state["pairs"][pair] = payload
            save_state(args.base, state)
        deltas = [v["latency_change_pct"]
                  for v in payload["per_scenario"].values()]
        print(f"[aa] {pair} deltas: {min(deltas):+.2f}% .. "
              f"{max(deltas):+.2f}%", flush=True)
    print("[aa] all pairs complete", flush=True)


if __name__ == "__main__":
    main()
