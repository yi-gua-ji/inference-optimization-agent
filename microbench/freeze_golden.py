"""Freeze golden scheduling states from the ORIGINAL pinned vLLM source
(before any candidate patch) and verify them once. The frozen digests are
the permanent correctness oracle for A/A and future A/B microbenchmarks.

    python -m microbench.freeze_golden --worktree /tmp/micro-src \
        --out experiments/microbenchmark/golden
"""
import argparse
import json
import sys
from pathlib import Path

from microbench import workloads as workload_table
from microbench.scheduler_fixture import build_state, summarize_state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worktree", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"refusing to overwrite existing golden dir: {out}")
    out.mkdir(parents=True)
    manifest = {"frozen_from_worktree": str(args.worktree),
                "scenarios": {}, "verified": {}}
    for name, workload in workload_table.load().items():
        scheduler = build_state(args.worktree, workload)
        output = scheduler.schedule()
        state, digest = summarize_state(scheduler, output)
        del output, scheduler
        # Independent semantic checks before freezing (advisor C3-01):
        budget = workload["max_num_batched_tokens"]
        assert state["total_num_scheduled_tokens"] <= budget, name
        assert (state["scheduled_request_ids"] ==
                sorted(state["scheduled_request_ids"])), name
        assert state["preemptions"] == 0, name
        assert state["total_num_scheduled_tokens"] > 0, name
        manifest["scenarios"][name] = {"output_sha256": digest,
                                       "expected_state": state}
        manifest["verified"][name] = {"budget_respected": True,
                                      "ids_sorted": True,
                                      "no_preemption": True,
                                      "non_empty": True}
        print(name, digest, flush=True)
    import hashlib
    import subprocess
    revision = subprocess.run(
        ["git", "-C", args.worktree, "rev-parse", "HEAD"],
        capture_output=True, text=True).stdout.strip()
    manifest["source_commit"] = revision or "unknown (git archive)"
    manifest["provenance"] = {
        "scheduler_py_sha256": hashlib.sha256(
            (Path(args.worktree) / "vllm/v1/core/sched/scheduler.py")
            .read_bytes()).hexdigest(),
        "utils_py_sha256": hashlib.sha256(
            (Path(args.worktree) / "tests/v1/core/utils.py")
            .read_bytes()).hexdigest(),
        "workload_table_sha256": workload_table.fingerprint(),
        "tool_version": "microbench.freeze_golden 1.0"}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n",
                                       encoding="utf-8")
    print("frozen to", out, flush=True)


if __name__ == "__main__":
    main()
