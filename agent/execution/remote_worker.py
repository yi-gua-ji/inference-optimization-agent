"""Fixed worker that runs on the GPU server: one validated tool job at a time.

The worker is idempotent. Before touching the GPU it checks for an existing
result file; a retried submission after a network drop returns the recorded
result instead of re-running the experiment. Only REMOTE_TOOLS are accepted -
the worker is not a general shell.
"""
import argparse
import json
import time
from pathlib import Path

from agent.execution.base import REMOTE_TOOLS


def run_job(job_path, root):
    job = json.loads(Path(job_path).read_text(encoding="utf-8-sig"))
    call_id = job["call_id"]
    tool = job["tool"]
    result_path = Path(root) / "remote-jobs" / f"{call_id}.result.json"
    if result_path.is_file():
        # Idempotent: never re-submit the same GPU experiment.
        return json.loads(result_path.read_text(encoding="utf-8"))
    if tool not in REMOTE_TOOLS:
        payload = {"call_id": call_id, "tool": tool, "status": "rejected",
                   "failure": f"tool {tool!r} is not remote-executable"}
    else:
        from agent.tool_registry import default_registry
        from agent.trace import TaskTrace
        folder = (Path(root) / "agent-runs" / str(job.get("task_id") or "remote")
                  / f"remote-{call_id}")
        folder.mkdir(parents=True, exist_ok=True)
        trace = TaskTrace(folder)
        started = time.monotonic()
        try:
            result = default_registry().dispatch(
                tool, job.get("inputs") or {}, task_dir=folder, trace=trace,
                state="Remote")
            payload = {"call_id": call_id, "tool": tool, "status": "succeeded",
                       "result": result, "remote_dir": str(folder),
                       "duration_seconds": round(time.monotonic() - started, 3)}
        except Exception as exc:
            payload = {"call_id": call_id, "tool": tool, "status": "failed",
                       "failure": f"{type(exc).__name__}: {exc}",
                       "remote_dir": str(folder),
                       "duration_seconds": round(time.monotonic() - started, 3)}
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False,
                                      allow_nan=False) + "\n", encoding="utf-8")
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True, help="Path to the job JSON file")
    parser.add_argument("--root", default=".", help="Experiment repository root")
    args = parser.parse_args()
    # Docker bind mounts require absolute host paths.
    payload = run_job(args.job, Path(args.root).resolve())
    print(json.dumps(payload, ensure_ascii=False))
    return 0 if payload.get("status") in ("succeeded", "rejected") else 1


if __name__ == "__main__":
    import sys
    raise SystemExit(main())
