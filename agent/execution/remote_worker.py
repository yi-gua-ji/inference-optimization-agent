"""Fixed worker that runs on the GPU server: one validated tool job at a time.

Idempotency on three levels:
1. Same call_id with an existing result file: return the recorded result.
2. Same call_id still RUNNING: report already_running, never re-execute.
3. Same content (tool + inputs) under a different call_id (e.g. after a
   connection drop): link to the first submission - reuse its result if
   finished, report already_running if still in flight.

Only REMOTE_TOOLS are accepted - the worker is not a general shell.
"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

from agent.execution.base import REMOTE_TOOLS


def _write_json(path, payload):
    """Atomic write so a crash mid-write cannot corrupt state."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, indent=2, ensure_ascii=False,
                               allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temp, path)


def job_fingerprint(job):
    """Content identity scoped to one task attempt.

    Retries of the same logical call inside the same task attempt dedupe to
    the first submission; the same inputs under a different task or attempt
    are independent experiments and never reuse a previous GPU result.
    """
    return hashlib.sha256(json.dumps(
        {"tool": job["tool"], "inputs": job.get("inputs") or {},
         "task_id": job.get("task_id"), "attempt": job.get("attempt", 0)},
        sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def run_job(job_path, root):
    job = json.loads(Path(job_path).read_text(encoding="utf-8-sig"))
    call_id = job["call_id"]
    tool = job["tool"]
    jobs_dir = Path(root) / "remote-jobs"
    result_path = jobs_dir / f"{call_id}.result.json"
    state_path = jobs_dir / f"{call_id}.state.json"
    if result_path.is_file():
        return json.loads(result_path.read_text(encoding="utf-8"))
    fingerprint = job_fingerprint(job)
    fp_path = jobs_dir / f"fp-{fingerprint}.json"
    fp_path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive-claim the content identity FIRST. The loser of the race
    # must NEVER reach _dispatch - it reports the original call's state
    # instead (done -> reuse, running -> wait, failed -> explicit failure).
    try:
        with open(fp_path, "x", encoding="utf-8") as handle:
            handle.write(json.dumps({"fingerprint": fingerprint,
                                     "call_id": call_id}, indent=2) + "\n")
        claimed = True
    except FileExistsError:
        claimed = False
    if not claimed:
        first = None
        try:
            first = json.loads(fp_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            first = None
        first_call = (first or {}).get("call_id") if first else None
        first_result = (jobs_dir / f"{first_call}.result.json") if first_call \
            else None
        if first_call and first_result and first_result.is_file():
            payload = json.loads(first_result.read_text(encoding="utf-8"))
            payload["reused"] = True
            payload["original_call_id"] = first_call
            _write_json(result_path, payload)
            return payload
        first_state_path = (jobs_dir / f"{first_call}.state.json") \
            if first_call else None
        if first_state_path and first_state_path.is_file():
            state = json.loads(first_state_path.read_text(encoding="utf-8"))
            if state.get("status") == "running":
                return {"call_id": call_id, "tool": tool,
                        "status": "already_running",
                        "first_call_id": first_call}
            if state.get("status") == "failed":
                return {"call_id": call_id, "tool": tool, "status": "failed",
                        "failure": f"original call {first_call} failed",
                        "original_call_id": first_call}
        return {"call_id": call_id, "tool": tool, "status": "already_running",
                "first_call_id": first_call}
    if state_path.is_file():
        try:
            previous = json.loads(state_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            previous = None
        if previous and previous.get("status") == "running":
            return {"call_id": call_id, "tool": tool, "status": "already_running"}
    _write_json(state_path, {"call_id": call_id, "status": "running",
                             "fingerprint": fingerprint,
                             "time": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                   time.gmtime())})
    payload = _dispatch(job, tool, call_id, root)
    _write_json(state_path, {"call_id": call_id, "status": payload["status"],
                             "fingerprint": fingerprint})
    _write_json(result_path, payload)
    return payload


def _dispatch(job, tool, call_id, root):
    if tool not in REMOTE_TOOLS:
        return {"call_id": call_id, "tool": tool, "status": "rejected",
                "failure": f"tool {tool!r} is not remote-executable"}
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
        # Propagate inner execution failures: a tool reporting
        # {"status": "failed"} must not let the outer job claim success.
        inner_failed = isinstance(result, dict) \
            and result.get("status") == "failed"
        return {"call_id": call_id, "tool": tool,
                "status": "failed" if inner_failed else "succeeded",
                "result": result, "remote_dir": str(folder),
                "duration_seconds": round(time.monotonic() - started, 3)}
    except Exception as exc:
        return {"call_id": call_id, "tool": tool, "status": "failed",
                "failure": f"{type(exc).__name__}: {exc}",
                "remote_dir": str(folder),
                "duration_seconds": round(time.monotonic() - started, 3)}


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
