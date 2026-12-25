"""SSH executor: delegate remote-only tools to the fixed worker on the GPU server.

Each call gets a unique call_id. The worker on the server is idempotent: if a
result file for the call already exists it is returned as-is, so a network
interruption after submission can never cause the same GPU experiment to run
twice. Every failure is surfaced as a structured RemoteExecutionError.
"""
import json
import subprocess
import time
from pathlib import Path

from agent.execution.base import (DEFAULT_TIMEOUT_SECONDS, REMOTE_TOOLS,
                                  RemoteExecutionError, new_call_id, run_command)


class SshExecutor:
    """Routes REMOTE_TOOLS through SSH; everything else runs locally."""

    def __init__(self, registry, host, root, timeout_seconds=None,
                 local=None, ssh_binary="ssh", scp_binary="scp"):
        from agent.execution.local_executor import LocalExecutor
        self.local = local or LocalExecutor(registry)
        self.host = host
        self.root = str(root).rstrip("/")
        self.timeout_seconds = timeout_seconds or DEFAULT_TIMEOUT_SECONDS
        self.ssh_binary = ssh_binary
        self.scp_binary = scp_binary

    def execute(self, name, inputs, *, task_dir, trace, state, attempt=None):
        if name not in REMOTE_TOOLS:
            return self.local.execute(name, inputs, task_dir=task_dir,
                                      trace=trace, state=state,
                                      attempt=attempt)
        return self._run_remote(name, inputs, task_dir, trace, state,
                                attempt=attempt)

    def _run_remote(self, name, inputs, task_dir, trace, state, attempt=None):
        call_id = new_call_id()
        record = (trace.record if trace is not None
                  else lambda *args, **kwargs: None)
        job = {"call_id": call_id, "task_id": Path(task_dir).name, "tool": name,
               "inputs": inputs, "timeout": self.timeout_seconds,
               "attempt": attempt or 0}
        job_path = Path(task_dir) / f"{name}-{call_id}.job.json"
        job_path.write_text(json.dumps(job, indent=2, ensure_ascii=False) + "\n",
                            encoding="utf-8")
        remote_job = f"{self.root}/remote-jobs/{call_id}.json"
        result_path = f"{self.root}/remote-jobs/{call_id}.result.json"
        started = time.monotonic()
        record(state, "tool_started", tool=name, executor="ssh", host=self.host,
               call_id=call_id, inputs=inputs,
               timeout_seconds=self.timeout_seconds, job_file=job_path.name)
        try:
            result = self._submit(job_path, remote_job, result_path, call_id)
        except RemoteExecutionError as exc:
            record(state, "tool_finished", tool=name, executor="ssh",
                   status="failed", call_id=call_id,
                   failure=str(exc),
                   remote_status=exc.status,
                   duration_seconds=round(time.monotonic() - started, 3))
            raise
        artifact = Path(task_dir) / f"{name}.json"
        artifact.write_text(json.dumps(result, indent=2, ensure_ascii=False,
                                       allow_nan=False) + "\n", encoding="utf-8")
        record(state, "tool_finished", tool=name, executor="ssh",
               status=result.get("status", "unknown"), call_id=call_id,
               result=artifact.name, remote_dir=result.get("remote_dir"),
               duration_seconds=round(time.monotonic() - started, 3))
        return result

    def _submit(self, job_path, remote_job, result_path, call_id):
        commands = [
            [self.ssh_binary, self.host, f"mkdir -p {self.root}/remote-jobs"],
            [self.scp_binary, str(job_path), f"{self.host}:{remote_job}"],
            [self.ssh_binary, self.host,
             f"cd {self.root} && python3 -m agent.execution.remote_worker "
             f"--job remote-jobs/{call_id}.json"],
        ]
        try:
            for index, command in enumerate(commands):
                completed = run_command(
                    command, timeout=self.timeout_seconds if index == 2 else 60)
                if completed.returncode != 0:
                    # The worker prints its structured payload to stdout even
                    # when it cannot fetch/write a result file (e.g.
                    # already_running). Parse it and recover the ORIGINAL
                    # call's result with a bounded fetch.
                    payload = None
                    stdout_lines = (completed.stdout or "").strip().splitlines()
                    for line in reversed(stdout_lines):
                        try:
                            candidate = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(candidate, dict) \
                                and candidate.get("first_call_id"):
                            payload = candidate
                            break
                    if payload and payload.get("first_call_id"):
                        original_path = result_path.replace(
                            call_id, payload["first_call_id"])
                        original = run_command(
                            [self.ssh_binary, self.host,
                             f"cat {original_path}"], timeout=60)
                        if original.returncode == 0:
                            original_payload = json.loads(original.stdout)
                            original_payload["reused"] = True
                            original_payload["original_call_id"] = \
                                payload["first_call_id"]
                            return original_payload
                        raise RemoteExecutionError(
                            f"original call {payload['first_call_id']} is "
                            "still running; fetch its result later",
                            call_id=call_id, status="already_running")
                    # A non-zero worker exit can also carry a STRUCTURED
                    # result file (reused results) - probe before treating
                    # it as a network error.
                    try:
                        return self._collect(call_id, result_path)
                    except RemoteExecutionError:
                        raise self._as_remote_error(
                            completed, call_id, result_path) from None
        except subprocess.TimeoutExpired as exc:
            raise self._as_remote_error(exc, call_id, result_path,
                                        status="timed_out") from None
        except OSError as exc:
            raise self._as_remote_error(exc, call_id, result_path) from None
        return self._collect(call_id, result_path)

    def _collect(self, call_id, result_path):
        fetched = run_command([self.ssh_binary, self.host, f"cat {result_path}"],
                              timeout=60)
        if fetched.returncode != 0:
            raise RemoteExecutionError(
                f"remote job {call_id} produced no result file", call_id=call_id,
                status="no_result")
        payload = json.loads(fetched.stdout)
        # A retry that lost the dedup race reports the ORIGINAL call; fetch
        # and attach that result so the client gets real evidence, not a
        # bare "already_running".
        if payload.get("status") == "already_running" \
                and payload.get("first_call_id"):
            original_path = result_path.replace(
                call_id, payload["first_call_id"])
            original = run_command(
                [self.ssh_binary, self.host, f"cat {original_path}"],
                timeout=60)
            if original.returncode == 0:
                original_payload = json.loads(original.stdout)
                original_payload["reused"] = True
                original_payload["original_call_id"] = \
                    payload["first_call_id"]
                return original_payload
        return payload

    def _as_remote_error(self, exc, call_id, result_path, status=None):
        """Distinguish a lost network from a job that already produced results."""
        try:
            probe = run_command([self.ssh_binary, self.host, f"cat {result_path}"],
                                timeout=60)
        except OSError:
            probe = None
        if probe is not None and probe.returncode == 0:
            # The job already finished on the server; the caller may retry the
            # fetch without re-submitting the GPU work.
            raise RemoteExecutionError(
                f"connection dropped but job {call_id} has a retrievable result",
                call_id=call_id, status="result_pending") from None
        detail = str(getattr(exc, "stderr", "") or exc).strip()[-500:]
        return RemoteExecutionError(
            f"remote job {call_id} failed: {detail}", call_id=call_id,
            status=status or "unreachable")


def main():
    import argparse
    from ioa.agent_runtime import ROOT

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="chunge")
    parser.add_argument("--root", default="~/experiments/inference-optimization-agent")
    parser.add_argument("--tool", required=True, choices=sorted(REMOTE_TOOLS))
    parser.add_argument("--inputs", required=True,
                        help="JSON string or path to a JSON file with tool inputs")
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT_SECONDS)
    args = parser.parse_args()
    raw = Path(args.inputs)
    if raw.is_file():
        inputs = json.loads(raw.read_text(encoding="utf-8-sig"))
    else:
        inputs = json.loads(args.inputs)
    task_dir = ROOT / "agent-runs" / args.task_id
    task_dir.mkdir(parents=True, exist_ok=True)
    print(task_dir, flush=True)
    executor = SshExecutor(registry=None, host=args.host, root=args.root,
                           timeout_seconds=args.timeout)
    result = executor.execute(args.tool, inputs, task_dir=task_dir, trace=None,
                              state="Remote")
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result.get("status") == "succeeded" else 1


if __name__ == "__main__":
    import sys
    raise SystemExit(main())
