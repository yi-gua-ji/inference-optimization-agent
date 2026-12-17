"""Executor contracts and the remote-tool placement policy.

GPU-bound tools must never run inside the Windows orchestration process; they
are delegated to a fixed worker on the GPU server. The LLM never produces
shell or SSH commands - it names a registered tool and the executors route it.
"""
import subprocess
import uuid


class RemoteExecutionError(RuntimeError):
    """A remote job failed, timed out or could not be retrieved."""

    def __init__(self, message, call_id=None, status=None):
        super().__init__(message)
        self.call_id = call_id
        self.status = status


# Tools that must execute on the GPU server (Linux + Docker + NVIDIA tooling).
REMOTE_TOOLS = frozenset({"run_tests", "run_benchmark", "run_profiler",
                          "run_correctness_collect", "get_remote_job_status",
                          "run_microbenchmark"})

DEFAULT_TIMEOUT_SECONDS = 1800


def new_call_id():
    return uuid.uuid4().hex


def run_command(command, timeout=None, capture=True):
    """Run one local process; returns CompletedProcess or raises."""
    return subprocess.run(command, timeout=timeout,
                          capture_output=capture, text=True)
