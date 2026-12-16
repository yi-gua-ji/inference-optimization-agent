"""Build real vLLM v1 Scheduler instances from the upstream test fixtures
(tests/v1/core/utils.py of the pinned worktree) and extract normalized,
hashable scheduling state. Fixture construction is deliberately outside the
timed region of benchmark_scheduler.py."""
import hashlib
import json
import sys
from pathlib import Path


def _ensure_worktree(worktree):
    """Import the pinned source FIRST while reusing the installed wheel's
    native extensions and generated _version.py (scheduler_tests pattern)."""
    import importlib.util
    wheel_spec = importlib.util.find_spec("vllm")
    wheel_dir = (Path(wheel_spec.origin).parent
                 if wheel_spec and wheel_spec.origin else None)
    if wheel_dir and "vllm._version" not in sys.modules \
            and (wheel_dir / "_version.py").is_file():
        spec = importlib.util.spec_from_file_location("vllm._version",
                                                      wheel_dir / "_version.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules["vllm._version"] = module
    if str(worktree) not in sys.path:
        sys.path.insert(0, str(worktree))
    import vllm
    if wheel_dir and str(wheel_dir) not in vllm.__path__:
        vllm.__path__.append(str(wheel_dir))
    from vllm.v1.core.sched import scheduler as sched_module
    if not Path(sched_module.__file__).resolve().is_relative_to(
            Path(worktree).resolve()):
        raise RuntimeError("scheduler was imported from the installed wheel, "
                           "not the pinned source")
    return worktree


def build_state(worktree, workload):
    """A fresh Scheduler pre-loaded with the scenario's queued requests."""
    _ensure_worktree(Path(worktree).resolve())
    from tests.v1.core.utils import create_requests, create_scheduler
    scheduler = create_scheduler(
        max_num_seqs=workload["max_num_seqs"],
        max_num_batched_tokens=workload["max_num_batched_tokens"],
        num_blocks=20000, block_size=16, enable_prefix_caching=False)
    for request in create_requests(workload["queued_requests"],
                                   num_tokens=workload["prompt_tokens"],
                                   max_tokens=16):
        scheduler.add_request(request)
    return scheduler


def summarize_state(scheduler, output):
    """Normalized logical result + SHA-256 (no timestamps or addresses).
    Set identity and scheduling order are recorded separately so a reorder
    cannot hide behind a sorted list."""
    scheduled = dict(getattr(output, "num_scheduled_tokens", {}) or {})
    waiting_order = [getattr(request, "request_id", str(request))
                     for request in scheduler.waiting]
    running_order = [getattr(request, "request_id", str(request))
                     for request in scheduler.running]
    state = {
        "scheduled_request_ids": sorted(scheduled),
        "scheduled_request_order": list(scheduled),
        "num_scheduled_tokens": {key: scheduled[key]
                                 for key in sorted(scheduled)},
        "total_num_scheduled_tokens": getattr(
            output, "total_num_scheduled_tokens", sum(scheduled.values())),
        "waiting_count": len(scheduler.waiting),
        "waiting_request_order": waiting_order,
        "running_count": len(scheduler.running),
        "running_request_order": running_order,
        "finished_count": len(getattr(scheduler, "finished_req_ids", set())
                              or set()),
        "preemptions": len(getattr(output, "preempted_req_ids", set())
                           or set()),
    }
    digest = hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()
    return state, digest
