"""Build real vLLM v1 Scheduler instances from the upstream test fixtures
(tests/v1/core/utils.py of the pinned worktree) and extract normalized,
hashable scheduling state. Fixture construction is deliberately outside the
timed region of benchmark_scheduler.py."""
import hashlib
import json
import sys


def _ensure_worktree(worktree):
    if str(worktree) not in sys.path:
        sys.path.insert(0, str(worktree))


def build_state(worktree, workload):
    """A fresh Scheduler pre-loaded with the scenario's queued requests."""
    _ensure_worktree(str(worktree))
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
    """Normalized logical result + SHA-256 (no timestamps or addresses)."""
    scheduled = dict(getattr(output, "num_scheduled_tokens", {}) or {})
    state = {
        "scheduled_request_ids": sorted(scheduled),
        "num_scheduled_tokens": {key: scheduled[key]
                                 for key in sorted(scheduled)},
        "total_num_scheduled_tokens": getattr(
            output, "total_num_scheduled_tokens", sum(scheduled.values())),
        "waiting_count": len(scheduler.waiting),
        "running_count": len(scheduler.running),
        "finished_count": len(getattr(scheduler, "finished_req_ids", set())
                              or set()),
        "preemptions": len(getattr(output, "preempted_req_ids", set())
                           or set()),
    }
    digest = hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()
    return state, digest
