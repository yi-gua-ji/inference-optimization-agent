"""Workload scenarios S1-S6 (advisor C3-02 table). Every scenario records
queue size, prompt length and scheduler capacity so queueing effects are not
hidden by a default max_num_seqs."""
import json
from pathlib import Path

WORKLOADS_PATH = Path(__file__).resolve().parent / "workloads.json"

SCENARIOS = {
    "S1": {"queued_requests": 1, "prompt_tokens": 128, "max_num_seqs": 128,
           "max_num_batched_tokens": 8192},
    "S2": {"queued_requests": 8, "prompt_tokens": 128, "max_num_seqs": 128,
           "max_num_batched_tokens": 8192},
    "S3": {"queued_requests": 32, "prompt_tokens": 128, "max_num_seqs": 128,
           "max_num_batched_tokens": 8192},
    "S4": {"queued_requests": 64, "prompt_tokens": 128, "max_num_seqs": 128,
           "max_num_batched_tokens": 8192},
    "S5": {"queued_requests": 128, "prompt_tokens": 128, "max_num_seqs": 128,
           "max_num_batched_tokens": 8192},
    "S6": {"queued_requests": 32, "prompt_tokens": 512, "max_num_seqs": 128,
           "max_num_batched_tokens": 8192},
    # F-03: dedicated decode and mixed scenarios (state advanced to RUNNING
    # by one un-timed schedule() + simulated single-token transition).
    # `kind` is consumed by benchmark_scheduler; all four capacity keys keep
    # the S1-S6 contract.
    "S7-D": {"queued_requests": 64, "prompt_tokens": 128, "max_num_seqs": 128,
             "max_num_batched_tokens": 8192, "kind": "decode"},
    "S8-M": {"queued_requests": 128, "prompt_tokens": 128, "max_num_seqs": 128,
             "max_num_batched_tokens": 8192, "kind": "mixed"},
    # H2 (Commit: request-granularity study): fixed 8192-token budget,
    # varying the number of scheduled requests. Queue scale follows the
    # request count so queueing depth stays comparable to S-series.
    "H2-01": {"queued_requests": 8, "prompt_tokens": 1024,
              "max_num_seqs": 128, "max_num_batched_tokens": 8192},
    "H2-02": {"queued_requests": 16, "prompt_tokens": 512,
              "max_num_seqs": 128, "max_num_batched_tokens": 8192},
    "H2-03": {"queued_requests": 32, "prompt_tokens": 256,
              "max_num_seqs": 128, "max_num_batched_tokens": 8192},
    "H2-04": {"queued_requests": 64, "prompt_tokens": 128,
              "max_num_seqs": 128, "max_num_batched_tokens": 8192},
    "H2-05": {"queued_requests": 128, "prompt_tokens": 64,
              "max_num_seqs": 128, "max_num_batched_tokens": 8192},
}


def load(scenario_names=None):
    names = scenario_names or list(SCENARIOS)
    unknown = [name for name in names if name not in SCENARIOS]
    if unknown:
        raise KeyError(f"unknown scenarios: {unknown}")
    return {name: dict(SCENARIOS[name]) for name in names}


def fingerprint():
    """Stable hash of the scenario table for experiment records."""
    import hashlib
    return hashlib.sha256(
        json.dumps(SCENARIOS, sort_keys=True).encode()).hexdigest()[:16]
