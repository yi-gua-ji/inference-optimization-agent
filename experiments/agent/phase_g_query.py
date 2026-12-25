"""Deterministic Memory query builder for Phase G (public task metadata only).

The experience store is a potential leakage channel: a query built from oracle
answers would let a "Memory ON" arm see information that a "Memory OFF" arm
cannot. This module therefore reads ONLY the public fields of a task from
evaluation/tasks.json and performs no filesystem access at all.

Returns a structured query with {task_type, tags, top_k} plus provenance:
query_source="public_task_metadata_only" and a SHA-256 of the canonical query.
"""
import hashlib
import json
import re

QUERY_SOURCE = "public_task_metadata_only"
DEFAULT_TOP_K = 5
PUBLIC_TASK_FIELDS = ("task_id", "kind", "difficulty", "dataset", "statement",
                      "allowed_tools")

# Stable task_type tags derived from the public `kind` field. These align with
# the existing experience store vocabulary so retrieval produces real hits.
KIND_TO_TASK_TYPE = {
    "analysis": "acceptance_calibration",
    "source": "source_analysis",
    "execution": "baseline_measurement",
    "recovery": "environment_fault",
    "reasoning": "experiment_policy",
}

# Fixed domain keyword whitelist: statement keyword -> canonical store tag.
# No oracle text, answer or task-specific numeric constant is ever used.
DOMAIN_KEYWORDS = {
    "ttft": "ttft",
    "p50": "p50",
    "p95": "p95",
    "p99": "p99",
    "throughput": "throughput",
    "token/s": "throughput",
    "tokens/s": "throughput",
    "concurrency": "concurrency",
    "concurrent": "concurrency",
    "benchmark": "benchmark",
    "microbenchmark": "benchmark",
    "baseline": "baseline",
    "repeat": "stability",
    "reproduce": "baseline",
    "scheduler": "scheduler",
    "kv_cache": "kv_cache",
    "kv cache": "kv_cache",
    "source": "source",
    "worktree": "source",
    "profiling": "profiling",
    "kernel": "kernel",
    "nsight": "nsight",
    "gemm": "gemm",
    "correctness": "correctness",
    "deterministic": "deterministic",
    "nondeterminism": "nondeterminism",
    "compatibility": "compatibility",
    "noise": "noise",
    "acceptance": "acceptance",
    "calibration": "calibration",
    "stability": "stability",
    "tolerance": "tolerance",
    "recovery": "recovery",
    "recover": "recovery",
    "timeout": "timeout",
    "timed out": "timeout",
    "duplicate": "recovery",
    "failure": "failure",
    "port": "port",
    "startup": "startup",
    "comparison": "comparison",
    "compare": "comparison",
    "validation": "validation",
    "workload": "workload",
    "experiment-policy": "experiment-policy",
    "input-length": "input-length",
    "input length": "input-length",
    "batching": "batching",
    "batch": "batching",
    "docker": "docker",
    "container": "container",
    "cleanup": "cleanup",
    "retry": "retry",
    "qwen3-8b": "qwen3-8b",
    "rtx 4090": "rtx-4090",
    "rtx-4090": "rtx-4090",
}

# Search-experience tool input keys (all other provenance keys are stripped
# before dispatch to keep strict tool-schema validation satisfied).
TOOL_QUERY_KEYS = ("task_type", "tags", "top_k")


def canonical_query_digest(query):
    """SHA-256 of the canonical query payload (excluding the digest itself)."""
    payload = {key: value for key, value in query.items()
               if key != "query_sha256"}
    text = json.dumps(payload, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def tool_query(query):
    """Return only the search_experience tool-schema keys of a built query."""
    return {key: query[key] for key in TOOL_QUERY_KEYS if key in query}


def build_memory_query(task, top_k=DEFAULT_TOP_K):
    """Build a deterministic retrieval query from public task fields only.

    No file is opened, no oracle is consulted, and no task-specific answer or
    numeric threshold is read. The returned dict carries provenance so the
    audit can prove that retrieval was driven by public metadata.
    """
    if not isinstance(task, dict):
        raise ValueError("task must be a mapping")
    kind = str(task.get("kind") or "unknown")
    task_type = KIND_TO_TASK_TYPE.get(kind)
    if task_type is None:
        task_type = "kind_" + re.sub(r"[^a-z0-9]+", "_", kind.lower()).strip("_")
    statement = str(task.get("statement") or "").lower()
    tags = []
    for keyword, tag in sorted(DOMAIN_KEYWORDS.items()):
        pattern = r"(?<![a-z0-9-])" + re.escape(keyword) + r"(?![a-z0-9-])"
        if re.search(pattern, statement) and tag not in tags:
            tags.append(tag)
    payload = {
        "task_type": task_type,
        "tags": tags,
        "top_k": int(top_k),
        "query_source": QUERY_SOURCE,
    }
    payload["query_sha256"] = canonical_query_digest(payload)
    return payload
