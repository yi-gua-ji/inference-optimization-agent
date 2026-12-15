"""Structured, weighted retrieval over the experience store.

The first version scores field matches with configurable weights (no
embeddings). Weights follow the initial Phase B-5 proposal and stay open for
Phase E ablation experiments.
"""
import json
from dataclasses import dataclass


@dataclass(frozen=True)
class RetrievalWeights:
    task_type: float = 0.30
    model: float = 0.15
    hardware: float = 0.15
    workload: float = 0.20
    tags: float = 0.15
    vllm_version: float = 0.05


def _exact_match(row, query, field):
    return bool(query.get(field)) and row.get(field) == query[field]


def _workload_match(row, query):
    requested = query.get("workload") or {}
    stored = row.get("workload") or {}
    if not isinstance(requested, dict) or not requested:
        return 0.0
    matched = sum(1 for key, value in requested.items()
                  if key in stored and stored[key] == value)
    return matched / len(requested)


def _tag_match(row, query):
    requested = set(query.get("tags") or [])
    if not requested:
        return 0.0
    stored = set(row.get("tags") or [])
    return len(requested & stored) / len(requested)


def score(row, query, weights=None):
    """Return (score, matched_fields) for one experience row."""
    weights = weights or RetrievalWeights()
    matched = {}
    if _exact_match(row, query, "task_type"):
        matched["task_type"] = weights.task_type
    if _exact_match(row, query, "model"):
        matched["model"] = weights.model
    if _exact_match(row, query, "hardware"):
        matched["hardware"] = weights.hardware
    if _exact_match(row, query, "vllm_version"):
        matched["vllm_version"] = weights.vllm_version
    workload = _workload_match(row, query)
    if workload > 0:
        matched["workload"] = round(weights.workload * workload, 6)
    tags = _tag_match(row, query)
    if tags > 0:
        matched["tags"] = round(weights.tags * tags, 6)
    return round(sum(matched.values()), 6), sorted(matched)


def search(store, query, top_k=5, exclude_task_id=None, weights=None):
    """Rank experiences against a structured query.

    Only rows with a positive score are returned; rows from
    exclude_task_id are skipped so a task never retrieves its own
    unfinished records as independent history.
    """
    results = []
    for row in store.all():
        if exclude_task_id and row["task_id"] == exclude_task_id:
            continue
        value, matched = score(row, query, weights)
        if value <= 0:
            continue
        results.append({
            "experience_id": row["experience_id"],
            "score": value,
            "matched_fields": matched,
            "task_type": row["task_type"],
            "hardware": row["hardware"],
            "model": row["model"],
            "workload": row["workload"],
            "lesson": row["lesson"],
            "verification_status": row["verification_status"],
            "verdict": row["verdict"],
            "tags": row["tags"],
            "evidence": [item["path"] for item in row["evidence"]],
        })
    results.sort(key=lambda item: (-item["score"], item["experience_id"]))
    return results[:max(1, int(top_k))]
