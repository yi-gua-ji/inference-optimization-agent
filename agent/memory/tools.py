"""Registry adapters for saving and retrieving experiences."""
from agent.memory.retrieval import RetrievalWeights, search
from agent.memory.store import ExperienceStore
from agent.memory.schema import SCHEMA_VERSION

SAVE_FIELDS = ("task_id", "attempt_id", "experience_type", "task_type", "hardware",
               "model", "vllm_version", "symptom", "hypothesis", "action",
               "patch_hash", "test_result", "correctness_result", "verdict",
               "failure_reason", "lesson", "verification_status")
SEARCH_FIELDS = ("task_type", "model", "hardware", "vllm_version")


def _store(inputs):
    path = inputs.get("db_path") or str(_default_db())
    return ExperienceStore(path)


def _default_db():
    from ioa.agent_runtime import ROOT
    return ROOT / "data" / "memory" / "experiences.sqlite3"


def _save_experience(inputs, ctx):
    record = {field: inputs[field] for field in SAVE_FIELDS if inputs.get(field) is not None}
    record["workload"] = inputs.get("workload")
    record["tags"] = inputs.get("tags", [])
    record["metrics"] = inputs.get("metrics", [])
    record["evidence"] = inputs.get("evidence", [])
    store = _store(inputs)
    try:
        result = store.save(record)
    finally:
        store.close()
    return {**result, "schema_version": SCHEMA_VERSION,
            "total_experiences": _count(inputs)}


def _count(inputs):
    store = _store(inputs)
    try:
        return store.count()
    finally:
        store.close()


def _search_experience(inputs, ctx):
    query = {field: inputs[field] for field in SEARCH_FIELDS if inputs.get(field) is not None}
    query["workload"] = inputs.get("workload")
    query["tags"] = inputs.get("tags", [])
    weights = None
    if inputs.get("weights"):
        weights = RetrievalWeights(**inputs["weights"])
    store = _store(inputs)
    try:
        results = search(store, query, top_k=inputs.get("top_k", 5),
                         exclude_task_id=inputs.get("exclude_task_id"),
                         weights=weights)
    finally:
        store.close()
    return {"query": query, "results": results, "returned": len(results)}
