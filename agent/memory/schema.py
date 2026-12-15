"""SQLite schema and record contracts for the experience memory.

The first version stores structured experiences only (no embeddings, no vector
search). Records are deduplicated by a content hash so re-running an importer
or saving the same observation twice never duplicates rows.
"""
import hashlib
import json

SCHEMA_VERSION = 1

EXPERIENCE_TYPES = ("performance", "optimization", "environment", "correctness")
VERIFICATION_STATUSES = ("verified", "observed", "insufficient_evidence")

SCHEMA = """
CREATE TABLE IF NOT EXISTS experiences (
    experience_id       TEXT PRIMARY KEY,
    content_hash        TEXT NOT NULL UNIQUE,
    task_id             TEXT NOT NULL,
    attempt_id          INTEGER NOT NULL DEFAULT 0,
    experience_type     TEXT NOT NULL,
    task_type           TEXT NOT NULL,
    hardware            TEXT,
    model               TEXT,
    vllm_version        TEXT,
    workload            TEXT,
    symptom             TEXT,
    hypothesis          TEXT,
    action              TEXT,
    patch_hash          TEXT,
    test_result         TEXT,
    correctness_result  TEXT,
    verdict             TEXT,
    failure_reason      TEXT,
    lesson              TEXT NOT NULL,
    verification_status TEXT NOT NULL DEFAULT 'observed',
    created_at          TEXT NOT NULL,
    schema_version      INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_experiences_task ON experiences(task_id);
CREATE INDEX IF NOT EXISTS idx_experiences_type ON experiences(task_type);

CREATE TABLE IF NOT EXISTS experience_metrics (
    experience_id TEXT NOT NULL REFERENCES experiences(experience_id),
    name          TEXT NOT NULL,
    value         REAL NOT NULL,
    unit          TEXT,
    source        TEXT,
    PRIMARY KEY (experience_id, name, source)
);

CREATE TABLE IF NOT EXISTS experience_evidence (
    experience_id TEXT NOT NULL REFERENCES experiences(experience_id),
    path          TEXT NOT NULL,
    sha256        TEXT,
    present       INTEGER NOT NULL DEFAULT 1,
    PRIMARY KEY (experience_id, path)
);

CREATE TABLE IF NOT EXISTS experience_tags (
    experience_id TEXT NOT NULL REFERENCES experiences(experience_id),
    tag           TEXT NOT NULL,
    PRIMARY KEY (experience_id, tag)
);
"""

TEXT_FIELDS = ("task_id", "task_type", "hardware", "model", "vllm_version", "symptom",
               "hypothesis", "action", "patch_hash", "test_result", "correctness_result",
               "verdict", "failure_reason", "lesson", "experience_type",
               "verification_status")
OPTIONAL_JSON_FIELDS = ("workload",)


def content_hash(record):
    """Stable hash of everything except the assigned id and timestamp."""
    payload = {key: value for key, value in sorted(record.items())
               if key not in ("experience_id", "created_at")}
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def validate_record(record):
    """Validate one experience record and return a normalized copy."""
    if not isinstance(record, dict):
        raise ValueError("Experience record must be a mapping")
    normalized = dict(record)
    for key in ("task_id", "task_type", "lesson"):
        value = normalized.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Experience field {key!r} must be a nonempty string")
    for key in TEXT_FIELDS:
        value = normalized.get(key)
        if value is not None and not isinstance(value, str):
            raise ValueError(f"Experience field {key!r} must be a string")
    if normalized.get("experience_type") not in EXPERIENCE_TYPES:
        raise ValueError(f"experience_type must be one of {EXPERIENCE_TYPES}")
    status = normalized.setdefault("verification_status", "observed")
    if status not in VERIFICATION_STATUSES:
        raise ValueError(f"verification_status must be one of {VERIFICATION_STATUSES}")
    attempt_id = normalized.setdefault("attempt_id", 0)
    if type(attempt_id) is not int or attempt_id < 0:
        raise ValueError("attempt_id must be a non-negative integer")
    workload = normalized.get("workload")
    if workload is not None and not isinstance(workload, dict):
        raise ValueError("workload must be a mapping")
    tags = normalized.setdefault("tags", [])
    if (not isinstance(tags, list) or any(not isinstance(tag, str) for tag in tags)):
        raise ValueError("tags must be a list of strings")
    metrics = normalized.setdefault("metrics", [])
    for metric in metrics:
        if (not isinstance(metric, dict) or not isinstance(metric.get("name"), str)
                or type(metric.get("value")) not in (int, float)):
            raise ValueError("metrics entries need a string name and numeric value")
    evidence = normalized.setdefault("evidence", [])
    for item in evidence:
        if not isinstance(item, dict) or not isinstance(item.get("path"), str):
            raise ValueError("evidence entries need a string path")
    return normalized
