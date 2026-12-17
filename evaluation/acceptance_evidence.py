"""Commit C4-02.5: acceptance evidence builders. Every level record carries
the candidate identity, the attempt and an execution status, so the engine
can distinguish executed failures from missing/invalid evidence. Also
provides deep sanitization for report serialization (allow_nan=False)."""
import math


def level_record(manifest, level, payload, *, execution_status="succeeded",
                 workload_sha256=None):
    record = {"candidate_identity_sha256": manifest.identity_sha256(),
              "attempt": manifest.attempt, "level": level,
              "execution_status": execution_status}
    if workload_sha256:
        record["workload_sha256"] = workload_sha256
    record.update(payload)
    return record


def sanitize(value):
    """Replace non-finite floats with None so reports survive
    json.dumps(allow_nan=False)."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: sanitize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize(item) for item in value]
    return value
