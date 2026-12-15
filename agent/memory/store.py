"""Transactional SQLite storage for structured experiences."""
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from agent.memory.schema import SCHEMA, SCHEMA_VERSION, content_hash, validate_record


class ExperienceStore:
    """Creates the schema on first use and writes experiences transactionally."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(str(self.path))
        self.connection.row_factory = sqlite3.Row
        self.connection.executescript(SCHEMA)
        self.connection.commit()

    def close(self):
        self.connection.close()

    def count(self):
        return self.connection.execute("SELECT COUNT(*) FROM experiences").fetchone()[0]

    def save(self, record):
        """Insert one experience; identical content returns the existing row."""
        record = validate_record(record)
        digest = content_hash(record)
        existing = self.connection.execute(
            "SELECT experience_id FROM experiences WHERE content_hash = ?",
            (digest,)).fetchone()
        if existing:
            return {"experience_id": existing["experience_id"], "created": False}
        number = self.count() + 1
        experience_id = f"exp_{number:03d}"
        created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        try:
            self.connection.execute("BEGIN IMMEDIATE")
            self.connection.execute(
                """INSERT INTO experiences (
                       experience_id, content_hash, task_id, attempt_id,
                       experience_type, task_type, hardware, model, vllm_version,
                       workload, symptom, hypothesis, action, patch_hash,
                       test_result, correctness_result, verdict, failure_reason,
                       lesson, verification_status, created_at, schema_version)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (experience_id, digest, record["task_id"], record["attempt_id"],
                 record["experience_type"], record["task_type"], record.get("hardware"),
                 record.get("model"), record.get("vllm_version"),
                 _json_or_none(record.get("workload")), record.get("symptom"),
                 record.get("hypothesis"), record.get("action"), record.get("patch_hash"),
                 record.get("test_result"), record.get("correctness_result"),
                 record.get("verdict"), record.get("failure_reason"),                  record["lesson"],
                 record["verification_status"], created_at, SCHEMA_VERSION))
            self._insert_relations(experience_id, record)
            self.connection.commit()
        except sqlite3.Error:
            self.connection.rollback()
            raise
        return {"experience_id": experience_id, "created": True}

    def _insert_relations(self, experience_id, record):
        self.connection.executemany(
            "INSERT OR IGNORE INTO experience_tags VALUES (?, ?)",
            [(experience_id, tag) for tag in record["tags"]])
        self.connection.executemany(
            "INSERT OR IGNORE INTO experience_metrics VALUES (?, ?, ?, ?, ?)",
            [(experience_id, metric["name"], metric["value"],
              metric.get("unit"), metric.get("source"))
             for metric in record["metrics"]])
        self.connection.executemany(
            "INSERT OR IGNORE INTO experience_evidence VALUES (?, ?, ?, ?)",
            [(experience_id, item["path"], item.get("sha256"),
              int(bool(item.get("exists", True)))) for item in record["evidence"]])

    def get(self, experience_id):
        """Load one experience with tags, metrics and evidence, or None."""
        row = self.connection.execute(
            "SELECT * FROM experiences WHERE experience_id = ?",
            (experience_id,)).fetchone()
        if row is None:
            return None
        return self._with_relations(row)

    def all(self):
        """Every experience with its tags, oldest id first (retrieval input)."""
        rows = self.connection.execute(
            "SELECT * FROM experiences ORDER BY experience_id").fetchall()
        return [self._with_relations(row) for row in rows]

    def _with_relations(self, row):
        record = dict(row)
        record["workload"] = json.loads(record["workload"]) if record["workload"] else None
        record["tags"] = [r["tag"] for r in self.connection.execute(
            "SELECT tag FROM experience_tags WHERE experience_id = ? ORDER BY tag",
            (record["experience_id"],))]
        record["metrics"] = [dict(r) for r in self.connection.execute(
            "SELECT * FROM experience_metrics WHERE experience_id = ?",
            (record["experience_id"],))]
        record["evidence"] = [dict(r) for r in self.connection.execute(
            "SELECT * FROM experience_evidence WHERE experience_id = ?",
            (record["experience_id"],))]
        return record


def _json_or_none(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True) if value is not None else None
