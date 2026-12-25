import sqlite3
import tempfile
import unittest
from pathlib import Path

from agent.memory.store import ExperienceStore


def record(**over):
    base = dict(task_id="task-1", attempt_id=0, experience_type="performance",
                task_type="acceptance_calibration", hardware="RTX 4090",
                model="Qwen3-8B", vllm_version="0.10.2",
                workload={"input_tokens": 128, "concurrency": 2},
                symptom="s", hypothesis="h", action="a", verdict="observed",
                lesson="Same-config reruns are stable.",
                tags=["throughput", "stability"],
                metrics=[{"name": "noise", "value": 0.31, "unit": "pct"}],
                evidence=[{"path": "a.json", "sha256": "aa"}])
    base.update(over)
    return base


class MemoryStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db = Path(self.tmp.name) / "memory.sqlite3"

    def test_save_get_roundtrip(self):
        store = ExperienceStore(self.db)
        result = store.save(record())
        self.assertTrue(result["created"])
        loaded = store.get(result["experience_id"])
        self.assertEqual(loaded["task_id"], "task-1")
        self.assertEqual(loaded["workload"], {"input_tokens": 128, "concurrency": 2})
        self.assertEqual(loaded["tags"], ["stability", "throughput"])
        self.assertEqual(loaded["metrics"][0]["name"], "noise")
        self.assertEqual(loaded["evidence"][0]["path"], "a.json")
        self.assertEqual(loaded["verification_status"], "observed")
        store.close()

    def test_identical_content_is_deduplicated(self):
        store = ExperienceStore(self.db)
        first = store.save(record())
        second = store.save(record())
        self.assertTrue(first["created"])
        self.assertFalse(second["created"])
        self.assertEqual(first["experience_id"], second["experience_id"])
        self.assertEqual(store.count(), 1)
        store.close()

    def test_different_attempts_are_separate_rows(self):
        store = ExperienceStore(self.db)
        store.save(record())
        store.save(record(attempt_id=1, lesson="Second attempt lesson."))
        self.assertEqual(store.count(), 2)
        store.close()

    def test_failed_write_rolls_back(self):
        store = ExperienceStore(self.db)
        self.addCleanup(store.close)
        store.save(record())

        class BrokenStore(ExperienceStore):
            def _insert_relations(self, experience_id, record):
                raise sqlite3.OperationalError("boom")

        broken = BrokenStore(self.db)
        self.addCleanup(broken.close)
        with self.assertRaises(sqlite3.OperationalError):
            broken.save(record(lesson="Will not be committed."))
        self.assertEqual(store.count(), 1)

    def test_records_survive_reopening(self):
        store = ExperienceStore(self.db)
        saved = store.save(record())
        store.close()
        reopened = ExperienceStore(self.db)
        self.assertIsNotNone(reopened.get(saved["experience_id"]))
        self.assertEqual(reopened.count(), 1)
        reopened.close()

    def test_invalid_records_are_rejected(self):
        store = ExperienceStore(self.db)
        with self.assertRaises(ValueError):
            store.save(record(lesson="  "))
        with self.assertRaises(ValueError):
            store.save(record(experience_type="gossip"))
        with self.assertRaises(ValueError):
            store.save(record(attempt_id=True))
        with self.assertRaises(ValueError):
            store.save(record(workload=[1, 2]))
        self.assertEqual(store.count(), 0)
        store.close()


if __name__ == "__main__":
    unittest.main()
