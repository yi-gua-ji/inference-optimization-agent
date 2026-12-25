import tempfile
import unittest
from pathlib import Path

from agent.memory.importer import SEED_EXPERIENCES, import_experiences
from agent.memory.store import ExperienceStore


class MemoryImporterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db = Path(self.tmp.name) / "memory.sqlite3"

    def test_seed_experiences_are_well_formed(self):
        self.assertEqual(len(SEED_EXPERIENCES), 12)
        for seed in SEED_EXPERIENCES:
            self.assertTrue(seed["lesson"].strip())
            self.assertIn(seed["experience_type"],
                          ("performance", "optimization", "environment", "correctness"))
            self.assertTrue(seed["evidence"], "every seed must cite evidence")

    def test_import_creates_twelve_observations(self):
        summary = import_experiences(db_path=self.db)
        self.assertEqual(summary["imported"], 12)
        store = ExperienceStore(self.db)
        rows = store.all()
        self.assertTrue(all(row["verification_status"] == "observed" for row in rows))
        self.assertFalse(any(row["verification_status"] == "verified" for row in rows))
        first = store.get("exp_001")
        self.assertTrue(first["evidence"])
        self.assertTrue(all(item["sha256"] for item in first["evidence"]))
        store.close()

    def test_repeated_import_adds_nothing(self):
        import_experiences(db_path=self.db)
        again = import_experiences(db_path=self.db)
        self.assertEqual(again["imported"], 0)
        self.assertEqual(again["skipped"], 12)
        store = ExperienceStore(self.db)
        self.assertEqual(store.count(), 12)
        store.close()

    def test_missing_evidence_is_recorded_not_silent(self):
        entry = {"path": "no/such/file.json"}
        from agent.memory.importer import _hash_file
        hashed = _hash_file(entry["path"], Path(self.tmp.name))
        self.assertFalse(hashed["exists"])
        self.assertIsNone(hashed["sha256"])


if __name__ == "__main__":
    unittest.main()
