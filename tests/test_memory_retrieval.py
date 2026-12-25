import tempfile
import unittest
from pathlib import Path

from agent.memory.retrieval import RetrievalWeights, search
from agent.memory.store import ExperienceStore

from tests.test_memory_store import record


def populate(store):
    store.save(record())                                     # exp_001: calibration task
    store.save(record(task_type="profiling", model=None,
                      lesson="GEMM kernels dominate cumulative time.",
                      tags=["profiling", "gemm", "kernel"]))  # exp_002
    store.save(record(task_type="environment_fault", hardware=None, model=None,
                      lesson="Port conflicts fail instantly.",
                      tags=["port", "failure"]))               # exp_003


class MemoryRetrievalTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = ExperienceStore(Path(self.tmp.name) / "memory.sqlite3")
        self.addCleanup(self.store.close)
        populate(self.store)

    def test_exact_field_and_tag_matches_rank_first(self):
        results = search(self.store, {"task_type": "acceptance_calibration",
                                      "tags": ["throughput"]})
        self.assertEqual(results[0]["experience_id"], "exp_001")
        self.assertIn("task_type", results[0]["matched_fields"])
        self.assertIn("tags", results[0]["matched_fields"])
        self.assertEqual(results[0]["score"], 0.45)

    def test_workload_similarity_is_fractional(self):
        results = search(self.store, {"workload": {"input_tokens": 128,
                                                   "concurrency": 9}})
        self.assertEqual(results[0]["experience_id"], "exp_001")
        self.assertEqual(results[0]["matched_fields"], ["workload"])
        self.assertAlmostEqual(results[0]["score"], 0.1)

    def test_zero_score_rows_are_not_returned(self):
        results = search(self.store, {"task_type": "nonexistent"})
        self.assertEqual(results, [])

    def test_top_k_limits_results(self):
        results = search(self.store, {"tags": ["throughput", "port", "gemm"]},
                         top_k=2)
        self.assertEqual(len(results), 2)

    def test_exclude_task_id_hides_current_task(self):
        results = search(self.store, {"task_type": "acceptance_calibration"},
                         exclude_task_id="task-1")
        self.assertEqual(results, [])

    def test_results_carry_lesson_and_evidence(self):
        results = search(self.store, {"task_type": "profiling"})
        self.assertEqual(results[0]["lesson"], "GEMM kernels dominate cumulative time.")
        self.assertEqual(results[0]["verification_status"], "observed")
        self.assertEqual(results[0]["evidence"], ["a.json"])

    def test_custom_weights_change_the_ranking(self):
        results = search(self.store, {"model": "Qwen3-8B", "tags": ["port"]},
                         weights=RetrievalWeights(model=0.0, tags=1.0))
        self.assertEqual(results[0]["experience_id"], "exp_003")
        results = search(self.store, {"model": "Qwen3-8B", "tags": ["port"]},
                         weights=RetrievalWeights(model=1.0, tags=0.0))
        self.assertEqual(results[0]["experience_id"], "exp_001")


if __name__ == "__main__":
    unittest.main()
