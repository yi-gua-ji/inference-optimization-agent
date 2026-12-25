"""Counter-example tests for Phase G-01 Memory retrieval and baseline isolation."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent.budget import Budget
from agent.controller import AgentController
from agent.llm.mock_client import MockClient
from agent.tool_registry import default_registry
from agent.trace import TaskTrace
from experiments.agent import run_c6_flash_eval as driver
from experiments.agent.phase_g_query import (  # noqa: E402
    QUERY_SOURCE, build_memory_query, canonical_query_digest, tool_query,
)


def public_tasks():
    return json.loads(driver.TASKS_PATH.read_text(encoding="utf-8-sig"))["tasks"]


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_controller(task_dir, task_text, memory_cfg, allowed_tools, script=None):
    """Run one offline controller against the real registry and DB."""
    registry = default_registry()
    llm = MockClient(script=script or [{"action": "finish", "summary": "done"}])
    folder = Path(task_dir)
    folder.mkdir(parents=True, exist_ok=True)
    trace = TaskTrace(folder)
    controller = AgentController(registry, folder, llm, task_text,
                                 allowed_tools=allowed_tools,
                                 memory=memory_cfg, budget=Budget())
    controller.orchestrator.bind(trace)
    report = controller.run()
    events = [json.loads(line) for line in
              (folder / "trace.jsonl").read_text(encoding="utf-8").splitlines()
              if line.strip()]
    return report, events, llm


class PhaseGMemoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.snapshot = driver.create_memory_snapshot()
        cls.tasks = public_tasks()

    def test_a_memory_on_dispatches_search_and_hits_enter_llm_context(self):
        task = next(t for t in self.tasks if t["task_id"] == "T01")
        query = build_memory_query(task)
        memory_cfg = {
            "enabled": True, "retrieve": True, "save": False, "top_k": 5,
            "query": query, "query_source": QUERY_SOURCE,
            "query_sha256": query["query_sha256"],
            "db_path": self.snapshot["db_path"],
        }
        allowed = ["read_experiment", "list_runs"]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "memory_on"
            report, events, llm = run_controller(
                folder, task["statement"], memory_cfg, allowed)
            self.assertEqual(report["status"], "finished")
            started = [e for e in events if e.get("event") == "tool_started"
                       and e.get("tool") == "search_experience"]
            self.assertEqual(len(started), 1, "real search_experience dispatch")
            self.assertEqual(started[0]["inputs"].get("db_path"),
                             self.snapshot["db_path"])
            self.assertEqual(started[0]["inputs"].get("task_type"),
                             query["task_type"])
            decisions = [e for e in events if e.get("event") == "decision"
                         and e.get("decision") == "memory_retrieval"]
            self.assertEqual(len(decisions), 1)
            self.assertEqual(decisions[0]["query_sha256"], query["query_sha256"])
            self.assertEqual(decisions[0]["status"],
                             "retrieval_succeeded_with_hits")
            injected = [e for e in events
                        if e.get("event") == "memory_context_injected"]
            self.assertEqual(len(injected), 1)
            self.assertTrue(injected[0]["contains_hit_ids"])
            self.assertTrue(injected[0]["experience_ids"])
            serialized = json.dumps(llm.calls[0]["messages"],
                                    ensure_ascii=False, default=str,
                                    sort_keys=True)
            self.assertEqual(
                injected[0]["context_sha256"],
                hashlib.sha256(serialized.encode("utf-8")).hexdigest())
            for exp_id in injected[0]["experience_ids"]:
                self.assertIn(exp_id, serialized)
            audit = driver.build_memory_retrieval_audit(
                folder, memory_cfg, self.snapshot)
            self.assertEqual(audit["status"], "retrieval_succeeded_with_hits")
            self.assertTrue(audit["hits"])
            self.assertEqual(audit["request_payload"], started[0]["inputs"])
            self.assertTrue(audit["context_injection_proof"]["contains_hit_ids"])

    def test_b_memory_off_excludes_tools_and_never_reads_experience_db(self):
        task = next(t for t in self.tasks if t["task_id"] == "T01")
        memory_cfg = driver.make_memory_cfg(False, task, "base/T01/r01",
                                            self.snapshot)
        self.assertFalse(memory_cfg["enabled"])
        self.assertFalse(memory_cfg["retrieve"])
        self.assertFalse(memory_cfg["save"])
        allowed = [t for t in task["allowed_tools"]
                   if t not in ("search_experience", "save_experience")]
        self.assertNotIn("search_experience", allowed)
        self.assertNotIn("save_experience", allowed)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "memory_off"
            with patch("sqlite3.connect",
                       side_effect=AssertionError("experience DB was read")):
                report, events, _ = run_controller(
                    folder, task["statement"], memory_cfg, allowed)
            self.assertEqual(report["status"], "finished")
            self.assertEqual(report["memory"]["retrieved"], 0)
            self.assertFalse([e for e in events
                              if e.get("event") == "decision"
                              and "memory_retrieval" in str(e.get("decision"))])
            self.assertFalse([e for e in events
                              if e.get("tool") in ("search_experience",
                                                   "save_experience")])
            self.assertFalse([e for e in events
                              if e.get("event") == "memory_context_injected"])
            self.assertNotIn("experiences.sqlite3",
                             (folder / "trace.jsonl").read_text(encoding="utf-8"))
            audit = driver.build_memory_retrieval_audit(
                folder, memory_cfg, self.snapshot)
            self.assertEqual(audit["status"], "memory_off")

    def test_c_query_builder_does_not_read_oracle_file(self):
        opened = []
        real_open = open
        real_read_text = Path.read_text
        real_read_bytes = Path.read_bytes

        def guarded_open(file, *args, **kwargs):
            name = str(file)
            opened.append(name)
            if "oracle" in name.lower():
                raise AssertionError("oracle file opened: " + name)
            return real_open(file, *args, **kwargs)

        def guarded_read_text(self, *args, **kwargs):
            name = str(self)
            opened.append(name)
            if "oracle" in name.lower():
                raise AssertionError("oracle file read: " + name)
            return real_read_text(self, *args, **kwargs)

        def guarded_read_bytes(self, *args, **kwargs):
            name = str(self)
            opened.append(name)
            if "oracle" in name.lower():
                raise AssertionError("oracle file read: " + name)
            return real_read_bytes(self, *args, **kwargs)

        with patch("builtins.open", side_effect=guarded_open), \
                patch.object(Path, "read_text", guarded_read_text), \
                patch.object(Path, "read_bytes", guarded_read_bytes):
            for task in self.tasks:
                query = build_memory_query(task)
                self.assertEqual(query["query_source"], QUERY_SOURCE)
                self.assertEqual(query["query_sha256"],
                                 canonical_query_digest(query))
                self.assertEqual(set(tool_query(query)),
                                 {"task_type", "tags", "top_k"})
                self.assertNotIn("99.28", json.dumps(query))
        self.assertEqual(opened, [], "query builder must perform zero file IO")

    def test_d_memory_retrieval_skipped_impossible_for_memory_on(self):
        skipped = []
        for task in self.tasks:
            query = build_memory_query(task)
            self.assertTrue(query.get("task_type") or query.get("tags"),
                            f"public query for {task['task_id']} must be searchable")
            memory_cfg = {"enabled": True, "retrieve": True, "save": False,
                          "query": query, "query_source": QUERY_SOURCE,
                          "query_sha256": query["query_sha256"],
                          "db_path": self.snapshot["db_path"]}
            with tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp) / task["task_id"]
                _, events, _ = run_controller(folder, task["statement"],
                                              memory_cfg, ["read_experiment"])
                decisions = [e for e in events
                             if e.get("event") == "decision"
                             and str(e.get("decision", "")).startswith(
                                 "memory_retrieval")]
                self.assertEqual(len(decisions), 1)
                self.assertEqual(decisions[0]["decision"], "memory_retrieval")
                self.assertIn(decisions[0]["status"],
                              ("retrieval_succeeded_with_hits",
                               "retrieval_succeeded_zero_hits"))
                skipped.extend(e for e in decisions
                               if e["decision"] == "memory_retrieval_skipped")
        self.assertEqual(skipped, [])
        # A declared valid query with no searchable fields must fail loudly,
        # never silently skip retrieval.
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "invalid_query"
            _, events, _ = run_controller(
                folder, "any", {"enabled": True, "retrieve": True, "save": False,
                                "db_path": self.snapshot["db_path"],
                                "query": {"query_source": QUERY_SOURCE,
                                          "query_sha256": "abc"}},
                ["read_experiment"])
            decisions = [e.get("decision") for e in events
                         if e.get("event") == "decision"
                         and "memory_retrieval" in str(e.get("decision"))]
            self.assertEqual(decisions, ["memory_retrieval_failed"])

    def test_e_snapshot_read_only_and_unchanged_after_runs(self):
        path = Path(self.snapshot["db_path"])
        self.assertTrue(path.is_file())
        self.assertEqual(path.stat().st_mode & 0o222, 0, "snapshot must be read-only")
        self.assertEqual(sha256_file(path), self.snapshot["snapshot_sha256"])
        live_sha = sha256_file(driver.LIVE_DB)
        task = next(t for t in self.tasks if t["task_id"] == "T07")
        query = build_memory_query(task)
        memory_cfg = {"enabled": True, "retrieve": True, "save": False,
                      "query": query, "db_path": self.snapshot["db_path"],
                      "query_source": QUERY_SOURCE,
                      "query_sha256": query["query_sha256"]}
        with tempfile.TemporaryDirectory() as tmp:
            run_controller(Path(tmp) / "run", task["statement"], memory_cfg,
                           ["read_experiment"])
        self.assertEqual(sha256_file(path), self.snapshot["snapshot_sha256"])
        self.assertEqual(path.stat().st_mode & 0o222, 0)
        self.assertEqual(sha256_file(driver.LIVE_DB), live_sha)
        self.assertEqual(sha256_file(driver.LIVE_DB),
                         self.snapshot["snapshot_sha256"])

    def test_f_arm_condition_mismatch_rejected_and_no_t07_answer_hint(self):
        for arm, cfg in driver.ARM_CONFIGS.items():
            resolved = driver.resolve_arm(arm, None, None)
            self.assertEqual(resolved["memory"], cfg["memory"])
            self.assertEqual(resolved["skills"], cfg["skills"])
            bad = "on" if cfg["memory"] == "off" else "off"
            with self.assertRaises(SystemExit):
                driver.resolve_arm(arm, bad, None)
        self.assertNotIn("99.28", driver.STRUCTURED_HINT)
        self.assertNotIn("T07", driver.STRUCTURED_HINT)
        self.assertIn("experiments/", driver.STRUCTURED_HINT)


if __name__ == "__main__":
    unittest.main()
