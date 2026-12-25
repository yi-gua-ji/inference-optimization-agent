"""Counter-example tests for the Phase G experiment condition auditor."""
import argparse
import json
import tempfile
import unittest
from pathlib import Path

from experiments.agent import run_c6_flash_eval as driver
from experiments.agent.phase_g_audit import INVALID_CONDITION, audit_run, load_config
from experiments.agent.phase_g_query import build_memory_query


def _write_json(path, payload):
    Path(path).write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _write_trace(task_dir, events):
    (Path(task_dir) / "trace.jsonl").write_text(
        "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in events),
        encoding="utf-8")


def make_clean_run(task_dir, arm):
    """Construct a clean, fully evidenced synthetic run for one factorial arm."""
    config = load_config()
    cfg = config["arms"][arm]
    task_dir = Path(task_dir)
    task_dir.mkdir(parents=True, exist_ok=True)
    policy = config["skills_policy"]
    snapshot = config["snapshot_policy"]
    skills_on = cfg["skills"] == "context"
    memory_on = cfg["memory"] == "on"
    skills_proof = ({"skills_injected": True,
                     "skills_names": policy["skills_names"],
                     "skills_context_sha256": policy["skills_context_sha256"]}
                    if skills_on else None)

    prompt = ["Analyse why p50 TTFT is unstable under concurrency."]
    if skills_on:
        prompt += ["### Skill: benchmark_result_interpretation",
                   "### Skill: correctness_regression",
                   "### Skill: gpu_profiling_analysis",
                   "### Skill: inference_bottleneck_diagnosis",
                   "PHASE_G_SKILLS_INJECTION_PROOF: " +
                   json.dumps(skills_proof, sort_keys=True, ensure_ascii=False)]
    (task_dir / "task.txt").write_text("\n".join(prompt) + "\n", encoding="utf-8")

    events = [{"state": "Task", "event": "started", "mode": "dynamic",
               "task": "Analyse why p50 TTFT is unstable under concurrency."}]
    if skills_on:
        _write_json(task_dir / "skills_injection_proof.json", skills_proof)
        events.append({"state": "Task", "event": "skills_injection_proof",
                       **skills_proof})
    events.append({"state": "Plan", "event": "state_changed",
                   "from_state": "Task", "to_state": "Plan"})

    snapshot_path = str(driver.ROOT / snapshot["snapshot_dir"] /
                        snapshot["snapshot_filename"])
    if memory_on:
        query = build_memory_query({
            "task_id": "T01", "kind": "analysis", "difficulty": "easy",
            "dataset": "dev", "statement": prompt[0],
            "allowed_tools": ["read_experiment"],
        })
        request_payload = {"task_type": query["task_type"],
                           "tags": query["tags"], "top_k": query["top_k"],
                           "db_path": snapshot_path,
                           "exclude_task_id": "r01"}
        hits = [{"experience_id": "exp_007", "title": "TTFT calibration",
                 "score": 0.39}]
        proof = {"experience_ids": ["exp_007"], "context_sha256": "sha256-ctx",
                 "contains_hit_ids": True, "message_count": 2}
        events += [
            {"state": "Plan", "event": "tool_started",
             "tool": "search_experience", "inputs": request_payload},
            {"state": "Plan", "event": "tool_finished",
             "tool": "search_experience", "status": "succeeded",
             "result": "search_experience.json", "duration_seconds": 0.002},
            {"state": "Plan", "event": "decision",
             "decision": "memory_retrieval",
             "rationale": "Retrieved 1 prior experiences",
             "status": "retrieval_succeeded_with_hits",
             "query_sha256": query["query_sha256"],
             "query_source": query["query_source"],
             "db_path": snapshot_path, "hit_ids": ["exp_007"],
             "duration_seconds": 0.002},
            {"state": "Memory", "event": "memory_context_injected", **proof},
        ]
        retrieval_audit = {
            "query": query, "query_source": query["query_source"],
            "query_sha256": query["query_sha256"],
            "db_path": snapshot_path,
            "db_sha256": snapshot["snapshot_sha256"],
            "snapshot_sha256": snapshot["snapshot_sha256"],
            "request_payload": request_payload, "hits": hits,
            "context_injection_proof": proof, "duration_seconds": 0.002,
            "status": "retrieval_succeeded_with_hits",
        }
    else:
        retrieval_audit = {
            "status": "memory_off", "query": None, "query_source": None,
            "query_sha256": None, "db_path": None, "db_sha256": None,
            "snapshot_sha256": None, "request_payload": None, "hits": [],
            "context_injection_proof": None, "duration_seconds": 0.0,
        }
    events.append({"state": "Report", "event": "finished", "status": "finished"})
    _write_json(task_dir / "memory_retrieval_audit.json", retrieval_audit)
    _write_trace(task_dir, events)
    return retrieval_audit


class PhaseGAuditTests(unittest.TestCase):
    def test_memory_off_with_forged_search_experience_is_invalid(self):
        with tempfile.TemporaryDirectory() as tmp:
            make_clean_run(tmp, "base")
            events = [json.loads(line) for line in
                      (Path(tmp) / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
            forged = {"state": "Plan", "event": "tool_started",
                      "tool": "search_experience",
                      "inputs": {"task_type": "acceptance_calibration",
                                 "db_path": "data/memory/experiences.sqlite3"}}
            events.insert(1, forged)
            _write_trace(tmp, events)
            result = audit_run(tmp, "base")
            self.assertFalse(result["valid"])
            self.assertEqual(result["condition"], INVALID_CONDITION)
            self.assertIn(
                "memory_off_forbidden_tool_events: tool_started/search_experience",
                result["violations"])
            self.assertIn("memory_off_experience_db_path_in_trace: data/memory/",
                          result["violations"])

    def test_memory_on_with_skipped_retrieval_is_invalid(self):
        with tempfile.TemporaryDirectory() as tmp:
            make_clean_run(tmp, "memory_only")
            events = [json.loads(line) for line in
                      (Path(tmp) / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
            events = [e for e in events
                      if e.get("event") not in ("tool_started", "tool_finished",
                                                "memory_context_injected")
                      and e.get("decision") != "memory_retrieval"]
            events.insert(1, {"state": "Plan", "event": "decision",
                              "decision": "memory_retrieval_skipped",
                              "rationale": "memory.query has no searchable fields"})
            _write_trace(tmp, events)
            audit_path = Path(tmp) / "memory_retrieval_audit.json"
            audit = json.loads(audit_path.read_text(encoding="utf-8"))
            audit["status"] = "retrieval_skipped"
            _write_json(audit_path, audit)
            result = audit_run(tmp, "memory_only")
            self.assertFalse(result["valid"])
            self.assertEqual(result["condition"], INVALID_CONDITION)
            self.assertIn("memory_on_memory_retrieval_skipped", result["violations"])
            self.assertIn("memory_on_invalid_retrieval_status: retrieval_skipped",
                          result["violations"])
            self.assertIn(
                "memory_on_expected_exactly_one_memory_retrieval_got_0",
                result["violations"])

    def test_skills_on_without_injection_proof_is_invalid(self):
        with tempfile.TemporaryDirectory() as tmp:
            make_clean_run(tmp, "skills_only")
            (Path(tmp) / "skills_injection_proof.json").unlink()
            (Path(tmp) / "task.txt").write_text(
                "Analyse why p50 TTFT is unstable under concurrency.\n",
                encoding="utf-8")
            events = [json.loads(line) for line in
                      (Path(tmp) / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
            events = [e for e in events
                      if e.get("event") != "skills_injection_proof"]
            _write_trace(tmp, events)
            result = audit_run(tmp, "skills_only")
            self.assertFalse(result["valid"])
            self.assertEqual(result["condition"], INVALID_CONDITION)
            self.assertIn(
                "skills_on_expected_one_skills_injection_proof_got_0",
                result["violations"])
            self.assertIn("skills_on_missing_injection_proof_in_prompt",
                          result["violations"])
            self.assertIn("skills_on_skills_injection_proof_file_mismatch",
                          result["violations"])

    def test_clean_four_arm_runs_are_valid(self):
        config = load_config()
        for arm in ("base", "memory_only", "skills_only", "full"):
            with self.subTest(arm=arm), tempfile.TemporaryDirectory() as tmp:
                make_clean_run(tmp, arm)
                result = audit_run(tmp, arm)
                self.assertTrue(result["valid"], result["violations"])
                self.assertEqual(result["condition"], arm)
                self.assertEqual(result["violations"], [])
                # Passing a condition dict must give the identical verdict.
                self.assertEqual(audit_run(tmp, config["arms"][arm])["valid"], True)

    def test_aggregate_excludes_invalid_runs_and_preserves_them(self):
        def entry(run_id, score, invalid=False):
            return {"run_id": run_id, "task_id": run_id.split("/")[1],
                    "arm": "memory_only", "dataset": "dev", "kind": "analysis",
                    "difficulty": "easy", "memory": "on", "skills": "none",
                    "cost": {"llm_calls": 3, "tool_calls": 2},
                    "evaluation": {"evaluation_status": "passed",
                                   "execution_status": "finished",
                                   "score": score},
                    "condition": INVALID_CONDITION if invalid else "memory_only",
                    "experiment_audit": {
                        "valid": not invalid,
                        "violations": ["memory_on_memory_retrieval_skipped"]
                        if invalid else []}}

        args = argparse.Namespace(arm="memory_only", memory="on", skills="none",
                                  llm_config="llm-deepseek-flash.json")
        summary = driver.aggregate(
            [entry("memory_only/T01/r01", 100),
             entry("memory_only/T02/r01", 0, invalid=True)], args)
        self.assertEqual(summary["tasks"], 1)
        self.assertEqual(summary["passed"], 1)
        self.assertEqual(summary["mean_score"], 100.0)
        self.assertEqual(summary["invalid_runs_count"], 1)
        self.assertEqual(summary["invalid_runs"][0]["run_id"],
                         "memory_only/T02/r01")
        self.assertEqual(summary["invalid_runs"][0]["violations"],
                         ["memory_on_memory_retrieval_skipped"])


if __name__ == "__main__":
    unittest.main()
