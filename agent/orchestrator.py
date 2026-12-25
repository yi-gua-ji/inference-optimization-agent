"""Drive one optimization task through the state machine with registry tools.

A plan is a JSON document:
{
  "task": "...",
  "acceptance": {"max_iterations": 3, "min_improvement_pct": 0.0,
                 "max_regression_pct": 1.0, "primary_metric": "output_throughput"},
  "prelude": [{"state": "Plan", "rationale": "..."},
              {"state": "Inspect", "tool": "search_source", "inputs": {...}}],
  "attempts": [[{"state": "Hypothesis", "rationale": "..."},
                {"state": "Benchmark", "tool": "compare_experiments", "inputs": {...} }]],
  "on_accept": [{"state": "Memory", "rationale": "..."}]
}

A step whose state equals the current state only dispatches its tool, so one
state can record several tool calls in a row. After each attempt the
orchestrator evaluates the evidence and either accepts (Memory → Report),
rolls back (Report) or iterates with the next attempt, bounded by the state
machine's iteration limit.
"""
import hashlib
import json
import time
from pathlib import Path

from agent.safety_guard import (ACCEPT, ROLLBACK, BlockedTransition, SafetyGuard)
from agent.state_machine import STATES, TaskStateMachine
from agent.tool_registry import default_registry
from agent.trace import TaskTrace

# Evidence produced for one candidate change only lives for a single attempt;
# global evidence (environment, baseline, profiling) survives every iteration.
ATTEMPT_STATES = ("Hypothesis", "Modify", "Test", "Correctness", "Benchmark",
                  "Evaluate")
GLOBAL_STATES = ("Task", "Plan", "Inspect", "Baseline", "Profile")


class Orchestrator:
    """Executes a plan: prelude steps, then attempts, until a final verdict."""

    def __init__(self, registry, task_dir, guard=None, max_iterations=3, memory=None,
                 executor=None):
        self.registry = registry
        self.task_dir = Path(task_dir)
        self.guard = guard or SafetyGuard()
        self.machine = TaskStateMachine(max_iterations=max_iterations)
        self.trace = None
        self.evidence = {}
        self.evidence_attempts = {}
        self.attempt_index = 0
        self.decisions = []
        self.memory = memory or {}
        self.retrieved_experiences = []
        self.saved_experiences = []
        self._saved_attempts = set()
        if executor is None:
            from agent.execution.local_executor import LocalExecutor
            executor = LocalExecutor(registry)
        self.executor = executor

    def _dispatch(self, name, inputs, state):
        return self.executor.execute(name, inputs, task_dir=self.task_dir,
                                     trace=self.trace, state=state,
                                     attempt=self.attempt_index)

    def bind(self, trace):
        self.trace = trace
        self.machine.trace = trace

    def _decision(self, state, decision, reason, **data):
        self.trace.decision(state, decision, reason, **data)
        self.decisions.append({"state": state, "decision": decision,
                               "reason": reason, **data})

    def _step(self, step):
        if not isinstance(step, dict) or step.get("state") not in STATES:
            raise ValueError(f"Invalid plan step: {step!r}")
        state = step["state"]
        if step.get("rationale"):
            self._decision(state, "step", step["rationale"])
        if state != self.machine.state:
            self.guard.check_transition(self.machine, state, self.evidence)
            self.machine.transition(state)
        tool = step.get("tool")
        if tool:
            result = self._dispatch(tool, step.get("inputs", {}), state)
            self.evidence.setdefault(state, {})[tool] = result
            self.evidence_attempts[(state, tool)] = self.attempt_index

    def _begin_iteration(self, number):
        """Discard all candidate evidence from previous attempts."""
        self.attempt_index = number
        for state in ATTEMPT_STATES:
            self.evidence.pop(state, None)
        self._decision("Evaluate", "begin_iteration",
                       f"Starting attempt {number + 1}: candidate evidence from "
                       f"attempt {number} is discarded and not reused")

    def _evaluate(self):
        if self.machine.can("Evaluate"):
            self.machine.transition("Evaluate")
        verdict = self.guard.evaluate(self.evidence)
        self._decision("Evaluate", verdict["decision"], verdict["reason"],
                       improvement_pct=verdict.get("improvement_pct"))
        self._save_memory(verdict["decision"])
        return verdict

    # Only keys accepted by the search_experience tool schema may be dispatched.
    SEARCH_QUERY_KEYS = ("task_type", "tags", "model", "hardware", "vllm_version",
                         "workload", "top_k", "weights", "exclude_task_id",
                         "db_path")

    def _memory_on(self, key, default=True):
        return bool(self.memory.get("enabled", True)) and bool(self.memory.get(key, default))

    def _retrieve_memory(self):
        """Search prior experiences right before the attempts begin."""
        if not self.memory.get("enabled", True):
            return
        raw_query = dict(self.memory.get("query") or {})
        query = {key: raw_query[key] for key in self.SEARCH_QUERY_KEYS
                 if key in raw_query}
        provenance = {
            "query_source": raw_query.get("query_source") or self.memory.get("query_source"),
            "query_sha256": raw_query.get("query_sha256") or self.memory.get("query_sha256"),
            "db_path": self.memory.get("db_path"),
        }
        if not (query.get("task_type") or query.get("tags") or query.get("model")
                or query.get("workload")):
            # A declared valid public query must never silently skip retrieval.
            if provenance["query_source"] and provenance["query_sha256"]:
                self._decision(self.machine.state, "memory_retrieval_failed",
                               "valid query supplied but contains no searchable fields",
                               **provenance)
                return
            self._decision(self.machine.state, "memory_retrieval_skipped",
                           "memory.query has no searchable fields", **provenance)
            return
        query.setdefault("top_k", self.memory.get("top_k", 5))
        if self.memory.get("db_path") and "db_path" not in query:
            # Retrieval must read the same database that saving writes to.
            query["db_path"] = self.memory["db_path"]
        if self.memory.get("exclude_current_task", True):
            query["exclude_task_id"] = self.memory.get("task_id") or self.task_dir.name
        started = time.monotonic()
        try:
            result = self._dispatch("search_experience", query, self.machine.state)
        except Exception as exc:
            self._decision(self.machine.state, "memory_retrieval_failed",
                           f"{type(exc).__name__}: {exc}", **provenance)
            return
        duration = round(time.monotonic() - started, 3)
        self.evidence.setdefault(self.machine.state, {})["search_experience"] = result
        self.evidence_attempts[(self.machine.state, "search_experience")] = self.attempt_index
        self.retrieved_experiences = result.get("results", [])
        hits = [item.get("experience_id") for item in self.retrieved_experiences
                if item.get("experience_id")]
        status = ("retrieval_succeeded_with_hits" if hits
                  else "retrieval_succeeded_zero_hits")
        self._decision(self.machine.state, "memory_retrieval",
                       f"Retrieved {len(self.retrieved_experiences)} prior experiences",
                       status=status, query_sha256=provenance["query_sha256"],
                       query_source=provenance["query_source"],
                       db_path=provenance["db_path"], hit_ids=hits,
                       duration_seconds=duration)

    def _evidence_snapshot(self):
        """Freeze this attempt's artifacts into an immutable snapshot.

        The live trace keeps growing after the save, so the experience cites
        hashed copies instead of files that would change underneath them.
        """
        snapshot = self.task_dir / "evidence" / f"attempt-{self.attempt_index:02d}"
        snapshot.mkdir(parents=True, exist_ok=True)
        sources = sorted(self.task_dir.glob("*.json"))
        if self.trace is not None and self.trace.path.is_file():
            sources.append(self.trace.path)
        entries = []
        for source in sources:
            frozen = snapshot / (source.name if source.suffix != ".jsonl"
                                 else "trace.snapshot.jsonl")
            frozen.write_bytes(source.read_bytes())
            entries.append({"path": str(frozen.relative_to(self.task_dir)),
                            "sha256": hashlib.sha256(frozen.read_bytes()).hexdigest(),
                            "exists": True})
        return entries

    def _save_memory(self, verdict, failure=None):
        """Record one attempt experience; a memory failure never changes the verdict."""
        if not self.memory.get("enabled", True):
            return
        if not self._memory_on("save"):
            return
        if self.attempt_index in self._saved_attempts:
            return
        cfg = self.memory
        hypothesis = next((entry["reason"] for entry in reversed(self.decisions)
                           if entry["state"] == "Hypothesis" and entry["decision"] == "step"),
                          None)
        tests = self.evidence.get("Test", {}).get("run_tests")
        correctness = self.evidence.get("Correctness", {}).get("run_correctness")
        primary = cfg.get("primary_metric", "output_throughput")
        metrics = []
        row = (self.evidence.get("Benchmark", {}).get("compare_experiments")
               or {}).get("metrics", {}).get(primary)
        if row:
            metrics.append({"name": primary, "value": row["improvement_pct"]["median"],
                            "unit": "pct", "source": "compare_experiments"})
        if verdict == "accept" and correctness and correctness.get("passed"):
            status = "verified"
        elif verdict in ("inconclusive", None):
            status = "insufficient_evidence"
        else:
            status = "observed"
        record = {
            "task_id": cfg.get("task_id") or self.task_dir.name,
            "attempt_id": self.attempt_index,
            "experience_type": "optimization",
            "task_type": cfg.get("task_type") or "optimization_attempt",
            "hardware": cfg.get("hardware"), "model": cfg.get("model"),
            "vllm_version": cfg.get("vllm_version"), "workload": cfg.get("workload"),
            "symptom": cfg.get("symptom"), "hypothesis": hypothesis,
            "action": "tools: " + ", ".join(sorted(
                tool for state in self.evidence for tool in self.evidence[state])),
            "test_result": json.dumps(tests, ensure_ascii=False) if tests else None,
            "correctness_result": (json.dumps(correctness, ensure_ascii=False)
                                   if correctness else None),
            "verdict": verdict or "failed", "failure_reason": failure,
            "lesson": cfg.get("lesson")
            or f"Attempt {self.attempt_index + 1} ended {verdict or 'failed'}; see the task trace.",
            "verification_status": status,
            "tags": cfg.get("tags") or ["optimization"],
            "metrics": metrics,
            "evidence": self._evidence_snapshot(),
        }
        record = {key: value for key, value in record.items() if value is not None}
        if cfg.get("db_path"):
            record["db_path"] = cfg["db_path"]
        try:
            result = self._dispatch("save_experience", record, self.machine.state)
        except Exception as exc:
            self._decision(self.machine.state, "memory_save_failed",
                           f"{type(exc).__name__}: {exc}")
            return
        self.saved_experiences.append(result["experience_id"])
        self._saved_attempts.add(self.attempt_index)
        self._decision(self.machine.state, "memory_saved",
                       f"Experience {result['experience_id']} recorded "
                       f"(created={result['created']}, status={status})")

    def run(self, plan):
        if not isinstance(plan, dict):
            raise ValueError("Plan must be a JSON object")
        for phase in ("prelude", "attempts", "on_accept"):
            steps = plan.get(phase, [])
            if phase == "attempts":
                if not isinstance(steps, list) or any(
                        not isinstance(attempt, list) for attempt in steps):
                    raise ValueError("Plan attempts must be a list of step lists")
                steps = [step for attempt in steps for step in attempt]
            for step in steps:
                if not isinstance(step, dict) or step.get("state") not in STATES:
                    raise ValueError(f"Invalid plan step: {step!r}")
                if not isinstance(step.get("tool", ""), str):
                    raise ValueError(f"Invalid tool reference: {step!r}")
        task = str(plan.get("task", ""))
        self.trace.record("Task", "started", task=task,
                          max_iterations=self.machine.max_iterations)
        status, failure = "inconclusive", None
        verdict = None
        try:
            for step in plan.get("prelude", []):
                self._step(step)
            if self._memory_on("retrieve"):
                self._retrieve_memory()
            attempts = plan.get("attempts", [])
            for index, attempt in enumerate(attempts):
                # max_iterations caps the total number of attempts, including
                # the initial one.
                if index >= self.machine.max_iterations:
                    break
                if index:
                    self._begin_iteration(index)
                for step in attempt:
                    self._step(step)
                verdict = self._evaluate()
                if verdict["decision"] in (ACCEPT, ROLLBACK):
                    break
            if verdict and verdict["decision"] == ACCEPT:
                for step in plan.get("on_accept", []):
                    self._step(step)
                status = "accepted"
            elif verdict and verdict["decision"] == ROLLBACK:
                status = "rolled_back"
        except BlockedTransition as exc:
            status, failure = "blocked", str(exc)
        except Exception as exc:
            status, failure = "failed", f"{type(exc).__name__}: {exc}"
        return self.finalize(task, status, failure)

    def finalize(self, task, status, failure=None, extras=None):
        """Record the final verdict, persist report.json and archive hashes."""
        self._save_memory(status, failure)
        if self.machine.state != "Report":
            self.machine.transition("Report")
        summary = {"status": status, "failure": failure,
                   "iterations": self.machine.iteration,
                   "attempts_run": self.attempt_index + 1,
                   "decisions": self.decisions,
                   "evidence": {state: sorted(tools)
                                for state, tools in self.evidence.items()},
                   "evidence_attempts": {f"{state}/{tool}": number
                                         for (state, tool), number
                                         in sorted(self.evidence_attempts.items())},
                   "memory": {"retrieved": len(self.retrieved_experiences),
                              "saved": self.saved_experiences}}
        if extras:
            summary.update(extras)
        self.trace.record("Report", "finished", status=status, failure=failure,
                          iterations=self.machine.iteration)
        path = self.task_dir / "report.json"
        path.write_text(json.dumps({"task": task, **summary}, indent=2,
                                   ensure_ascii=False) + "\n", encoding="utf-8")
        archive = self.task_dir / "archive.sha256"
        archive.write_text("".join(
            f"{hashlib.sha256(target.read_bytes()).hexdigest()}  {target.name}\n"
            for target in (self.trace.path, path) if target.is_file()),
            encoding="utf-8")
        return {"task": task, **summary}

def main():
    import argparse
    from uuid import uuid4

    from agent.safety_guard import AcceptancePolicy
    from ioa.agent_runtime import ROOT

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "agent-runs")
    parser.add_argument("--task-id")
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8-sig"))
    acceptance = plan.get("acceptance", {})
    policy = AcceptancePolicy(**{
        key: acceptance[key] for key in
        ("primary_metric", "min_improvement_pct", "max_regression_pct",
         "regression_tolerances", "strict")
        if key in acceptance})
    folder = args.output.resolve() / (args.task_id or uuid4().hex)
    folder.mkdir(parents=True)
    print(folder, flush=True)
    trace = TaskTrace(folder)
    registry = default_registry()
    executor = None
    execution_cfg = plan.get("execution") or {}
    if execution_cfg.get("remote"):
        from agent.execution.ssh_executor import SshExecutor
        executor = SshExecutor(registry, host=execution_cfg["host"],
                               root=execution_cfg["root"],
                               timeout_seconds=execution_cfg.get("timeout_seconds"))
    orchestrator = Orchestrator(registry, folder, SafetyGuard(policy),
                                max_iterations=acceptance.get("max_iterations", 3),
                                memory=plan.get("memory"), executor=executor)
    orchestrator.bind(trace)
    report = orchestrator.run(plan)
    print(json.dumps(report, ensure_ascii=False))
    return 0 if report["status"] == "accepted" else 1


if __name__ == "__main__":
    import sys
    raise SystemExit(main())
