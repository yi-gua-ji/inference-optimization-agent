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
import json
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

    def __init__(self, registry, task_dir, guard=None, max_iterations=3):
        self.registry = registry
        self.task_dir = Path(task_dir)
        self.guard = guard or SafetyGuard()
        self.machine = TaskStateMachine(max_iterations=max_iterations)
        self.trace = None
        self.evidence = {}
        self.evidence_attempts = {}
        self.attempt_index = 0
        self.decisions = []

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
            result = self.registry.dispatch(tool, step.get("inputs", {}),
                                            task_dir=self.task_dir, trace=self.trace,
                                            state=state)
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
        return verdict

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
            attempts = plan.get("attempts", [])
            for index, attempt in enumerate(attempts):
                if index and self.machine.iteration >= self.machine.max_iterations:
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
                                         in sorted(self.evidence_attempts.items())}}
        self.trace.record("Report", "finished", status=status, failure=failure,
                          iterations=self.machine.iteration)
        path = self.task_dir / "report.json"
        path.write_text(json.dumps({"task": task, **summary}, indent=2,
                                   ensure_ascii=False) + "\n", encoding="utf-8")
        return {"task": task, **summary}


def main():
    import argparse
    from uuid import uuid4

    from agent.safety_guard import AcceptancePolicy
    from agent_runtime import ROOT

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
    orchestrator = Orchestrator(default_registry(), folder, SafetyGuard(policy),
                                max_iterations=acceptance.get("max_iterations", 3))
    orchestrator.bind(trace)
    report = orchestrator.run(plan)
    print(json.dumps(report, ensure_ascii=False))
    return 0 if report["status"] == "accepted" else 1


if __name__ == "__main__":
    import sys
    raise SystemExit(main())
