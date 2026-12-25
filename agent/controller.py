"""Dynamic agent mode: the LLM proposes one structured decision at a time.

The controller owns the loop; the Orchestrator owns the state machine, the
guards, evidence handling, memory and final reporting. Every model output is
validated against the decision protocol; invalid proposals are fed back as
observations so the model can correct itself, until the invalid budget is
spent. Transport-level LLM failures are retried a bounded number of times
with a pause between attempts.
"""
import json
import time
from pathlib import Path

from agent.budget import Budget, BudgetExhausted
from agent.context_builder import ContextBuilder
from agent.decision_schema import DECISION_SCHEMA, DecisionError, validate_decision
from agent.llm.base import LLMError, LLMResponseError, parse_structured
from agent.orchestrator import Orchestrator

TRANSPORT_RETRY_LIMIT = 2
TRANSPORT_RETRY_PAUSE = 5


class AgentController:
    def __init__(self, registry, task_dir, llm, task_text, *, allowed_tools=None,
                 guard=None, max_iterations=3, memory=None, executor=None,
                 budget=None, invalid_limit=2, context_builder=None,
                 usage=None, model_requested=None):
        self.registry = registry
        self.orchestrator = Orchestrator(registry, task_dir, guard=guard,
                                         max_iterations=max_iterations,
                                         memory=memory, executor=executor)
        self.llm = llm
        self.task_text = task_text
        self.allowed_tools = (list(allowed_tools) if allowed_tools is not None
                              else sorted(registry.names()) if hasattr(registry, "names")
                              else None)
        self.budget = budget or Budget()
        self.invalid_limit = invalid_limit
        self.context_builder = context_builder or ContextBuilder()
        self.usage = usage
        self.model_requested = model_requested
        self.model_actual = None
        self.final_summary = None
        self.final_structured = None
        self.history = []
        self.status = None
        self.failure = None
        self._transport_failures = 0
        self._memory_context_injected = False

    def run(self):
        orch = self.orchestrator
        orch.trace.record("Task", "started", mode="dynamic", task=self.task_text,
                          budget=self.budget.to_dict())
        orch._step({"state": "Plan"})
        if orch._memory_on("retrieve"):
            orch._retrieve_memory()
        consecutive_invalid = 0
        try:
            while True:
                self.budget.check_global()
                messages = self.context_builder.build(
                    self.task_text, orch, self.allowed_tools, self.budget,
                    history=self.history, registry=self.registry)
                self._record_memory_context(messages)
                orch.trace.record("Decision", "llm_request",
                                  llm_calls=self.budget.llm_calls + 1,
                                  agent_state=orch.machine.state)
                try:
                    response = self.llm.generate(messages,
                                                 response_schema=DECISION_SCHEMA)
                except LLMResponseError as exc:
                    consecutive_invalid = self._reject(str(exc), consecutive_invalid)
                    if consecutive_invalid is None:
                        break
                    continue
                except LLMError as exc:
                    # Transport failures are transient; a bounded outer retry
                    # rides out provider hiccups beyond the client's own.
                    self._transport_failures += 1
                    orch.trace.record("Decision", "transport_retry",
                                      failures=self._transport_failures,
                                      failure=str(exc))
                    if self._transport_failures > TRANSPORT_RETRY_LIMIT:
                        raise
                    time.sleep(TRANSPORT_RETRY_PAUSE)
                    continue
                self._transport_failures = 0
                self.budget.note_llm(response.input_tokens,
                                     response.output_tokens)
                self.model_actual = response.model
                orch.trace.record("Decision", "llm_response", model=response.model,
                                  text=response.text[:800],
                                  output_tokens=response.output_tokens)
                try:
                    payload = parse_structured(response.text, ["action"])
                    decision = validate_decision(payload)
                except (LLMResponseError, DecisionError) as exc:
                    consecutive_invalid = self._reject(str(exc), consecutive_invalid)
                    if consecutive_invalid is None:
                        break
                    continue
                consecutive_invalid = 0
                orch.trace.record("Decision", "decision_validated",
                                  action=decision["action"],
                                  tool=decision.get("tool"),
                                  decision_state=decision.get("state"))
                try:
                    observation = self._apply(decision)
                except DecisionError as exc:
                    consecutive_invalid = self._reject(str(exc), consecutive_invalid)
                    if consecutive_invalid is None:
                        break
                    continue
                self.history.append({"decision": decision,
                                     "observation": observation})
                if self.status is not None:
                    break
        except BudgetExhausted as exc:
            self.status, self.failure = "budget_exhausted", str(exc)
            orch.trace.record("Decision", "budget_exhausted", limit=exc.limit,
                              budget=self.budget.to_dict())
        except Exception as exc:
            self.status, self.failure = "failed", f"{type(exc).__name__}: {exc}"
        extras = {"final_summary": self.final_summary,
                  "structured_result": self.final_structured,
                  "model_requested": self.model_requested,
                  "model_actual": self.model_actual,
                  "budget_usage": self.budget.to_dict(),
                  "llm_usage": (self.usage.to_dict() if self.usage else None)}
        return orch.finalize(self.task_text, self.status or "failed", self.failure,
                             extras={key: value for key, value in extras.items()
                                     if value is not None})

    def _record_memory_context(self, messages):
        """Emit one auditable proof that retrieved hits entered the LLM context."""
        orch = self.orchestrator
        if self._memory_context_injected or not orch.retrieved_experiences:
            return
        proof = self.context_builder.memory_context_proof(
            messages, orch.retrieved_experiences)
        orch.trace.record("Memory", "memory_context_injected", **proof)
        self._memory_context_injected = True

    def _reject(self, reason, consecutive_invalid):
        """Record a rejected decision; returns None when the limit is spent."""
        orch = self.orchestrator
        self.budget.note_invalid()
        orch.trace.record("Decision", "decision_rejected", failure=reason)
        orch._decision(orch.machine.state, "decision_rejected", reason)
        self.history.append({"decision": None, "observation": f"rejected: {reason}"})
        consecutive_invalid += 1
        if consecutive_invalid > self.invalid_limit:
            self.status, self.failure = "invalid_decisions", reason
            return None
        return consecutive_invalid

    def _apply(self, decision):
        orch = self.orchestrator
        action = decision["action"]
        if action == "call_tool":
            name = decision["tool"]
            if self.allowed_tools is not None and name not in self.allowed_tools:
                raise DecisionError(f"tool {name!r} is not allowed for this task")
            # Pre-charge the action budget before execution so failed or
            # retried calls cannot bypass the limit.
            if not self.budget.reserve_tool(
                    name, plan=decision.get("inputs") or {}):
                orch.trace.record("Decision", "budget_denied", tool=name,
                                  budget=self.budget.to_dict())
                return (f"rejected: tool budget exhausted for {name!r}; work with "
                        "the recorded evidence and finish instead")
            step = {"state": decision.get("state") or orch.machine.state,
                    "tool": name, "inputs": decision["inputs"],
                    "rationale": decision.get("rationale")}
            try:
                orch._step(step)
            except Exception as exc:
                # Tool failures and guard rejections are observations the model
                # must react to, not fatal errors.
                return f"rejected: {type(exc).__name__}: {exc}"
            state = step["state"]
            return compact_result(orch.evidence.get(state, {}).get(name))
        if action == "transition":
            state = decision["state"]
            try:
                orch.guard.check_transition(orch.machine, state, orch.evidence)
                orch.machine.transition(state)
            except Exception as exc:
                # Illegal transitions are observations the model must react
                # to, not fatal errors.
                return f"rejected: {type(exc).__name__}: {exc}"
            return f"state is now {state}"
        if action == "propose_hypothesis":
            try:
                if orch.machine.state != "Hypothesis" and orch.machine.can("Hypothesis"):
                    orch.machine.transition("Hypothesis")
            except Exception as exc:
                return f"rejected: {type(exc).__name__}: {exc}"
            orch._decision(orch.machine.state, "step", decision["hypothesis"])
            return "hypothesis recorded"
        if action == "request_evaluation":
            verdict = orch._evaluate()
            if verdict["decision"] == "accept":
                self.status = "accepted"
                if orch.machine.can("Memory"):
                    orch.machine.transition("Memory")
            elif verdict["decision"] == "rollback":
                self.status = "rolled_back"
            elif verdict["decision"] == "iterate":
                # Same isolation as the static loop: the next attempt starts
                # without the previous candidate evidence.
                orch._begin_iteration(orch.attempt_index + 1)
            return verdict
        if action == "finish":
            self.status = "finished"
            self.final_summary = decision.get("summary") or "task finished"
            self.final_structured = decision.get("structured_result")
            return self.final_summary
        if action == "abort":
            self.status = "aborted"
            self.failure = decision.get("reason")
            return self.failure
        raise DecisionError(f"unhandled action {action!r}")


def compact_result(value, limit=1500):
    if value is None:
        return None
    text = json.dumps(value, ensure_ascii=False, default=str)
    return text if len(text) <= limit else text[:limit] + "...[truncated]"


def main():
    import argparse
    import sys
    from uuid import uuid4

    # Model output may contain characters the console codec cannot encode.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    from agent.llm.client import OpenAICompatibleClient
    from agent.llm.config import LLMConfig
    from agent.llm.mock_client import MockClient
    from agent.llm.usage import UsageTracker
    from agent.tool_registry import default_registry
    from agent.trace import TaskTrace
    from ioa.agent_runtime import ROOT

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True,
                        help="Task text, or @path/to/task.txt")
    parser.add_argument("--task-id")
    parser.add_argument("--output", type=Path, default=ROOT / "agent-runs")
    parser.add_argument("--llm-config", default='{"model": "deepseek-chat", '
                        '"base_url": "https://api.deepseek.com/v1"}',
                        help="JSON string or path to LLM config")
    parser.add_argument("--mock-script", type=Path,
                        help="Run offline with a scripted mock LLM (JSON list)")
    parser.add_argument("--tools", help="Comma-separated allowlist of tools")
    parser.add_argument("--max-iterations", type=int, default=3)
    parser.add_argument("--budget", default="{}", help="JSON budget overrides")
    parser.add_argument("--memory-config", default="{}", help="JSON memory config")
    parser.add_argument("--execution-config", default="{}",
                        help="JSON execution config; backend=ssh delegates GPU "
                        "tools to the remote worker")
    args = parser.parse_args()
    task_text = (Path(args.task[1:]).read_text(encoding="utf-8-sig")
                 if args.task.startswith("@") else args.task)
    raw_config = (Path(args.llm_config).read_text(encoding="utf-8-sig")
                  if Path(args.llm_config).is_file() else args.llm_config)
    config = LLMConfig.from_dict(json.loads(raw_config))
    if args.mock_script:
        script = json.loads(args.mock_script.read_text(encoding="utf-8-sig"))
        llm = MockClient(script=script)
        usage = None
    else:
        usage = UsageTracker()
        llm = OpenAICompatibleClient(config, usage=usage)
    registry = default_registry()
    allowed = args.tools.split(",") if args.tools else None

    def _json_arg(raw):
        # A JSON literal (e.g. --memory-config) can exceed the POSIX filename
        # length limit; only probe the filesystem for short, file-like values.
        text = raw
        if not raw.lstrip().startswith(("{", "[")) and len(raw) < 240:
            try:
                path = Path(raw)
                if path.is_file():
                    text = path.read_text(encoding="utf-8-sig")
            except OSError:
                pass
        return json.loads(text)

    budget = Budget(**_json_arg(args.budget))
    memory_cfg = _json_arg(args.memory_config)
    executor = None
    execution_cfg = _json_arg(args.execution_config)
    if execution_cfg.get("backend") == "ssh":
        from agent.execution.ssh_executor import SshExecutor
        executor = SshExecutor(registry, host=execution_cfg["host"],
                               root=execution_cfg["root"],
                               timeout_seconds=execution_cfg.get("timeout_seconds"))
    folder = args.output.resolve() / (args.task_id or uuid4().hex)
    folder.mkdir(parents=True, exist_ok=True)
    print(folder, flush=True)
    trace = TaskTrace(folder)
    controller = AgentController(registry, folder, llm, task_text,
                                 allowed_tools=allowed,
                                 max_iterations=args.max_iterations,
                                 memory=memory_cfg, budget=budget,
                                 executor=executor, usage=usage,
                                 model_requested=config.model)
    controller.orchestrator.bind(trace)
    report = controller.run()
    print(json.dumps(report, ensure_ascii=False))
    return 0 if report["status"] in ("accepted", "finished") else 1


if __name__ == "__main__":
    import sys
    raise SystemExit(main())
