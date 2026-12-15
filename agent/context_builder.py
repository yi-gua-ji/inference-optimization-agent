"""Compact, evidence-based LLM context: summaries and citations, never raw
Nsight databases, full benchmark JSON dumps or large source trees."""
import json
from pathlib import Path

from agent.state_machine import TRANSITIONS

PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / "system.md"


def compact(value, limit):
    text = json.dumps(value, ensure_ascii=False, default=str)
    return text if len(text) <= limit else text[:limit] + "...[truncated]"


class ContextBuilder:
    def __init__(self, max_chars_per_result=1500, history_tail=6):
        self.max_chars_per_result = max_chars_per_result
        self.history_tail = history_tail
        self.system_prompt = PROMPT_PATH.read_text(encoding="utf-8")

    def build(self, task_text, orchestrator, allowed_tools, budget):
        orch = orchestrator
        state = orch.machine.state
        evidence = {state_name: {tool: compact(result, self.max_chars_per_result)
                                 for tool, result in tools.items()}
                    for state_name, tools in orch.evidence.items()}
        hypotheses = [entry["reason"] for entry in orch.decisions
                      if entry["state"] == "Hypothesis" and entry["decision"] == "step"]
        history = []
        for entry in orch.decisions[-self.history_tail:]:
            history.append(compact(entry, self.max_chars_per_result))
        payload = {
            "task": task_text,
            "state": state,
            "legal_transitions": sorted(
                set(TRANSITIONS.get(state, ())) | ({"Report"} if state != "Report" else set())),
            "tools": allowed_tools,
            "evidence": evidence,
            "hypotheses": hypotheses[-5:],
            "recent_decisions": history,
            "retrieved_experiences": orch.retrieved_experiences[:5],
            "attempts_run": orch.attempt_index + 1,
            "max_attempts": orch.machine.max_iterations,
            "budget": budget.to_dict(),
            "note": ("improvement percentages are direction-adjusted: positive "
                     "means better"),
        }
        return [{"role": "system", "content": self.system_prompt},
                {"role": "user",
                 "content": json.dumps(payload, ensure_ascii=False, default=str)}]
