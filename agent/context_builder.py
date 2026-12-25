"""Compact, evidence-based LLM context: summaries and citations, never raw
Nsight databases, full benchmark JSON dumps or large source trees."""
import hashlib
import json
from pathlib import Path

from agent.state_machine import TRANSITIONS

PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / "system.md"


def history_entries_with_rejections(orchestrator):
    """Decision entries whose rationale records a runtime rejection."""
    return [entry for entry in orchestrator.decisions
            if entry.get("decision") == "decision_rejected"][-8:]


def compact(value, limit):
    text = json.dumps(value, ensure_ascii=False, default=str)
    return text if len(text) <= limit else text[:limit] + "...[truncated]"


class ContextBuilder:
    def __init__(self, max_chars_per_result=1500, history_tail=6):
        self.max_chars_per_result = max_chars_per_result
        self.history_tail = history_tail
        self.system_prompt = PROMPT_PATH.read_text(encoding="utf-8")

    def build(self, task_text, orchestrator, allowed_tools, budget,
              history=(), registry=None):
        orch = orchestrator
        state = orch.machine.state
        evidence = {state_name: {tool: compact(result, self.max_chars_per_result)
                                 for tool, result in tools.items()}
                    for state_name, tools in orch.evidence.items()}
        hypotheses = [entry["reason"] for entry in orch.decisions
                      if entry["state"] == "Hypothesis" and entry["decision"] == "step"]
        # Rejection reasons must stay visible for the whole task: models that
        # lose them repeat the rejected call (observed in B6-04-B).
        rejections = [compact(entry, self.max_chars_per_result)
                      for entry in history_entries_with_rejections(orch)]
        if registry is not None and allowed_tools is not None:
            specs = registry.names()
            tools = [{"name": name,
                      "description": registry.spec(name).description,
                      "parameters": registry.spec(name).parameters}
                     for name in allowed_tools if name in specs]
        else:
            tools = allowed_tools
        payload = {
            "task": task_text,
            "state": state,
            "legal_transitions": sorted(
                set(TRANSITIONS.get(state, ())) | ({"Report"} if state != "Report" else set())),
            "tools": tools,
            "evidence": evidence,
            "hypotheses": hypotheses[-5:],
            "recent_history": [
                compact(entry, self.max_chars_per_result)
                for entry in history[-self.history_tail:]],
            "rejections": rejections,
            "retrieved_experiences": orch.retrieved_experiences[:5],
            "attempts_run": orch.attempt_index + 1,
            "max_attempts": orch.machine.max_iterations,
            "budget": budget.to_dict(),
            "note": ("improvement percentages are direction-adjusted: positive "
                     "means better; rejected steps carry the rejection reason in "
                     "recent_history - fix the inputs instead of repeating"),
        }
        return [{"role": "system", "content": self.system_prompt},
                {"role": "user",
                 "content": json.dumps(payload, ensure_ascii=False, default=str)}]

    @staticmethod
    def memory_context_proof(messages, retrieved_experiences):
        """Hash the serialized LLM messages and prove retrieved hits are present."""
        serialized = json.dumps(messages, ensure_ascii=False, default=str,
                                sort_keys=True)
        experience_ids = [item.get("experience_id") for item
                          in retrieved_experiences[:5]
                          if item.get("experience_id")]
        return {
            "experience_ids": experience_ids,
            "context_sha256": hashlib.sha256(serialized.encode("utf-8")).hexdigest(),
            "contains_hit_ids": bool(experience_ids) and all(
                exp_id in serialized for exp_id in experience_ids),
            "message_count": len(messages),
        }
