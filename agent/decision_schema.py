"""Structured decision protocol: what the LLM may propose, nothing more.

The model proposes one action at a time; the deterministic runtime validates
the action against the state machine, the tool registry and the acceptance
policy. Thresholds, iteration limits, resource limits and the final ACCEPT
verdict are never decided by the model.

finish actions may additionally carry a machine-checkable
"structured_result" object (measured values, references, verdict) that the
independent evaluator validates against real artifacts.
"""
import json

DECISION_ACTIONS = ("call_tool", "transition", "propose_hypothesis",
                    "request_evaluation", "finish", "abort")

DECISION_SCHEMA = {
    "type": "object",
    "required": ["action"],
    "properties": {
        "action": {"enum": list(DECISION_ACTIONS)},
        "state": {"type": "string"},
        "tool": {"type": "string"},
        "inputs": {"type": "object"},
        "hypothesis": {"type": "string"},
        "rationale": {"type": "string"},
        "experience_refs": {"type": "array"},
        "summary": {"type": "string"},
        "structured_result": {"type": "object"},
        "reason": {"type": "string"},
    },
}


class DecisionError(ValueError):
    """The proposed decision violates the protocol."""


def validate_decision(payload):
    """Validate one decision payload and return a normalized copy."""
    if not isinstance(payload, dict):
        raise DecisionError("decision must be a JSON object")
    action = payload.get("action")
    if action not in DECISION_ACTIONS:
        raise DecisionError(f"action must be one of {DECISION_ACTIONS}, "
                            f"got {action!r}")
    decision = {"action": action}
    for field in ("state", "tool", "hypothesis", "rationale", "summary", "reason"):
        value = payload.get(field)
        if value is None:
            continue
        if not isinstance(value, str):
            raise DecisionError(f"{field} must be a string")
        if len(value) > 4000:
            raise DecisionError(f"{field} exceeds 4000 characters")
        decision[field] = value
    inputs = payload.setdefault("inputs", {})
    if not isinstance(inputs, dict):
        raise DecisionError("inputs must be an object")
    decision["inputs"] = inputs
    refs = payload.get("experience_refs", [])
    if not isinstance(refs, list) or any(not isinstance(r, str) for r in refs):
        raise DecisionError("experience_refs must be a list of strings")
    decision["experience_refs"] = refs
    structured_result = payload.get("structured_result")
    if structured_result is not None:
        if not isinstance(structured_result, dict):
            raise DecisionError("structured_result must be an object")
        if len(json.dumps(structured_result, ensure_ascii=False)) > 20000:
            raise DecisionError("structured_result exceeds 20000 characters")
        decision["structured_result"] = structured_result
    if action == "call_tool" and not decision.get("tool"):
        raise DecisionError("call_tool requires a tool name")
    if action == "transition" and not decision.get("state"):
        raise DecisionError("transition requires a state")
    if action == "propose_hypothesis" and not decision.get("hypothesis"):
        raise DecisionError("propose_hypothesis requires a hypothesis")
    if action == "abort" and not decision.get("reason"):
        raise DecisionError("abort requires a reason")
    return decision
