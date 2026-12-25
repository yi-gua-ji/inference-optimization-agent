"""Append-only JSONL trace with explicit decision events for agent tasks."""
import json

from ioa.agent_runtime import Trace


class TaskTrace(Trace):
    """Trace that additionally records agent decisions with a rationale."""

    def decision(self, state, decision, rationale, **data):
        self.record(state, "decision", decision=decision, rationale=rationale, **data)


def load_events(path):
    """Read back every event from a trace file."""
    return [json.loads(line) for line in
            path.read_text(encoding="utf-8").splitlines() if line]
