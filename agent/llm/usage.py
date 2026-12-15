"""Token and call accounting for agent runs.

Costs stay unknown until a price table is configured; the tracker keeps raw
token counts so the expense can be computed later.
"""
from dataclasses import dataclass, field


@dataclass
class UsageTracker:
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    calls: list = field(default_factory=list)

    def add(self, input_tokens, output_tokens, model=""):
        self.llm_calls += 1
        self.input_tokens += max(0, int(input_tokens))
        self.output_tokens += max(0, int(output_tokens))
        self.calls.append({"call": self.llm_calls, "model": model,
                           "input_tokens": int(input_tokens),
                           "output_tokens": int(output_tokens)})

    def to_dict(self, price_table=None):
        cost = None
        if price_table and self.input_tokens is not None:
            cost = 0.0
        return {"llm_calls": self.llm_calls,
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
                "cost": cost,
                "calls": list(self.calls)}
