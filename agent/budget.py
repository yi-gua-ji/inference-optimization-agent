"""Dual budget for one agent task: LLM calls and GPU experiments are counted
separately so neither cost can run away unnoticed."""
import time


class BudgetExhausted(RuntimeError):
    """One of the configured budgets ran out."""

    def __init__(self, limit, message):
        super().__init__(message)
        self.limit = limit


class Budget:
    def __init__(self, *, max_llm_calls=20, max_tool_calls=30, max_benchmarks=4,
                 max_input_tokens=50000, max_seconds=3600):
        self.max_llm_calls = max_llm_calls
        self.max_tool_calls = max_tool_calls
        self.max_benchmarks = max_benchmarks
        self.max_input_tokens = max_input_tokens
        self.max_seconds = max_seconds
        self.llm_calls = 0
        self.tool_calls = 0
        self.benchmark_calls = 0
        self.input_tokens = 0
        self.invalid_decisions = 0
        self.started = time.monotonic()

    def note_llm(self, input_tokens=0):
        self.llm_calls += 1
        self.input_tokens += max(0, int(input_tokens))

    def note_tool(self, name):
        self.tool_calls += 1
        if name == "run_benchmark":
            self.benchmark_calls += 1

    def note_invalid(self):
        self.invalid_decisions += 1

    def elapsed_seconds(self):
        return round(time.monotonic() - self.started, 1)

    def check(self):
        """Raise BudgetExhausted as soon as any limit is hit."""
        if self.llm_calls >= self.max_llm_calls:
            raise BudgetExhausted("llm_calls", "LLM call budget exhausted")
        if self.tool_calls >= self.max_tool_calls:
            raise BudgetExhausted("tool_calls", "tool call budget exhausted")
        if self.benchmark_calls >= self.max_benchmarks:
            raise BudgetExhausted("benchmarks", "benchmark budget exhausted")
        if self.input_tokens >= self.max_input_tokens:
            raise BudgetExhausted("input_tokens", "input token budget exhausted")
        if self.elapsed_seconds() >= self.max_seconds:
            raise BudgetExhausted("seconds", "wall-clock budget exhausted")

    def to_dict(self):
        return {"llm_calls": self.llm_calls, "max_llm_calls": self.max_llm_calls,
                "tool_calls": self.tool_calls, "max_tool_calls": self.max_tool_calls,
                "benchmark_calls": self.benchmark_calls,
                "max_benchmarks": self.max_benchmarks,
                "input_tokens": self.input_tokens,
                "invalid_decisions": self.invalid_decisions,
                "elapsed_seconds": self.elapsed_seconds()}
