"""Dual budget for one agent task: LLM calls and GPU experiments are counted
separately so neither cost can run away unnoticed.

Semantics:
- Task-terminating limits (LLM calls, input tokens, wall clock) raise
  BudgetExhausted from check_global: without model decisions the task cannot
  continue.
- Action limits (tool calls, benchmark runs) only forbid the next action:
  reserve_tool pre-charges a call before execution (failed or retried calls
  cannot bypass the limit) and returns False when exhausted, leaving the
  agent free to analyse the recorded evidence and finish its report.
"""
import time


class BudgetExhausted(RuntimeError):
    """A task-terminating budget ran out."""

    def __init__(self, limit, message):
        super().__init__(message)
        self.limit = limit


class Budget:
    def __init__(self, *, max_llm_calls=20, max_tool_calls=30, max_benchmarks=4,
                 max_input_tokens=50000, max_output_tokens=100000,
                 max_seconds=3600, max_microbenchmark_calls=3,
                 max_microbenchmark_samples=6000):
        self.max_llm_calls = max_llm_calls
        self.max_tool_calls = max_tool_calls
        self.max_benchmarks = max_benchmarks
        self.max_input_tokens = max_input_tokens
        self.max_output_tokens = max_output_tokens
        self.max_seconds = max_seconds
        self.max_microbenchmark_calls = max_microbenchmark_calls
        self.max_microbenchmark_samples = max_microbenchmark_samples
        self.llm_calls = 0
        self.tool_calls = 0
        self.benchmark_calls = 0
        self.microbenchmark_calls = 0
        self.microbenchmark_samples = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.invalid_decisions = 0
        self._planned_samples = 0
        self.started = time.monotonic()

    def note_llm(self, input_tokens=0, output_tokens=0):
        self.llm_calls += 1
        self.input_tokens += max(0, int(input_tokens))
        self.output_tokens += max(0, int(output_tokens))

    def reserve_tool(self, name, plan=None):
        """Pre-charge one tool call before execution.

        For run_microbenchmark the sample count is computed PROGRAM-SIDE
        from the preset (never from model input) and charged atomically
        here: failed, timed-out and rejected executions still consume the
        budget. Returns False when the action budget forbids the call; the
        caller turns that into a rejection observation for the model.
        """
        if name == "run_benchmark" and self.benchmark_calls >= self.max_benchmarks:
            return False
        if name == "run_microbenchmark":
            from microbench.presets import planned_samples
            scenarios = (plan or {}).get("scenarios")
            if scenarios is None:
                scenarios = ["S1", "S2", "S3", "S4", "S5", "S6"]
            elif not scenarios:
                # An explicitly empty scenario list is invalid, not "all".
                return False
            try:
                planned = planned_samples((plan or {}).get("preset", "smoke"),
                                          scenarios)
            except ValueError:
                # Unknown preset / empty scenario list: reject the decision
                # through the normal feedback path, never crash the task.
                return False
            if self.microbenchmark_calls >= self.max_microbenchmark_calls \
                    or self.microbenchmark_samples + planned \
                    > self.max_microbenchmark_samples:
                return False
        if self.tool_calls >= self.max_tool_calls:
            return False
        self.tool_calls += 1
        if name == "run_benchmark":
            self.benchmark_calls += 1
        if name == "run_microbenchmark":
            self.microbenchmark_calls += 1
            self.microbenchmark_samples += planned
        return True

    def plan_microbenchmark(self, samples):
        """Legacy planning hook kept for compatibility; accounting now
        happens atomically inside reserve_tool()."""
        self._planned_samples = int(samples)

    def note_microbenchmark(self, samples):
        """No-op accounting hook (samples are pre-charged atomically)."""
        self._planned_samples = int(samples)

    def note_invalid(self):
        self.invalid_decisions += 1

    def elapsed_seconds(self):
        return round(time.monotonic() - self.started, 1)

    def check_global(self):
        """Raise BudgetExhausted as soon as a task-terminating limit is hit."""
        if self.llm_calls >= self.max_llm_calls:
            raise BudgetExhausted("llm_calls", "LLM call budget exhausted")
        if self.input_tokens >= self.max_input_tokens:
            raise BudgetExhausted("input_tokens", "input token budget exhausted")
        if self.output_tokens >= self.max_output_tokens:
            raise BudgetExhausted("output_tokens", "output token budget exhausted")
        if self.elapsed_seconds() >= self.max_seconds:
            raise BudgetExhausted("seconds", "wall-clock budget exhausted")

    def to_dict(self):
        return {"llm_calls": self.llm_calls, "max_llm_calls": self.max_llm_calls,
                "tool_calls": self.tool_calls, "max_tool_calls": self.max_tool_calls,
                "benchmark_calls": self.benchmark_calls,
                "max_benchmarks": self.max_benchmarks,
                "microbenchmark_calls": self.microbenchmark_calls,
                "microbenchmark_samples": self.microbenchmark_samples,
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
                "invalid_decisions": self.invalid_decisions,
                "elapsed_seconds": self.elapsed_seconds()}
