"""Task state machine for one optimization attempt.

The canonical order follows 项目书.md:
Task → Plan → Inspect → Baseline → Profile → Hypothesis → Modify → Test →
Correctness → Benchmark → Evaluate → Memory → Report.

Profile and Modify are optional stages a plan may skip (a scheduling-parameter
study changes no source code). Evaluate may loop back to Hypothesis;
max_iterations caps the TOTAL number of attempts (the initial attempt plus
retries), so a machine with max_iterations=3 runs at most three attempts.
Any unfinished state may jump straight to Report.
"""

STATES = ("Task", "Plan", "Inspect", "Baseline", "Profile", "Hypothesis", "Modify",
          "Test", "Correctness", "Benchmark", "Evaluate", "Memory", "Report")

TRANSITIONS = {
    "Task": ("Plan",),
    "Plan": ("Inspect",),
    "Inspect": ("Baseline",),
    "Baseline": ("Profile", "Hypothesis"),
    "Profile": ("Hypothesis",),
    "Hypothesis": ("Modify", "Test"),
    "Modify": ("Test",),
    "Test": ("Correctness", "Benchmark"),
    "Correctness": ("Benchmark",),
    "Benchmark": ("Evaluate",),
    "Evaluate": ("Memory", "Hypothesis", "Report"),
    "Memory": ("Report",),
    "Report": (),
}


class StateMachineError(ValueError):
    """An unknown state, an illegal transition or an exhausted iteration budget."""


class TaskStateMachine:
    """Tracks the current stage of one optimization attempt."""

    def __init__(self, trace=None, max_iterations=3):
        if type(max_iterations) is not int or max_iterations < 1:
            raise ValueError("max_iterations must be a positive integer")
        self.trace = trace
        self.max_iterations = max_iterations
        self.iteration = 0
        self.state = "Task"

    def _record(self, event, **data):
        if self.trace is not None:
            self.trace.record(self.state, event, **data)

    def can(self, to):
        if self.state == "Report":
            return False
        return to == "Report" or to in TRANSITIONS[self.state]

    def transition(self, to):
        if to not in STATES:
            raise StateMachineError(f"Unknown state {to!r}")
        if not self.can(to):
            raise StateMachineError(f"Illegal transition {self.state} -> {to}")
        if self.state == "Evaluate" and to == "Hypothesis":
            if self.iteration >= self.max_iterations - 1:
                raise StateMachineError(
                    f"Reached the limit of {self.max_iterations} total attempts")
            self.iteration += 1
        previous = self.state
        self.state = to
        self._record("state_changed", from_state=previous, to_state=to,
                     iteration=self.iteration)
        return to
