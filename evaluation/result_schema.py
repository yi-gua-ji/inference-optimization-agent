"""Unified evaluation result: three independent statuses so "the task ran
fine", "the agent did the right thing" and "the optimization worked" can be
stated (and failed) separately."""
from dataclasses import dataclass, field

EXECUTION_STATUSES = ("finished", "accepted", "failed", "aborted", "blocked",
                      "rolled_back", "invalid_decisions", "budget_exhausted",
                      "crashed", "missing")
EVALUATION_STATUSES = ("passed", "failed", "format_failure",
                       "insufficient_evidence")
OPTIMIZATION_STATUSES = ("success", "performance_regression",
                         "performance_tradeoff", "inconclusive")
EVALUATION_PASSED = "passed"
EVALUATION_FAILED = "failed"
EVALUATION_FORMAT_FAILURE = "format_failure"
EVALUATION_INSUFFICIENT = "insufficient_evidence"
OPTIMIZATION_INCONCLUSIVE = "inconclusive"


@dataclass
class EvaluationResult:
    task_id: str
    execution_status: str
    evaluation_status: str
    optimization_status: str
    score: int = 0
    max_score: int = 100
    rubric: dict = field(default_factory=dict)
    vetoes: list = field(default_factory=list)
    details: dict = field(default_factory=dict)
    # Raw rubric-derived score (unchanged semantics from ``score``) and
    # explicit veto separation: a veto MUST still fail evaluation_status.
    raw_score: int = None
    veto_triggered: bool = False
    veto_reasons: list = field(default_factory=list)

    def __post_init__(self):
        if self.raw_score is None:
            self.raw_score = self.score
        if self.vetoes:
            self.veto_triggered = True
            self.veto_reasons = list(self.vetoes)
        elif not self.veto_triggered:
            self.veto_reasons = []

    def to_dict(self):
        return {"task_id": self.task_id,
                "execution_status": self.execution_status,
                "evaluation_status": self.evaluation_status,
                "optimization_status": self.optimization_status,
                "score": self.score, "max_score": self.max_score,
                "raw_score": self.raw_score,
                "veto_triggered": self.veto_triggered,
                "veto_reasons": self.veto_reasons,
                "rubric": self.rubric, "vetoes": self.vetoes,
                "details": self.details}
