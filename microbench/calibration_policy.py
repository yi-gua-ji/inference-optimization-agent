"""Load the calibrated per-scenario acceptance policy for Scheduler
microbenchmarks (Commit 4.3). The Safety Guard consumes these thresholds;
values come from the 10-pair off_timed A/A calibration, never from a model.
"""
import json
import math
from pathlib import Path

CALIBRATION_PATH = Path(__file__).resolve().parents[1] / \
    "experiments" / "microbenchmark" / "calibration.json"


def load_policy(path=None):
    data = json.loads((Path(path) if path else CALIBRATION_PATH)
                      .read_text(encoding="utf-8"))
    return data


def verdict(scenario, improvement_pct, policy=None):
    """improvement_pct > 0 means the candidate made the scenario faster.
    Non-finite or non-numeric inputs raise ValueError - the caller maps
    that to INCONCLUSIVE, never to a performance verdict."""
    if type(improvement_pct) not in (int, float) \
            or not math.isfinite(improvement_pct):
        raise ValueError("Invalid improvement percentage")
    policy = policy or load_policy()
    thresholds = policy["scenarios"][scenario]
    if improvement_pct <= -thresholds["regression_tolerance_pct"]:
        return "PERFORMANCE_REGRESSION"
    if improvement_pct >= thresholds["min_improvement_pct"]:
        return "MICROBENCHMARK_WIN"
    return "WITHIN_TOLERANCE"
