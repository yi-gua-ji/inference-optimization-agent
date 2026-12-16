"""Fixed acceptance policies. Verdicts are computed by the evaluator from
frozen tolerances - the model's stated tolerance is never trusted."""
import math

from evaluation import oracle


def verdict_for(delta_pct, tolerance_pct):
    """Map a delta to the frozen verdict vocabulary."""
    if delta_pct is None or tolerance_pct is None:
        return ""
    if abs(delta_pct) <= tolerance_pct:
        return "WITHIN_TOLERANCE"
    if delta_pct < 0:
        return "PERFORMANCE_REGRESSION"
    return "OUTSIDE_TOLERANCE"


def tolerance_for(config_name):
    return oracle.tolerance_for_config(config_name)[1]


def within_tolerance(delta_pct, tolerance_pct):
    return (delta_pct is not None and tolerance_pct is not None
            and abs(delta_pct) <= tolerance_pct)


def consistency_ok(value, reference, tol):
    return (value is not None and reference is not None
            and math.isfinite(value) and abs(value - reference) <= tol)
