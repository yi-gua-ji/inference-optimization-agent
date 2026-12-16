"""Fixed acceptance policies. Verdicts are computed by the evaluator from
frozen tolerances - the model's stated tolerance is never trusted.

Baseline reproduction (no candidate change exists) uses direction-aware
labels; performance-optimization verdicts (C-4) map to the eight-state
vocabulary and require real candidate evidence."""
from evaluation import oracle


def baseline_verdict(measured, historical, tolerance_pct):
    """Direction-aware reproduction verdict against the frozen band."""
    if measured is None or not historical:
        return ""
    low = min(historical)
    high = max(historical)
    if low * (1 - tolerance_pct / 100) <= measured <= high * (1 + tolerance_pct / 100):
        return "WITHIN_TOLERANCE"
    if measured > high * (1 + tolerance_pct / 100):
        return "ABOVE_TOLERANCE"
    return "BELOW_TOLERANCE"


def nearest_reference(measured, historical):
    """The frozen reference closest to the real measurement."""
    if not historical or measured is None:
        return None
    return min(historical, key=lambda value: abs(measured - value))


def verdict_for(delta_pct, tolerance_pct):
    """Optimization verdict mapping (C-4); requires real candidate evidence."""
    if delta_pct is None or tolerance_pct is None:
        return ""
    if abs(delta_pct) <= tolerance_pct:
        return "WITHIN_TOLERANCE"
    if delta_pct < 0:
        return "PERFORMANCE_REGRESSION"
    return "OUTSIDE_TOLERANCE"


def tolerance_for(config_name):
    key, record = oracle.workload_for_config(config_name)
    return float(record["tolerance_pct"])


def within_tolerance(delta_pct, tolerance_pct):
    return (delta_pct is not None and tolerance_pct is not None
            and abs(delta_pct) <= tolerance_pct)
