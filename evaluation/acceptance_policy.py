"""Commit C4-01 + F-04.5: configurable acceptance policy. Hard regression
limits, soft (tradeoff-able) metrics and their A/A-derived tolerance bands
are DATA, never code - mirrors the microbenchmark's calibrated thresholds and
keeps the Safety Guard consistent. Metric names follow the REAL vllm bench
serve artifacts.

F-04.5 freezes the soft-metric tolerance in evaluation/acceptance_policy_v2.json
(BEFORE the D1 formal re-evaluation). `from_files()` loads that versioned file
by default so every fresh evaluation uses the frozen, A/A-derived semantics;
callers can still pass an explicit e2e_policy_path override.
"""
import json
import math
from pathlib import Path

DEFAULT_V2_POLICY = Path(__file__).with_name("acceptance_policy_v2.json")


class AcceptancePolicy:
    """Thresholds for the four acceptance levels. All values come from
    configuration (microbenchmark calibration + versioned e2e policy file)."""

    def __init__(self, *, min_e2e_gain_pct=5.0,
                 e2e_regression_tolerance_pct=5.0,
                 hard_regression_metrics=None, soft_metrics=None,
                 higher_better_metrics=None, micro_thresholds=None,
                 registered_scenarios=None,
                 soft_regression_tolerance_pct=None, policy_version=None):
        self.min_e2e_gain_pct = min_e2e_gain_pct
        self.e2e_regression_tolerance_pct = e2e_regression_tolerance_pct
        self.hard_regression_metrics = set(hard_regression_metrics or
                                           ["p99_ttft_ms", "p99_e2el_ms",
                                            "output_throughput"])
        self.soft_metrics = set(soft_metrics or
                                ["output_throughput", "p50_tpot_ms"])
        self.higher_better_metrics = set(higher_better_metrics or
                                         ["output_throughput",
                                          "request_throughput"])
        self.micro_thresholds = micro_thresholds or {}
        self.registered_scenarios = set(registered_scenarios or
                                        {"S1", "S2", "S3", "S4", "S5", "S6"})
        # Per-metric A/A noise band for soft metrics. Default 0.0 keeps
        # legacy/unit-test policies at their original "any negative = soft
        # regression" semantics until a versioned policy is loaded.
        self.soft_regression_tolerance_pct = dict(
            soft_regression_tolerance_pct or {})
        for metric, tol in self.soft_regression_tolerance_pct.items():
            if type(tol) not in (int, float) or not math.isfinite(tol) \
                    or tol < 0:
                raise ValueError(
                    "Invalid soft tolerance for %s: %r" % (metric, tol))
        self.policy_version = policy_version

    def soft_regression_tolerance_for(self, metric):
        """A/A noise band (percentage points) below which a negative soft
        delta is normal measurement noise rather than a real regression."""
        tol = self.soft_regression_tolerance_pct.get(metric, 0.0)
        return float(tol)

    @classmethod
    def from_files(cls, calibration_path, e2e_policy_path=None):
        calibration = json.loads(
            Path(calibration_path).read_text(encoding="utf-8"))
        micro_thresholds = {scenario: record["regression_tolerance_pct"]
                            for scenario, record
                            in calibration["scenarios"].items()}
        if e2e_policy_path is None and DEFAULT_V2_POLICY.is_file():
            e2e_policy_path = DEFAULT_V2_POLICY
        config = {}
        if e2e_policy_path and Path(e2e_policy_path).is_file():
            config = json.loads(Path(e2e_policy_path)
                                .read_text(encoding="utf-8"))
        return cls(min_e2e_gain_pct=config.get("min_e2e_gain_pct", 5.0),
                   e2e_regression_tolerance_pct=config.get(
                       "e2e_regression_tolerance_pct", 5.0),
                   hard_regression_metrics=config.get(
                       "hard_regression_metrics"),
                   soft_metrics=config.get("soft_metrics"),
                   higher_better_metrics=config.get("higher_better_metrics"),
                   registered_scenarios=config.get("registered_scenarios"),
                   micro_thresholds=micro_thresholds,
                   soft_regression_tolerance_pct=config.get(
                       "soft_regression_tolerance_pct"),
                   policy_version=config.get("policy_version"))
