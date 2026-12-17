"""Commit C4-01: configurable acceptance policy. Hard regression limits and
soft (tradeoff-able) metrics are DATA, never code - mirrors the micro
benchmark's calibrated thresholds and keeps the Safety Guard consistent.
Metric names follow the REAL vllm bench serve artifacts.
"""
import json
from pathlib import Path


class AcceptancePolicy:
    """Thresholds for the four acceptance levels. All values come from
    configuration (microbenchmark calibration + e2e policy file)."""

    def __init__(self, *, min_e2e_gain_pct=5.0,
                 e2e_regression_tolerance_pct=5.0,
                 hard_regression_metrics=None, soft_metrics=None,
                 higher_better_metrics=None, micro_thresholds=None,
                 registered_scenarios=None):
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

    @classmethod
    def from_files(cls, calibration_path, e2e_policy_path=None):
        calibration = json.loads(
            Path(calibration_path).read_text(encoding="utf-8"))
        micro_thresholds = {scenario: record["regression_tolerance_pct"]
                            for scenario, record
                            in calibration["scenarios"].items()}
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
                   micro_thresholds=micro_thresholds)
