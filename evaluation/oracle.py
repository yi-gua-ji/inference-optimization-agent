"""Frozen ground truth. The evaluator reads facts only from here - never
from model output, prompts or mutable documents."""
import json
from pathlib import Path

GROUND_TRUTH_PATH = Path(__file__).resolve().parent / "ground_truth.json"

_CACHE = None


def load():
    global _CACHE
    if _CACHE is None:
        _CACHE = json.loads(GROUND_TRUTH_PATH.read_text(encoding="utf-8"))
    return _CACHE


def workload(key):
    """Return one frozen workload record; raise if unknown."""
    workloads = load()["workloads"]
    if key not in workloads:
        raise KeyError(f"unknown workload {key!r}; known: {sorted(workloads)}")
    return workloads[key]


def workload_for_config(config_name):
    """Map a benchmark config file to its frozen workload record."""
    for key, record in load()["workloads"].items():
        if record.get("config") == config_name:
            return key, record
    raise KeyError(f"no frozen workload for config {config_name!r}")


def historical_references(key):
    return tuple(workload(key)["historical_output_throughput"])


def tolerance_pct(key):
    return float(workload(key)["tolerance_pct"])
