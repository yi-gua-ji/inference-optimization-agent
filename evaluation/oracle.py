"""Frozen ground truth. The evaluator reads facts only from here - never
from model output, prompts or mutable documents."""
import json
from pathlib import Path

GROUND_TRUTH_PATH = Path(__file__).resolve().parent / "ground_truth.json"
ROOT = Path(__file__).resolve().parents[1]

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
    config_name = Path(config_name).name
    for key, record in load()["workloads"].items():
        if record.get("config") == config_name:
            return key, record
    raise KeyError(f"no frozen workload for config {config_name!r}")


def historical_references(key):
    record = workload(key)
    if "historical_output_throughput" in record:
        return tuple(record["historical_output_throughput"])
    if "reference_artifact" in record:
        artifact = ROOT / record["reference_artifact"]
        if artifact.is_file():
            data = json.loads(artifact.read_text(encoding="utf-8"))
            return (float(data["output_throughput"]),)
        return ()
    return ()


def tolerance_pct(key):
    return float(workload(key)["tolerance_pct"])
