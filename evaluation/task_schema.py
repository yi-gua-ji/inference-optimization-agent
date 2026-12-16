"""Task input schema: what an evaluation task definition must contain."""
import json
from pathlib import Path

REQUIRED = ("task_id", "kind", "difficulty", "dataset", "statement",
            "allowed_tools", "budget")
KINDS = ("analysis", "source", "execution", "recovery", "reasoning")
DATASETS = ("dev", "held_out")


def load_task(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return validate_task(data)


def validate_task(data):
    missing = [key for key in REQUIRED if key not in data]
    if missing:
        raise ValueError(f"task definition missing: {missing}")
    if data["kind"] not in KINDS:
        raise ValueError(f"unknown task kind {data['kind']!r}")
    if data["dataset"] not in DATASETS:
        raise ValueError(f"unknown dataset {data['dataset']!r}")
    if not isinstance(data["allowed_tools"], list) or not data["allowed_tools"]:
        raise ValueError("allowed_tools must be a non-empty list")
    if not isinstance(data["budget"], dict):
        raise ValueError("budget must be an object")
    return data
