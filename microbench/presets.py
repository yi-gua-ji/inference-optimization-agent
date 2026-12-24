"""Single source of truth for microbenchmark run parameters and the server
execution environment. The model can only choose a preset and scenarios;
warmup/samples, the interpreter, CPU affinity and the offline environment
are program-controlled (Commit 5.1.5-B).

Presets (warmup, samples per scenario):
- smoke:    tool verification
- standard: daily screening
- formal:   final acceptance (paired, calibrated thresholds apply)
"""
PRESETS = {"smoke": (10, 30), "standard": (20, 100), "formal": (50, 500)}
VALID_SCENARIOS = ("S1", "S2", "S3", "S4", "S5", "S6", "S7-D", "S8-M")
# Server execution environment: matches the formal calibration conditions.
SERVER_PYTHON = ".venv/bin/python"
SERVER_CPU = 8
SERVER_ENV = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
              "OPENBLAS_NUM_THREADS": "1", "PYTHONHASHSEED": "42",
              "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
              "HF_HUB_CACHE": "cache/test-fixtures"}


def preset_samples(preset):
    """Program-side per-scenario sample count; unknown presets are rejected
    here, not by the model's input."""
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}")
    return PRESETS[preset][1]


def planned_samples(preset, scenarios):
    """Total samples a run will produce: per-scenario count x scenario
    count. This is what the budget must charge."""
    return preset_samples(preset) * len(scenarios)


def clean_scenarios(requested):
    """Deduplicate and validate against S1..S6; empty/unknown are rejected."""
    if not requested:
        raise ValueError("scenarios list is empty")
    cleaned = []
    for scenario in requested:
        if scenario not in VALID_SCENARIOS:
            raise ValueError(f"unknown scenario {scenario!r}")
        if scenario not in cleaned:
            cleaned.append(scenario)
    return cleaned
