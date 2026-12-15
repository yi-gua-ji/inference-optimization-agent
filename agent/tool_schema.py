"""Input contracts for agent tools: a strict, testable JSON-schema subset."""
from dataclasses import dataclass

TYPES = {"string": str, "integer": int, "number": (int, float),
         "boolean": bool, "array": list, "object": dict}


@dataclass(frozen=True)
class ToolSpec:
    """Static description of one tool.

    timeout_seconds declares the budget; subprocess-based adapters enforce it
    themselves, in-process adapters document it for the caller.
    """

    name: str
    description: str
    parameters: dict
    timeout_seconds: int = 600
    requires_posix: bool = False


def validate_inputs(spec, inputs):
    """Validate a mapping against the spec and return a shallow copy.

    Unknown keys, missing required keys and type mismatches (including
    booleans masquerading as integers) raise ValueError.
    """
    if not isinstance(inputs, dict):
        raise ValueError(f"{spec.name}: tool inputs must be a mapping")
    schema = spec.parameters
    if schema.get("type") != "object":
        raise ValueError(f"{spec.name}: tool schema must describe an object")
    properties = schema.get("properties", {})
    unknown = sorted(set(inputs) - set(properties))
    if unknown:
        raise ValueError(f"{spec.name}: unknown inputs {unknown}")
    missing = [key for key in schema.get("required", []) if key not in inputs]
    if missing:
        raise ValueError(f"{spec.name}: missing required inputs {missing}")
    for key, value in inputs.items():
        expected = properties[key].get("type")
        python_type = TYPES.get(expected)
        if python_type is None:
            raise ValueError(f"{spec.name}.{key}: unsupported schema type {expected!r}")
        if isinstance(value, bool) != (expected == "boolean") or not isinstance(value, python_type):
            raise ValueError(f"{spec.name}.{key}: expected {expected}, got {type(value).__name__}")
    return dict(inputs)
