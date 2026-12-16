"""Declarative configuration for decision-model clients.

The API key is only ever read from the environment named by api_key_env; it
is never written to Git, logs, the experience database or the GPU server.
"""
from dataclasses import dataclass, fields

KNOWN_KEYS = ("provider", "model", "base_url", "temperature", "max_output_tokens",
              "timeout_seconds", "retry_limit", "api_key_env", "json_mode")


@dataclass(frozen=True)
class LLMConfig:
    provider: str = "openai_compatible"
    model: str = ""
    base_url: str = "https://api.openai.com/v1"
    temperature: float = 0.1
    max_output_tokens: int = 1024
    timeout_seconds: int = 60
    retry_limit: int = 2
    api_key_env: str = "LLM_API_KEY"
    # Some reasoning models return empty content when response_format is
    # forced; keep json_mode off for them and rely on parse_structured.
    json_mode: bool = False

    @classmethod
    def from_dict(cls, values):
        if not isinstance(values, dict):
            raise ValueError("llm config must be a mapping")
        unknown = sorted(set(values) - set(KNOWN_KEYS))
        if unknown:
            raise ValueError(f"unknown llm config keys: {unknown}")
        known = {key: values[key] for key in KNOWN_KEYS if key in values}
        config = cls(**known)
        if config.provider != "openai_compatible":
            raise ValueError(f"unsupported llm provider: {config.provider!r}")
        if not config.model:
            raise ValueError("llm config requires a model name")
        return config
