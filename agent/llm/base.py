"""LLM client contracts, structured-output parsing and error taxonomy."""
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass


class LLMError(RuntimeError):
    """Base class for every LLM client failure."""


class LLMAuthError(LLMError):
    """The API key is missing or rejected."""


class LLMTimeout(LLMError):
    """The request exceeded the configured timeout."""


class LLMRateLimited(LLMError):
    """The provider asked the client to slow down (HTTP 429)."""


class LLMServerError(LLMError):
    """The provider failed server-side (HTTP 5xx)."""


class LLMResponseError(LLMError):
    """The provider answered but the payload is unusable."""


class LLMEmptyResponse(LLMResponseError):
    """The provider returned no content."""


class LLMInvalidJSON(LLMResponseError):
    """The content is not valid JSON."""


class LLMMissingFields(LLMResponseError):
    """The content is JSON but lacks required fields."""


@dataclass(frozen=True)
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int
    model: str


class LLMClient(ABC):
    """One unified entry point for every decision-model backend."""

    @abstractmethod
    def generate(self, messages, *, response_schema=None, temperature=0.1,
                 max_tokens=1024):
        """Return an LLMResponse for a list of {"role", "content"} messages.

        response_schema, when given, is attached as a JSON-object response
        format hint; structured validation happens after the call.
        """


def parse_structured(text, required=()):
    """Parse model content into a dict with the required fields present."""
    if not text or not text.strip():
        raise LLMEmptyResponse("model returned no content")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise LLMInvalidJSON(f"model content is not valid JSON: {exc}") from None
    if not isinstance(payload, dict):
        raise LLMInvalidJSON("model content must be a JSON object")
    missing = [field for field in required if field not in payload]
    if missing:
        raise LLMMissingFields(f"model content lacks fields: {missing}")
    return payload
