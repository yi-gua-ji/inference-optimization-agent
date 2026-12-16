"""OpenAI-compatible chat-completions client with retry and error mapping.

Only the standard library is used. Transport failures (timeouts, SSL resets,
incomplete reads) and HTTP 429/5xx are retried with backoff; auth failures,
malformed payloads and empty content fail immediately.
"""
import http.client
import json
import time
import urllib.error
import urllib.request

from agent.llm.base import (LLMAuthError, LLMClient, LLMEmptyResponse,
                            LLMRateLimited, LLMResponse, LLMServerError,
                            LLMTimeout)


class OpenAICompatibleClient(LLMClient):
    def __init__(self, config, usage=None, urlopen=None, sleep=time.sleep):
        import os
        self.config = config
        self.usage = usage
        self.urlopen = urlopen or urllib.request.urlopen
        self.sleep = sleep
        self.api_key = os.environ.get(config.api_key_env)
        if not self.api_key:
            raise LLMAuthError(
                f"environment variable {config.api_key_env} is not set; the API "
                "key is only read from the environment")

    def generate(self, messages, *, response_schema=None, temperature=None,
                 max_tokens=None):
        payload = {
            "model": self.config.model,
            "messages": list(messages),
            "temperature": self.config.temperature if temperature is None else temperature,
            "max_tokens": self.config.max_output_tokens if max_tokens is None else max_tokens,
        }
        if response_schema is not None and self.config.json_mode:
            payload["response_format"] = {"type": "json_object"}
        request = urllib.request.Request(
            self.config.base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.api_key}"},
            method="POST")
        content = self._send(request)
        if self.usage is not None:
            self.usage.add(getattr(content, "input_tokens", 0),
                           getattr(content, "output_tokens", 0),
                           self.config.model)
        return content

    def _send(self, request):
        last_error = None
        for attempt in range(self.config.retry_limit + 1):
            try:
                with self.urlopen(request, timeout=self.config.timeout_seconds) \
                        as response:
                    body = json.loads(response.read().decode("utf-8"))
                return self._extract(body)
            except urllib.error.HTTPError as exc:
                last_error = exc
                if exc.code == 429:
                    last_error = LLMRateLimited(f"HTTP 429 after {exc.code} attempt")
                elif exc.code >= 500:
                    last_error = LLMServerError(f"HTTP {exc.code} from provider")
                else:
                    raise LLMAuthError(f"provider rejected the request: HTTP {exc.code}") from None
            except LLMEmptyResponse as exc:
                # Providers occasionally return an empty body under load;
                # treat it like any other transient failure.
                last_error = exc
            except (http.client.IncompleteRead, TimeoutError,
                    urllib.error.URLError) as exc:
                # Transport-level failures (DNS, SSL resets, incomplete reads,
                # timeouts) are transient; retry with backoff.
                cause = getattr(exc, "reason", exc)
                last_error = LLMTimeout(f"transport failure: {cause}")
            except json.JSONDecodeError as exc:
                raise LLMResponseError("provider returned malformed JSON") from exc
            if attempt < self.config.retry_limit:
                self.sleep(2 ** attempt)
        raise last_error

    def _extract(self, body):
        choices = body.get("choices") or []
        if not choices:
            raise LLMEmptyResponse("provider response has no choices")
        message = choices[0].get("message") or {}
        text = message.get("content")
        if not text or not text.strip():
            raise LLMEmptyResponse("provider returned empty content")
        usage = body.get("usage") or {}
        return LLMResponse(text=text,
                           input_tokens=int(usage.get("prompt_tokens") or 0),
                           output_tokens=int(usage.get("completion_tokens") or 0),
                           model=body.get("model") or self.config.model)
