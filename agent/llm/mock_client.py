"""Scripted mock client for offline tests, debugging and fault injection.

Responses are consumed in order; entries may be plain strings (returned as
content) or exception instances (raised instead). Call details are recorded
for assertions.
"""
from collections import deque

from agent.llm.base import LLMClient, LLMError, LLMResponse


class MockClient(LLMClient):
    def __init__(self, script=(), model="mock-model", usage=None):
        self.script = deque(script)
        self.model = model
        self.usage = usage
        self.calls = []

    def generate(self, messages, *, response_schema=None, temperature=0.1,
                 max_tokens=1024):
        self.calls.append({"messages": [dict(message) for message in messages],
                           "response_schema": response_schema,
                           "temperature": temperature,
                           "max_tokens": max_tokens})
        if not self.script:
            raise LLMError("mock script exhausted after "
                           f"{len(self.calls)} calls")
        item = self.script.popleft()
        if isinstance(item, BaseException):
            raise item
        text = item if isinstance(item, str) else json_dumps(item)
        response = LLMResponse(text=text,
                               input_tokens=sum(len(str(m.get("content", ""))) // 4
                                                for m in messages) or 1,
                               output_tokens=len(text) // 4 or 1,
                               model=self.model)
        if self.usage is not None:
            self.usage.add(response.input_tokens, response.output_tokens,
                           self.model)
        return response


def json_dumps(payload):
    import json
    return json.dumps(payload, ensure_ascii=False)
