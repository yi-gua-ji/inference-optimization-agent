import io
import json
import unittest
import urllib.error
from unittest import mock

from agent.llm.base import (LLMAuthError, LLMEmptyResponse, LLMError,
                            LLMInvalidJSON, LLMMissingFields, LLMRateLimited,
                            LLMServerError, LLMTimeout, parse_structured)
from agent.llm.client import OpenAICompatibleClient
from agent.llm.config import LLMConfig
from agent.llm.mock_client import MockClient
from agent.llm.usage import UsageTracker


def api_response(content, prompt_tokens=10, completion_tokens=5):
    body = {"choices": [{"message": {"content": content}}],
            "usage": {"prompt_tokens": prompt_tokens,
                      "completion_tokens": completion_tokens},
            "model": "test-model"}
    return io.BytesIO(json.dumps(body).encode("utf-8"))


CONFIG = LLMConfig(model="test-model", base_url="https://api.example.com/v1",
                   retry_limit=2, timeout_seconds=5)


class OpenAICompatibleClientTests(unittest.TestCase):
    def setUp(self):
        self.environ = mock.patch.dict("os.environ", {"LLM_API_KEY": "secret"})
        self.environ.start()
        self.addCleanup(self.environ.stop)
        self.sleeps = []

    def client(self, urlopen):
        return OpenAICompatibleClient(CONFIG, usage=UsageTracker(), urlopen=urlopen,
                                      sleep=self.sleeps.append)

    def test_missing_api_key_fails_immediately(self):
        with mock.patch.dict("os.environ", {}, clear=True):
            with self.assertRaises(LLMAuthError):
                OpenAICompatibleClient(CONFIG)

    def test_successful_call_records_usage(self):
        client = self.client(mock.Mock(return_value=api_response('{"ok": true}')))
        response = client.generate([{"role": "user", "content": "hello"}])
        self.assertEqual(response.text, '{"ok": true}')
        self.assertEqual(response.model, "test-model")
        self.assertEqual((response.input_tokens, response.output_tokens), (10, 5))

    def test_usage_tracker_counts_calls(self):
        usage = UsageTracker()
        client = OpenAICompatibleClient(CONFIG, usage=usage,
                                        urlopen=mock.Mock(return_value=api_response("x")))
        client.generate([{"role": "user", "content": "hi"}])
        self.assertEqual((usage.llm_calls, usage.input_tokens, usage.output_tokens),
                         (1, 10, 5))
        report = usage.to_dict()
        self.assertEqual(report["llm_calls"], 1)
        self.assertIsNone(report["cost"])

    def test_rate_limit_is_retried_then_succeeds(self):
        error = urllib.error.HTTPError("url", 429, "slow down", {}, io.BytesIO(b""))
        urlopen = mock.Mock(side_effect=[error, error, api_response("ok")])
        client = self.client(urlopen)
        self.assertEqual(client.generate([{"role": "user", "content": "x"}]).text, "ok")
        self.assertEqual(len(self.sleeps), 2)

    def test_server_error_is_retried(self):
        error = urllib.error.HTTPError("url", 503, "down", {}, io.BytesIO(b""))
        urlopen = mock.Mock(side_effect=[error, api_response("ok")])
        client = self.client(urlopen)
        self.assertEqual(client.generate([{"role": "user", "content": "x"}]).text, "ok")

    def test_auth_failure_is_not_retried(self):
        error = urllib.error.HTTPError("url", 401, "no", {}, io.BytesIO(b""))
        urlopen = mock.Mock(side_effect=[error])
        client = self.client(urlopen)
        with self.assertRaises(LLMAuthError):
            client.generate([{"role": "user", "content": "x"}])
        self.assertEqual(self.sleeps, [])

    def test_timeout_is_retried_then_raises(self):
        urlopen = mock.Mock(side_effect=TimeoutError("timed out"))
        client = self.client(urlopen)
        with self.assertRaises(LLMTimeout):
            client.generate([{"role": "user", "content": "x"}])
        self.assertEqual(len(self.sleeps), CONFIG.retry_limit)

    def test_empty_content_is_retried_then_raises(self):
        urlopen = mock.Mock(side_effect=[api_response("  "), api_response("  "),
                                         api_response("  ")])
        client = self.client(urlopen)
        with self.assertRaises(LLMEmptyResponse):
            client.generate([{"role": "user", "content": "x"}])
        self.assertEqual(len(self.sleeps), CONFIG.retry_limit)

    def test_empty_content_is_recovered_by_retry(self):
        urlopen = mock.Mock(side_effect=[api_response("  "), api_response("ok")])
        client = self.client(urlopen)
        self.assertEqual(client.generate([{"role": "user", "content": "x"}]).text, "ok")

    def test_response_schema_requests_json_object_only_in_json_mode(self):
        urlopen = mock.Mock(return_value=api_response("{}"))
        client = self.client(urlopen)
        client.generate([{"role": "user", "content": "x"}],
                        response_schema={"type": "object"})
        sent = json.loads(urlopen.call_args[0][0].data.decode("utf-8"))
        self.assertNotIn("response_format", sent)

    def test_json_mode_config_sends_response_format(self):
        config = LLMConfig.from_dict({"model": "m", "json_mode": True})
        with mock.patch.dict("os.environ", {"LLM_API_KEY": "k"}):
            client = OpenAICompatibleClient(
                config, urlopen=mock.Mock(return_value=api_response("{}")))
        client.generate([{"role": "user", "content": "x"}],
                        response_schema={"type": "object"})
        sent = json.loads(client.urlopen.call_args[0][0].data.decode("utf-8"))
        self.assertEqual(sent["response_format"], {"type": "json_object"})


class ParseStructuredTests(unittest.TestCase):
    def test_valid_payload_passes(self):
        self.assertEqual(parse_structured('{"action": "finish"}', ["action"]),
                         {"action": "finish"})

    def test_empty_content(self):
        with self.assertRaises(LLMEmptyResponse):
            parse_structured("  ")

    def test_invalid_json(self):
        with self.assertRaises(LLMInvalidJSON):
            parse_structured("{not json")

    def test_missing_fields(self):
        with self.assertRaises(LLMMissingFields):
            parse_structured('{"other": 1}', ["action"])


class LLMConfigTests(unittest.TestCase):
    def test_from_dict(self):
        config = LLMConfig.from_dict({"model": "m", "temperature": 0.3})
        self.assertEqual(config.model, "m")
        self.assertEqual(config.provider, "openai_compatible")

    def test_unknown_keys_and_providers_are_rejected(self):
        with self.assertRaises(ValueError):
            LLMConfig.from_dict({"model": "m", "nonsense": 1})
        with self.assertRaises(ValueError):
            LLMConfig.from_dict({"model": "m", "provider": "carrier_pigeon"})
        with self.assertRaises(ValueError):
            LLMConfig.from_dict({})


class MockClientTests(unittest.TestCase):
    def test_scripted_responses_are_consumed_in_order(self):
        client = MockClient(script=['{"step": 1}', '{"step": 2}'])
        first = client.generate([{"role": "user", "content": "go"}])
        second = client.generate([{"role": "user", "content": "go"}])
        self.assertEqual(json.loads(first.text)["step"], 1)
        self.assertEqual(json.loads(second.text)["step"], 2)
        self.assertEqual(len(client.calls), 2)

    def test_scripted_errors_are_raised(self):
        client = MockClient(script=[LLMTimeout("slow"), '{"ok": true}'])
        with self.assertRaises(LLMTimeout):
            client.generate([])
        self.assertEqual(client.generate([]).text, '{"ok": true}')

    def test_exhausted_script_raises(self):
        client = MockClient(script=[])
        with self.assertRaises(LLMError):
            client.generate([])


if __name__ == "__main__":
    unittest.main()
