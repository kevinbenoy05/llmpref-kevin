"""Offline checks for routing, request records and bounded transient retries."""

from datetime import datetime, timezone
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from scripts.stages.s01_collect.client import ModelClient


class HTTPFailure(Exception):
    def __init__(self, status_code: int, message: str = "request failed") -> None:
        super().__init__(message)
        self.status_code = status_code


def completion(content="Nike"):
    return {
        "id": "chat-test",
        "choices": [{"message": {"content": content, "role": "assistant"}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
    }


class ModelClientTests(unittest.TestCase):
    def make_client(self, **settings):
        self.sdk = Mock()
        self.create = self.sdk.chat.completions.create
        self.create.return_value = completion()
        return ModelClient("secret-test-key", "https://provider.example/v1", "test-model", client=self.sdk, **settings)

    def test_success_preserves_response_and_sends_configured_parameters(self):
        client = self.make_client(temperature=0.7, top_p=0.8, max_tokens=100, model_seed=42)
        response = Mock()
        response.model_dump.return_value = completion()
        self.create.return_value = response
        with patch("scripts.stages.s01_collect.client.time.perf_counter", side_effect=[10.0, 10.75]):
            result = client.query("Choose a shoe.")
        self.create.assert_called_once_with(
            model="test-model",
            messages=[{"role": "user", "content": "Choose a shoe."}],
            temperature=0.7,
            top_p=0.8,
            max_tokens=100,
            seed=42,
        )
        response.model_dump.assert_called_once_with(mode="json")
        self.assertEqual(result["raw_response"], completion())
        self.assertEqual(result["response_text"], "Nike")
        self.assertEqual(result["response_id"], "chat-test")
        self.assertEqual(result["usage"]["total_tokens"], 12)
        self.assertEqual(result["query_error"], "")
        self.assertEqual(result["attempts"], 1)
        self.assertEqual(result["response_time"], 0.75)
        self.assertEqual(datetime.fromisoformat(result["timestamp"]).tzinfo, timezone.utc)

    def test_custom_base_and_timeout_reach_sdk_with_internal_retries_disabled(self):
        sdk = Mock()
        sdk.chat.completions.create.return_value = completion()
        factory = Mock(return_value=sdk)
        fake_openai = SimpleNamespace(
            OpenAI=factory,
            APIConnectionError=ConnectionError,
            APITimeoutError=TimeoutError,
        )
        with patch.dict("sys.modules", {"openai": fake_openai}):
            client = ModelClient("a-key", "http://localhost:9000/v1", "local-model", timeout=12)
        factory.assert_called_once_with(
            api_key="a-key", base_url="http://localhost:9000/v1", timeout=12, max_retries=0
        )
        self.assertEqual(client.query("Hello")["response_text"], "Nike")

    def test_sampling_parameters_can_be_omitted_and_token_parameter_changed(self):
        client = self.make_client(temperature=None, top_p=None, token_parameter="max_completion_tokens")
        client.query("Choose")
        self.assertEqual(self.create.call_args.kwargs, {
            "model": "test-model",
            "messages": [{"role": "user", "content": "Choose"}],
            "max_completion_tokens": 800,
        })

    def test_responses_api_sends_max_output_tokens_and_reads_message_text(self):
        sdk = Mock()
        sdk.responses.create.return_value = {
            "id": "resp-test",
            "output": [
                {"type": "reasoning", "summary": []},
                {"type": "message", "role": "assistant",
                 "content": [{"type": "output_text", "text": "Ni"}, {"type": "output_text", "text": "ke"}]},
            ],
            "usage": {"input_tokens": 10, "output_tokens": 30, "total_tokens": 40,
                      "output_tokens_details": {"reasoning_tokens": 28}},
        }
        client = ModelClient("secret-test-key", "https://provider.example/v1", "test-model", client=sdk,
                             temperature=None, top_p=None, max_tokens=500, openai_api="responses")
        result = client.query("Choose")
        sdk.chat.completions.create.assert_not_called()
        self.assertEqual(sdk.responses.create.call_args.kwargs, {
            "model": "test-model", "input": [{"role": "user", "content": "Choose"}],
            "max_output_tokens": 500, "store": False,
        })
        self.assertEqual(result["response_text"], "Nike")
        self.assertEqual(result["response_id"], "resp-test")
        self.assertEqual(result["usage"], {"prompt_tokens": 10, "completion_tokens": 30, "total_tokens": 40})

    def test_responses_api_is_openai_only_and_rejects_seed(self):
        with self.assertRaises(ValueError):
            ModelClient("k", None, "m", client=Mock(), provider="claude", top_p=None, openai_api="responses")
        with self.assertRaises(ValueError):
            ModelClient("k", None, "m", client=Mock(), model_seed=1, openai_api="responses")
        with self.assertRaises(ValueError):
            ModelClient("k", None, "m", client=Mock(), openai_api="completions")

    def test_missing_sdk_reports_actionable_import_error(self):
        with patch.dict("sys.modules", {"openai": None}):
            with self.assertRaisesRegex(ImportError, "pip install -r requirements.txt"):
                ModelClient("test-key", "https://provider.example/v1", "test-model")

    def test_three_retries_stop_after_four_attempts_with_exponential_backoff(self):
        client = self.make_client()
        self.create.side_effect = HTTPFailure(429)
        with patch("scripts.stages.s01_collect.client.time.sleep") as sleep:
            result = client.query("Choose")
        self.assertEqual(self.create.call_count, 4)
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [1, 2, 4])
        self.assertEqual(result["attempts"], 4)
        self.assertIn("HTTPFailure", result["query_error"])
        self.assertEqual(result["response_text"], "")
        self.assertNotIn("raw_response", result)

    def test_each_transient_error_retries_and_clears_error_on_recovery(self):
        failures = [HTTPFailure(code) for code in (408, 409, 429, 500, 503, 599)]
        failures += [ConnectionError("offline"), TimeoutError("timed out")]
        for failure in failures:
            with self.subTest(failure=failure, status=getattr(failure, "status_code", None)):
                client = self.make_client(retry_delay=0.25)
                self.create.side_effect = [failure, completion("Adidas")]
                with patch("scripts.stages.s01_collect.client.time.sleep") as sleep:
                    result = client.query("Choose")
                self.assertEqual(result["attempts"], 2)
                self.assertEqual(result["response_text"], "Adidas")
                self.assertEqual(result["query_error"], "")
                sleep.assert_called_once_with(0.25)

    def test_bad_requests_and_unexpected_errors_do_not_retry(self):
        failures = [HTTPFailure(code) for code in (400, 401, 403, 404, 422)]
        failures += [RuntimeError("bad client")]
        for failure in failures:
            with self.subTest(failure=failure, status=getattr(failure, "status_code", None)):
                client = self.make_client()
                self.create.side_effect = failure
                with patch("scripts.stages.s01_collect.client.time.sleep") as sleep:
                    result = client.query("Choose")
                self.create.assert_called_once()
                sleep.assert_not_called()
                self.assertEqual(result["attempts"], 1)
                self.assertTrue(result["query_error"])

    def test_zero_retries_and_key_redaction(self):
        client = self.make_client(max_retries=0)
        self.create.side_effect = HTTPFailure(500, "rejected secret-test-key")
        with patch("scripts.stages.s01_collect.client.time.sleep") as sleep:
            result = client.query("Choose")
        self.create.assert_called_once()
        sleep.assert_not_called()
        self.assertNotIn("secret-test-key", result["query_error"])
        self.assertIn("[REDACTED]", result["query_error"])

    def test_malformed_success_keeps_raw_response_without_retry(self):
        client = self.make_client()
        raw = {"id": "malformed", "choices": []}
        self.create.return_value = raw
        with patch("scripts.stages.s01_collect.client.time.sleep") as sleep:
            result = client.query("Choose")
        self.assertEqual(result["raw_response"], raw)
        self.assertTrue(result["query_error"])
        self.assertEqual(result["response_text"], "")
        self.create.assert_called_once()
        sleep.assert_not_called()

    def test_empty_answer_is_left_for_parser(self):
        client = self.make_client()
        self.create.return_value = completion(None)
        result = client.query("Choose")
        self.assertEqual(result["response_text"], "")
        self.assertEqual(result["query_error"], "")
        self.assertIsNone(result["raw_response"]["choices"][0]["message"]["content"])

    def test_keyboard_interrupt_propagates(self):
        client = self.make_client()
        self.create.side_effect = KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            client.query("Choose")

    def test_context_manager_closes_connections_even_on_error(self):
        client = self.make_client()
        with self.assertRaisesRegex(ValueError, "runner error"):
            with client as entered:
                self.assertIs(entered, client)
                raise ValueError("runner error")
        self.sdk.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
