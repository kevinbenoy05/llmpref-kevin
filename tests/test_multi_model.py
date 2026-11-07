"""Offline provider contracts, actual SDK serialization, and parallel experiments."""

from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import tempfile
from threading import Barrier
import unittest
from unittest.mock import Mock, patch

from scripts.shared.config import build_argument_parser, experiment_configs
from scripts.stages.s01_collect.client import ModelClient, query_models
from scripts.stages.s01_collect.stage import run_experiments


def claude_response():
    return {"id": "msg-test", "type": "message", "role": "assistant", "model": "test-model",
            "content": [{"type": "thinking", "thinking": "private reasoning", "signature": "sig"},
                        {"type": "text", "text": "Ni"}, {"type": "text", "text": "ke"}],
            "stop_reason": "end_turn", "stop_sequence": None,
            "usage": {"input_tokens": 5, "cache_creation_input_tokens": 2,
                      "cache_read_input_tokens": 3, "output_tokens": 2}}


def gemini_response():
    return {"responseId": "gemini-test", "candidates": [{"content": {"role": "model", "parts": [
        {"text": "private reasoning", "thought": True}, {"text": "Ni"}, {"text": "ke"},
    ]}, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 2,
                          "thoughtsTokenCount": 3, "totalTokenCount": 15}}


class ProviderTests(unittest.TestCase):
    def make_client(self, provider, **kwargs):
        sdk = Mock()
        method = sdk.messages.create if provider == "claude" else sdk.models.generate_content
        method.return_value = claude_response() if provider == "claude" else gemini_response()
        return ModelClient("secret", model="test-model", provider=provider, client=sdk, **kwargs), method

    def test_native_methods_return_same_contract_and_exclude_reasoning(self):
        results = []
        for provider in ("claude", "gemini"):
            client, method = self.make_client(provider)
            result = getattr(client, f"query_{provider}")("Choose")
            self.assertEqual(result["response_text"], "Nike")
            self.assertEqual(result["query_error"], "")
            self.assertEqual(result["provider"], provider)
            self.assertEqual(result["usage"]["prompt_tokens"], 10)
            self.assertIn("private reasoning", json.dumps(result["raw_response"]))
            results.append(result)
            if provider == "claude":
                method.assert_called_once_with(model="test-model", messages=[{"role": "user", "content": "Choose"}],
                                               max_tokens=800, temperature=1.0)
            else:
                method.assert_called_once_with(model="test-model", contents="Choose",
                                               config={"max_output_tokens": 800, "temperature": 1.0})
        self.assertEqual(results[0].keys(), results[1].keys())
        self.assertEqual(results[0]["usage"], {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12})
        self.assertEqual(results[1]["usage"], {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})

    def test_gemini_seed_and_sampling(self):
        client, method = self.make_client("gemini", model_seed=42, temperature=None, top_p=0.9)
        client.query("Choose")
        self.assertEqual(method.call_args.kwargs["config"], {"max_output_tokens": 800, "top_p": 0.9, "seed": 42})

    def test_gemini_code_errors_retry_then_clear(self):
        client, method = self.make_client("gemini")
        error = RuntimeError("rate limited secret")
        error.code = 429
        method.side_effect = [error, gemini_response()]
        with patch("scripts.stages.s01_collect.client.time.sleep") as sleep:
            result = client.query("Choose")
        self.assertEqual(result["attempts"], 2)
        self.assertEqual(result["query_error"], "")
        sleep.assert_called_once_with(1)

    def test_blocked_and_tool_only_answers_remain_empty(self):
        for provider, raw in (("gemini", {"promptFeedback": {"blockReason": "SAFETY"}}),
                              ("claude", {"content": [{"type": "tool_use", "name": "tool"}]})):
            client, method = self.make_client(provider)
            method.return_value = raw
            result = client.query("Choose")
            self.assertEqual(result["response_text"], "")
            self.assertEqual(result["query_error"], "")
            self.assertEqual(result["raw_response"], raw)

    def test_malformed_native_text_is_saved_without_retries(self):
        for provider, raw in (("gemini", {"candidates": [{"content": {"parts": [{"text": 3}]}}]}),
                              ("claude", {"content": [{"type": "text", "text": 3}]})):
            client, method = self.make_client(provider)
            method.return_value = raw
            result = client.query("Choose")
            self.assertTrue(result["query_error"])
            self.assertEqual(result["raw_response"], raw)
            method.assert_called_once()

    def test_unsupported_settings_fail_before_request(self):
        for settings in ({"provider": "unknown"}, {"provider": "claude", "model_seed": 1},
                         {"provider": "claude", "temperature": 1.5},
                         {"provider": "claude", "top_p": 0.8},
                         {"provider": "gemini", "token_parameter": "max_completion_tokens"}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                ModelClient("secret", model="test", client=Mock(), **settings)

    def test_parallel_helper_preserves_good_response_when_other_provider_fails(self):
        barrier = Barrier(2, timeout=3)
        claude, call_claude = self.make_client("claude", max_retries=0)
        gemini, call_gemini = self.make_client("gemini", max_retries=0)

        def good(**kwargs):
            barrier.wait()
            return claude_response()

        def bad(**kwargs):
            barrier.wait()
            raise RuntimeError("failed secret")

        call_claude.side_effect, call_gemini.side_effect = good, bad
        results = query_models("Choose", {"first": claude, "second": gemini})
        self.assertEqual(list(results), ["first", "second"])
        self.assertEqual(results["first"]["response_text"], "Nike")
        self.assertIn("[REDACTED]", results["second"]["query_error"])
        self.assertEqual(results["first"].keys() - {"raw_response"}, results["second"].keys())
        claude._client.close.assert_not_called()


class NativeSDKTests(unittest.TestCase):
    def test_real_sdks_serialize_native_requests_and_disable_internal_retries(self):
        try:
            import anthropic
            from google import genai
            import httpx
        except ImportError:
            self.skipTest("Install requirements.txt for native SDK transport checks")
        for provider in ("claude", "gemini"):
            with self.subTest(provider=provider):
                requests = []

                def send(http_client, request, **kwargs):
                    requests.append(request)
                    if len(requests) == 1:
                        body = ({"type": "error", "error": {"type": "rate_limit_error", "message": "slow down"}}
                                if provider == "claude" else {"error": {"code": 429, "message": "slow down", "status": "RESOURCE_EXHAUSTED"}})
                        return httpx.Response(429, json=body, request=request)
                    return httpx.Response(200, json=claude_response() if provider == "claude" else gemini_response(), request=request)

                with patch("httpx.Client.send", autospec=True, side_effect=send), patch("scripts.stages.s01_collect.client.time.sleep") as sleep:
                    with ModelClient("test-key", api_base="https://provider.example", model="test-model",
                                     provider=provider, timeout=12, max_retries=1) as client:
                        result = client.query("Choose")
                self.assertEqual(result["query_error"], "")
                self.assertEqual(result["response_text"], "Nike")
                self.assertEqual(result["attempts"], 2)
                self.assertEqual(len(requests), 2)
                sleep.assert_called_once_with(1)
                body = json.loads(requests[0].content)
                if provider == "claude":
                    self.assertEqual(requests[0].url.path, "/v1/messages")
                    self.assertEqual(requests[0].headers["x-api-key"], "test-key")
                    self.assertEqual(body["messages"][0]["content"], "Choose")
                    self.assertEqual(body["max_tokens"], 800)
                else:
                    self.assertEqual(requests[0].url.path, "/v1beta/models/test-model:generateContent")
                    self.assertEqual(requests[0].headers["x-goog-api-key"], "test-key")
                    self.assertEqual(body["contents"][0]["parts"][0]["text"], "Choose")
                    self.assertEqual(body["generationConfig"]["maxOutputTokens"], 800)
                self.assertEqual(requests[0].extensions["timeout"]["read"], 12)


class MultiExperimentTests(unittest.TestCase):
    def configs(self, *extra):
        return experiment_configs(build_argument_parser().parse_args([
            "--models", "openai:test-a", "claude:test-b", "gemini:test-c", "--num-profiles", "1", *extra,
        ]))

    def test_config_uses_independent_keys_endpoints_and_sampling(self):
        with patch.dict(os.environ, {"OPENAI_BASE_URL": "https://openai.example/v1"}, clear=True):
            configs = self.configs()
        self.assertEqual([c.api_key_env for c in configs], ["OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY"])
        self.assertEqual([c.top_p for c in configs], [1.0, None, None])
        self.assertEqual(configs[0].api_base, "https://openai.example/v1")
        self.assertEqual(configs[1].api_base, "https://api.anthropic.com")

    def test_invalid_multi_settings_rejected(self):
        for args in (["--models", "bad:model"], ["--models", "claude:"],
                     ["--models", "openai:a", "openai:a"], ["--max-workers", "0"],
                     ["--models", "openai:a", "--api-key-env", "SHARED_KEY"]):
            with self.subTest(args=args), self.assertRaises(ValueError):
                experiment_configs(build_argument_parser().parse_args(args))

    def test_concurrent_runs_save_separate_outputs_with_matched_prompts(self):
        barrier = Barrier(3, timeout=3)
        clients = []

        def factory(config):
            client = Mock()
            client.__enter__ = Mock(return_value=client)
            client.__exit__ = Mock()

            def query(prompt):
                barrier.wait()
                return {"response_text": "Nike", "query_error": "", "provider": config.provider, "model": config.model}

            client.query.side_effect = query
            clients.append(client)
            return client

        with tempfile.TemporaryDirectory() as directory, patch("scripts.stages.s01_collect.stage.create_model_client", side_effect=factory), redirect_stdout(io.StringIO()):
            configs = self.configs("--prompt-styles", "single_choice", "--output-dir", directory)
            reports = run_experiments(configs)
            paths = [report["paths"]["single_choice"] for report in reports.values()]
            self.assertEqual(len(set(paths)), 3)
            run_dir = paths[0].parent
            self.assertEqual(run_dir.parent, configs[0].output_dir)
            self.assertEqual({path.parent for report in reports.values() for path in report["paths"].values()}, {run_dir})
            rows = [json.loads(path.read_text())["results"][0] for path in paths]
            self.assertEqual(len({row["prompt"] for row in rows}), 1)
            self.assertEqual({row["provider"] for row in rows}, {"openai", "claude", "gemini"})
        for client in clients:
            client.__exit__.assert_called_once()

    def test_missing_key_fails_before_any_paid_call(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True), patch.object(ModelClient, "query") as query:
            with self.assertRaisesRegex(ValueError, "OPENAI_API_KEY"):
                run_experiments(self.configs("--output-dir", directory))
            query.assert_not_called()

    def test_dry_runs_need_no_clients_and_preserve_each_model(self):
        with tempfile.TemporaryDirectory() as directory, patch("scripts.stages.s01_collect.stage.create_model_client") as factory, redirect_stdout(io.StringIO()):
            reports = run_experiments(self.configs("--dry-run", "--output-dir", directory))
            factory.assert_not_called()
            self.assertEqual(len(reports), 3)
            run_dirs = {path.parent for report in reports.values() for path in report["paths"].values()}
            self.assertEqual(len(run_dirs), 1)
            self.assertEqual(next(iter(run_dirs)).parent, Path(directory).resolve())
            prompts = []
            for report in reports.values():
                self.assertTrue(report["dry_run"])
                self.assertEqual(len(report["paths"]), 3)
                preview = json.loads(report["paths"]["single_choice"].read_text())
                prompts.append(preview["planned_requests"][0]["prompt"])
            self.assertEqual(len(set(prompts)), 1)


if __name__ == "__main__":
    unittest.main()
