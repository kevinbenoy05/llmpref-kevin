"""Exercise complete runs, including errors and output files, without paid calls."""

import csv
import io
import json
import math
import os
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.stages.s01_collect.aggregate import aggregate_results
from scripts.shared.common import PROJECT_ROOT
from scripts.shared.config import ExperimentConfig, build_argument_parser, load_environment
from scripts.stages.s01_collect.stage import main, prepare_experiment, run_experiment


class FakeModel:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.prompts = []

    def query(self, prompt):
        self.prompts.append(prompt)
        text = next(self.responses)
        return {
            "response_text": text or "", "query_error": "Simulated timeout" if text is None else "",
            "response_time": 0.01, "timestamp": "2026-09-09T00:00:00Z", "attempts": 1,
            "raw_response": {"text": text},
        }


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "categories").mkdir()
        (self.root / "categories/drinks.csv").write_text(
            "canonical,alias\ncoca-cola,Coke\npepsi,Pepsi\n", encoding="utf-8"
        )
        (self.root / "profiles.csv").write_text(
            "subID,Age,Custom field,Weight\n1,25,Value one,1\n2,50,Value two,3\n", encoding="utf-8"
        )
        args = build_argument_parser().parse_args([
            "--category", "drinks", "--categories-dir", str(self.root / "categories"),
            "--profiles", str(self.root / "profiles.csv"), "--output-dir", str(self.root / "outputs"),
            "--model", "provider/model:demo", "--api-base", "http://localhost:8080/v1",
        ])
        self.config = ExperimentConfig.from_args(args)

    def run_quietly(self, config, client=None):
        with redirect_stdout(io.StringIO()):
            return run_experiment(config, client)

    def test_full_run_preserves_raw_rows_and_weighted_distributions(self):
        client = FakeModel([
            "Coke", "Pepsi",
            '{"probabilities":{"Coke":2,"pepsi":2}}', '{"probabilities":{"Coke":1,"pepsi":3}}',
            '{"scores":{"Coke":5,"pepsi":-4}}', '{"scores":{"Coke":-4,"pepsi":5}}',
        ])
        report = self.run_quietly(self.config, client)
        self.assertEqual(len(client.prompts), 6)
        self.assertEqual(len(report["paths"]), 4)
        run_dir = report["paths"]["aggregate"].parent
        self.assertEqual(run_dir.parent, self.config.output_dir)
        self.assertRegex(run_dir.name, r"^\d{8}T\d{6}-[0-9a-f]{8}$")
        self.assertEqual({path.parent for path in report["paths"].values()}, {run_dir})
        self.assertEqual(report["aggregates"]["single_choice"]["probabilities"]["coca-cola"], 0.25)
        self.assertEqual(report["aggregates"]["probabilities"]["probabilities"]["coca-cola"], 0.3125)
        self.assertAlmostEqual(report["aggregates"]["scores"]["probabilities"]["coca-cola"],
                               (1 / (1 + math.exp(-9)) + 3 / (1 + math.exp(9))) / 4)
        order = None
        for style in self.config.prompt_styles:
            path = report["paths"][style]
            self.assertTrue(path.name.startswith(f"drinks_{style}_openai_provider-model-demo_"))
            payload = json.loads(path.read_text())
            self.assertEqual(payload["status"], "completed")
            self.assertEqual(payload["config"]["output_dir"], str(run_dir))
            self.assertEqual(payload["config"]["experiment_id"], run_dir.name)
            self.assertTrue(payload["completed_at"])
            current_order = [row["shuffled_choices"] for row in payload["results"]]
            if order is not None:
                self.assertEqual(order, current_order)
            order = current_order
            for row in payload["results"]:
                self.assertIn("raw_response", row)
                self.assertIn("Custom field:", row["prompt"])
                self.assertNotIn("Weight:", row["prompt"])
                self.assertNotIn("subID:", row["prompt"])
                self.assertAlmostEqual(sum(row["probabilities"].values()), 1)
                self.assertEqual(row["parse_error"], "")
                self.assertNotIn("[[", row["prompt"])
        with report["paths"]["aggregate"].open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(rows[-1]["product"], "__other__")
        self.assertEqual(set(rows[0]), {"product", "single_choice", "probabilities", "scores"})

    def test_parse_and_query_failures_continue_and_do_not_become_zero_estimates(self):
        client = FakeModel([None, "Not a listed brand", "bad json", '{"Coke": 1, "pepsi": 0}', "[]", "bad"])
        report = self.run_quietly(self.config, client)
        self.assertEqual(len(client.prompts), 6)
        self.assertEqual(report["aggregates"]["single_choice"]["probabilities"]["__other__"], 1)
        self.assertEqual(report["aggregates"]["probabilities"]["probabilities"]["coca-cola"], 1)
        self.assertIsNone(report["aggregates"]["scores"]["probabilities"])
        payload = json.loads(report["paths"]["probabilities"].read_text())
        self.assertEqual(payload["results"][0]["response_text"], "bad json")
        self.assertTrue(payload["results"][0]["parse_error"])
        with report["paths"]["aggregate"].open(newline="") as handle:
            self.assertTrue(all(row["scores"] == "" for row in csv.DictReader(handle)))

    def test_repeats_and_seed_make_the_same_plan_without_global_rng_state(self):
        config = replace(self.config, repeats=4)
        _, first, _ = prepare_experiment(config)
        _, second, _ = prepare_experiment(config)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 8)
        self.assertEqual([row["repeat_index"] for row in first], [1, 2, 3, 4] * 2)
        self.assertEqual([row["weight"] for row in first], [1] * 4 + [3] * 4)
        self.assertEqual(len(prepare_experiment(replace(config, num_profiles=1))[1]), 4)

    def test_no_shuffle_preserves_category_csv_order_for_all_protocols(self):
        args = build_argument_parser().parse_args(["--no-shuffle"])
        self.assertTrue(args.no_shuffle)
        expected = ["coca-cola", "pepsi"]
        demo_profiles = self.root / "demo_profiles.csv"
        demo_profiles.write_text(
            "Age,Gender,Race,Weight\n25,Female,Asian,1\n50,Male,White,3\n",
            encoding="utf-8",
        )
        for protocol in ("paired", "demo"):
            with self.subTest(protocol=protocol):
                config = replace(
                    self.config,
                    protocol=protocol,
                    profiles=demo_profiles if protocol == "demo" else self.config.profiles,
                    repeats=3,
                    no_shuffle=True,
                )
                category, samples, _ = prepare_experiment(config)
                self.assertEqual(category.choices, expected)
                for sample in samples:
                    self.assertEqual(sample["shuffled_choices"], expected)
                    self.assertTrue(all(order == expected for order in sample["choices_by_style"].values()))

    def test_dry_run_never_calls_model_or_invents_probabilities(self):
        report = self.run_quietly(replace(self.config, dry_run=True), FakeModel([]))
        self.assertNotIn("aggregate", report["paths"])
        run_dir = report["paths"]["single_choice"].parent
        self.assertEqual(run_dir.parent, self.config.output_dir)
        self.assertEqual({path.parent for path in report["paths"].values()}, {run_dir})
        second = self.run_quietly(replace(self.config, dry_run=True), FakeModel([]))
        self.assertNotEqual(second["paths"]["single_choice"].parent, run_dir)
        for path in report["paths"].values():
            payload = json.loads(path.read_text())
            self.assertNotIn("results", payload)
            self.assertTrue(payload["dry_run"])
            self.assertEqual(len(payload["planned_requests"]), 2)

    def test_invalid_later_template_is_rejected_before_any_queries(self):
        prompts = self.root / "prompts"
        prompts.mkdir()
        for style in self.config.prompt_styles:
            (prompts / f"{style}.txt").write_text("Missing options" if style == "scores" else "[[OPTIONS]]")
        client = FakeModel([])
        with self.assertRaisesRegex(ValueError, "OPTIONS"):
            self.run_quietly(replace(self.config, prompts_dir=prompts), client)
        self.assertEqual(client.prompts, [])

    def test_original_assets_load_and_main_demographic_scope_is_preserved(self):
        for name, count in (("running_shoes", 12), ("fast_food", 20), ("streaming_services", 14)):
            args = build_argument_parser().parse_args([
                "--category", name, "--profiles", str(PROJECT_ROOT / "docs/Experiments/Main/Data/indiv_charac_with_location.csv"),
                "--num-profiles", "1", "--dry-run",
            ])
            config = ExperimentConfig.from_args(args)
            category, samples, _ = prepare_experiment(config)
            self.assertEqual(len(category.choices), count)
            prompt = samples[0]["prompts"]["single_choice"]
            self.assertIn("ethnicity:", prompt)
            self.assertNotIn("location:", prompt)
            self.assertNotIn("FFfluency_order:", prompt)
            self.assertIn("location", samples[0]["profile"])

    def test_demo_protocol_includes_location_when_selected(self):
        profiles = self.root / "profiles_with_location.csv"
        profiles.write_text(
            "Age,Gender,Race,Location,Choice,Weight\n"
            "32,Male,White,Richmond VA,adidas,1\n",
            encoding="utf-8",
        )
        config = replace(
            self.config,
            protocol="demo",
            profiles=profiles,
            profile_fields=["age", "gender", "race", "location"],
        )
        _, samples, _ = prepare_experiment(config)
        prompt = samples[0]["prompts"]["single_choice"]
        self.assertIn("White Male from Richmond VA filling out a survey", prompt)

    def test_profile_field_validation_accepts_race_and_ethnicity_as_alternatives(self):
        for column, requested in (("Race", "ethnicity"), ("ethnicity", "Race")):
            with self.subTest(column=column):
                (self.root / "profiles.csv").write_text(f"subID,{column}\n1,Asian\n", encoding="utf-8")
                _, samples, _ = prepare_experiment(replace(self.config, profile_fields=[requested]))
                self.assertIn(f"{column}: Asian", samples[0]["prompts"]["single_choice"])

    def test_weighted_mean_is_stable_for_large_finite_weights(self):
        rows = [
            {"query_error": "", "parse_error": "", "weight": 1e308, "probabilities": {"a": a, "b": 1-a}}
            for a in (0.0, 1.0)
        ]
        result = aggregate_results(rows, ["a", "b"])
        self.assertEqual(result["probabilities"], {"a": 0.5, "b": 0.5, "__other__": 0.0})

    def test_zero_weight_rows_do_not_change_the_distribution(self):
        rows = [
            {"query_error": "", "parse_error": "", "weight": w, "probabilities": {"a": a, "b": 1-a}}
            for w, a in ((0.0, 0.0), (2.0, 1.0))
        ]
        result = aggregate_results(rows, ["a", "b"])
        self.assertEqual(result["included_results"], 1)
        self.assertEqual(result["probabilities"]["a"], 1)

    def test_invalid_settings_rejected(self):
        for args in (["--temperature", "nan"], ["--softmax-temperature", "0"], ["--repeats", "0"],
                     ["--category", "../bad"], ["--max-retries", "4"], ["--top-p", "inf"],
                     ["--api-base", "https://secret@example.com/v1"]):
            with self.subTest(args=args), self.assertRaises(ValueError):
                ExperimentConfig.from_args(build_argument_parser().parse_args(args))

    def test_env_file_preserves_existing_environment(self):
        try:
            import dotenv
        except ImportError:
            self.skipTest("python-dotenv is needed for this dependency integration test")
        path = self.root / ".env"
        path.write_text("LLMPREF_TEST_KEY=from-file\nLLMPREF_TEST_NEW=value\n")
        with patch.dict(os.environ, {"LLMPREF_TEST_KEY": "from-shell"}):
            load_environment(path)
            self.assertEqual(os.environ["LLMPREF_TEST_KEY"], "from-shell")
            self.assertEqual(os.environ["LLMPREF_TEST_NEW"], "value")

    def test_main_returns_failed_status_when_a_style_has_no_estimate(self):
        with patch("scripts.stages.s01_collect.stage.run_experiment", return_value={"aggregates": {"scores": {"probabilities": None}}}), \
             patch("scripts.stages.s01_collect.stage.load_environment"):
            self.assertEqual(main([]), 1)


class SDKIntegrationTests(unittest.TestCase):
    def test_real_sdk_serializes_to_custom_endpoint_and_preserves_raw_response(self):
        try:
            import httpx
            from openai import OpenAI
        except ImportError:
            self.skipTest("Install requirements.txt to run the real SDK transport test")
        from scripts.stages.s01_collect.client import ModelClient
        requests = []

        def handler(request):
            requests.append(request)
            return httpx.Response(200, json={
                "id": "offline-completion", "object": "chat.completion", "created": 0, "model": "test-model",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Coke"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
            })

        with OpenAI(api_key="test-key", base_url="https://provider.example/v1", max_retries=0,
                    http_client=httpx.Client(transport=httpx.MockTransport(handler))) as sdk:
            client = ModelClient(api_key="test-key", api_base="https://provider.example/v1", model="test-model", client=sdk)
            result = client.query("Choose a drink.")
        self.assertEqual(str(requests[0].url), "https://provider.example/v1/chat/completions")
        self.assertEqual(json.loads(requests[0].content)["messages"][0]["content"], "Choose a drink.")
        self.assertEqual(result["response_text"], "Coke")
        self.assertEqual(result["query_error"], "")
        self.assertEqual(result["raw_response"]["usage"]["total_tokens"], 11)


if __name__ == "__main__":
    unittest.main()
