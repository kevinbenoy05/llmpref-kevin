import json
import math
import unittest

from scripts.shared.common import Category, normalize_text
from scripts.stages.s01_collect.parser import parse_response


class ParserTests(unittest.TestCase):
    def setUp(self):
        self.category = Category(
            ["Coca-Cola", "Pepsi"],
            {normalize_text(name): canonical for name, canonical in [
                ("Coca-Cola", "Coca-Cola"), ("Coke", "Coca-Cola"), ("Pepsi", "Pepsi"),
            ]},
        )

    def parse(self, style, response, temperature=1.0):
        return parse_response(style, response, self.category, temperature)

    def assert_distribution(self, result):
        self.assertEqual(result["parse_error"], "")
        self.assertEqual(set(result["probabilities"]), {"Coca-Cola", "Pepsi", "__other__"})
        self.assertAlmostEqual(math.fsum(result["probabilities"].values()), 1.0)
        self.assertTrue(all(math.isfinite(value) and value >= 0 for value in result["probabilities"].values()))

    def test_single_choice_aliases_raw_json_and_fenced(self):
        for response in ["ＣＯＫＥ!", '"coke"', '{"choice": "COKE"}', '```json\n"Coke"\n```']:
            with self.subTest(response=response):
                result = self.parse("single_choice", response)
                self.assert_distribution(result)
                self.assertEqual(result["probabilities"], {"Coca-Cola": 1.0, "Pepsi": 0.0, "__other__": 0.0})
                self.assertEqual(result["top_choice"], "Coca-Cola")

    def test_unknown_answers_and_prose_are_not_substring_matched(self):
        for response in ["Sprite", "I prefer Coke to Pepsi", "Coke or Pepsi"]:
            with self.subTest(response=response):
                result = self.parse("single_choice", response)
                self.assert_distribution(result)
                self.assertEqual(result["top_choice"], "__other__")
                self.assertEqual(result["unmatched_options"], [response])

    def test_invalid_single_choice_is_an_error_record(self):
        for response in ["", None, "[]", '["Coke", "Pepsi"]', "null", "2", '""', "{}", '{"choice": ["Coke"]}', '{"choice": "Coke", "choice": "Pepsi"}']:
            with self.subTest(response=response):
                result = self.parse("single_choice", response)
                self.assertTrue(result["parse_error"])
                self.assertEqual(result["probabilities"], {})
                self.assertIsNone(result["top_choice"])

    def test_probability_normalization_aliases_and_unknown_pooling(self):
        result = self.parse("probabilities", '{"probabilities": {"Coke": 2, "Pepsi": 3, "Sprite": 4, "Fanta": 1}}')
        self.assert_distribution(result)
        self.assertEqual(result["probabilities"], {"Coca-Cola": 0.2, "Pepsi": 0.3, "__other__": 0.5})
        self.assertEqual(result["unmatched_options"], ["Sprite", "Fanta"])

    def test_large_probability_weights_do_not_overflow(self):
        result = self.parse("probabilities", '{"Coke": 1e308, "Pepsi": 1e308}')
        self.assert_distribution(result)
        self.assertEqual(result["probabilities"]["Coca-Cola"], 0.5)

    def test_invalid_probabilities_are_rejected(self):
        bad_responses = [
            '{"Coke": 1}', '{"Coke": 0, "Pepsi": 0}',
            '{"Coke": -1, "Pepsi": 2}', '{"Coke": true, "Pepsi": 1}',
            '{"Coke": "0.5", "Pepsi": 0.5}', '{"Coke": NaN, "Pepsi": 1}',
            '{"Coke": Infinity, "Pepsi": 1}', '{"Coke": 1e309, "Pepsi": 1}',
            '{"Coke": 1, "Coke": 2, "Pepsi": 1}',
            '{"Coke": 1, "Coca-Cola": 2, "Pepsi": 1}',
            '{"Coke": 1, "Pepsi": 1, "Sprite": 2, "SPRITE": 3}',
            '[{"Coke": 1, "Pepsi": 1}]', "Here are the probabilities: {}", "{}",
        ]
        for response in bad_responses:
            with self.subTest(response=response):
                result = self.parse("probabilities", response)
                self.assertTrue(result["parse_error"])
                self.assertEqual(result["probabilities"], {})

    def test_softmax_known_formula_and_no_phantom_other_mass(self):
        result = self.parse("scores", '{"scores": {"Coke": -2, "Pepsi": -3}}')
        self.assert_distribution(result)
        self.assertAlmostEqual(result["probabilities"]["Coca-Cola"], 1 / (1 + math.exp(-1)))
        self.assertEqual(result["probabilities"]["__other__"], 0)
        self.assertEqual(result["scores"], {"Coca-Cola": -2, "Pepsi": -3})

    def test_softmax_unknown_options_are_transformed_before_pooling(self):
        result = self.parse("scores", '{"Coke": 2, "Pepsi": 2, "Sprite": 2, "Fanta": 2}')
        self.assert_distribution(result)
        self.assertEqual(result["probabilities"], {"Coca-Cola": 0.25, "Pepsi": 0.25, "__other__": 0.5})

    def test_softmax_temperature_and_tiny_temperature_are_stable(self):
        response = '{"Coke": 5, "Pepsi": -4}'
        tiny = self.parse("scores", response, 5e-324)
        self.assert_distribution(tiny)
        self.assertEqual(tiny["probabilities"]["Coca-Cola"], 1)
        warm = self.parse("scores", response, 10)
        cool = self.parse("scores", response, 1)
        self.assertLess(warm["probabilities"]["Coca-Cola"], cool["probabilities"]["Coca-Cola"])

    def test_scores_and_temperatures_validate_ranges(self):
        for value in [6, -6, 10, True, "3", None]:
            with self.subTest(value=value):
                result = self.parse("scores", json.dumps({"Coke": value, "Pepsi": 5}))
                self.assertTrue(result["parse_error"])
        for value in [-5, 0, 5]:
            with self.subTest(value=value):
                self.assertFalse(self.parse("scores", json.dumps({"Coke": value, "Pepsi": 5}))["parse_error"])
        for temperature in [0, -1, float("inf"), float("nan"), True]:
            with self.subTest(temperature=temperature):
                self.assertTrue(self.parse("scores", '{"Coke": 3, "Pepsi": 5}', temperature)["parse_error"])

    def test_malformed_or_deeply_nested_json_does_not_crash(self):
        for response in ['{"Coke":', "[" * 2000 + "]" * 2000, '```json\n{"Coke": 1}\n']:
            with self.subTest(response=response[:50]):
                self.assertTrue(self.parse("probabilities", response)["parse_error"])


if __name__ == "__main__":
    unittest.main()
