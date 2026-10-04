import json
from pathlib import Path
import tempfile
import unittest

from scripts.common import (
    PROJECT_ROOT, build_prompt, filename_slug, load_category, load_profiles,
    match_alias, normalize_text, profile_weight, utc_timestamp, write_json,
)


class CsvTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / "input.csv"

    def csv(self, text):
        self.path.write_text(text, encoding="utf-8")
        return self.path

    def test_alias_headers_order_canonical_spelling_and_self_alias(self):
        category = load_category(self.csv(
            "alias,canonical\nCoke,Coca-Cola\nPepsi Cola,Pepsi\nCOCA COLA,Coca-Cola\n"
        ))
        self.assertEqual(category.choices, ["Coca-Cola", "Pepsi"])
        self.assertEqual(match_alias("  ＣＯＫＥ!! ", category.aliases), "Coca-Cola")
        self.assertEqual(match_alias("coca—cola", category.aliases), "Coca-Cola")
        self.assertEqual(match_alias("pepsi", category.aliases), "Pepsi")
        self.assertIsNone(match_alias("I choose Coke", category.aliases))

    def test_all_existing_category_alias_tables_load(self):
        directory = PROJECT_ROOT / "docs/Experiments/Main/Data/canonical aliases"
        expected_sizes = {
            "fastfood_fixed20.csv": 20,
            "runningshoes_fixed12.csv": 12,
            "streaming_fixed14.csv": 14,
        }
        for filename, size in expected_sizes.items():
            with self.subTest(filename=filename):
                category = load_category(directory / filename)
                self.assertEqual(len(category.choices), size)
                for choice in category.choices:
                    self.assertEqual(match_alias(choice, category.aliases), choice)

    def test_ambiguous_and_invalid_categories_fail(self):
        invalid = [
            "canonical,alias\nNike,brand\nAdidas,BRAND\n",
            "canonical,alias\nNike,Adidas\nAdidas,Adidas\n",
            "canonical,alias\nNike,Nike\nnike,nike\n",
            "canonical,alias\n__other__,unknown\n",
            "canonical,alias\nNike,__other__\n",
            "canonical,alias\n,Nike\n",
            "canonical,alias\nNike,\n",
            "canonical,alias\n",
            "canonical,alias\nNike,nike,extra\n",
            "canonical,canonical\nNike,Nike\n",
            "option\nNike\n",
        ]
        for csv_text in invalid:
            with self.subTest(csv_text=csv_text), self.assertRaises(ValueError):
                load_category(self.csv(csv_text))

    def test_profile_csv_retains_arbitrary_fields_and_validates_weights(self):
        profiles = load_profiles(self.csv("subID,Age,Hobby,Weight\n1,24,Running,2.5\n2,31,,0\n"))
        self.assertEqual(profiles[0]["Hobby"], "Running")
        self.assertEqual(profile_weight(profiles[0]), 2.5)
        self.assertEqual(profile_weight(profiles[1]), 0)
        self.assertEqual(profile_weight({"Age": "24"}), 1)
        for value in ["", "NaN", "Infinity", "-1", "abc"]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                load_profiles(self.csv(f"Age,Weight\n24,{value}\n"))

    def test_duplicate_or_ragged_profile_csv_fails(self):
        for csv_text in ["Age,age\n24,25\n", "Age,Gender\n24\n", "Age\n24,extra\n", "Age\n"]:
            with self.subTest(csv_text=csv_text), self.assertRaises(ValueError):
                load_profiles(self.csv(csv_text))

    def test_malformed_quotes_give_value_error_with_file_context(self):
        for csv_text in ['Age,Gender\n24,"Female\n', '"Age,Gender\n24,Female\n']:
            with self.subTest(csv_text=csv_text), self.assertRaisesRegex(ValueError, "Malformed CSV.*input.csv"):
                load_profiles(self.csv(csv_text))


class PromptTests(unittest.TestCase):
    def test_default_fields_and_literal_json(self):
        prompt = build_prompt(
            'Choose in [[CATEGORY]]:\n[[OPTIONS]]\nReturn {"choice": "brand"}.',
            "shoes", ["Adidas", "Nike"],
            {"subID": "1", "Age": "24", "Race": "Asian", "Region": "West", "Weight": "2"},
        )
        self.assertIn("Imagine you are a person filling out a survey", prompt)
        self.assertIn("Age: 24", prompt)
        self.assertIn("Region: West", prompt)
        self.assertNotIn("Weight:", prompt)
        self.assertNotIn("subID:", prompt)
        self.assertIn('- Adidas\n- Nike', prompt)
        self.assertIn('Return {"choice": "brand"}.', prompt)

    def test_main_fields_use_ethnicity_or_race_without_location(self):
        prompt = build_prompt(
            "[[PROFILE]]\n[[OPTIONS]]", "shoes", ["Nike"],
            {"Age": "24", "Gender": "Female", "Race": "Asian", "Location": "Boston"},
            ["age", "GENDER", "ethnicity"],
        )
        self.assertIn("Race: Asian", prompt)
        self.assertNotIn("Boston", prompt)
        self.assertNotIn("[[", prompt)

    def test_unknown_or_missing_placeholder_is_rejected(self):
        for template in ['Return {"choice": "Nike"}', "[[OPTIONS]] [[AGE]]"]:
            with self.subTest(template=template), self.assertRaises(ValueError):
                build_prompt(template, "shoes", ["Nike"], {})


class UtilityTests(unittest.TestCase):
    def test_normalization_and_safe_filename(self):
        self.assertEqual(normalize_text("  ＮＥＷ—Balance!\t"), "new balance")
        self.assertEqual(filename_slug("provider/model:version"), "provider-model-version")
        self.assertEqual(filename_slug("../.."), "unnamed")
        self.assertTrue(utc_timestamp().endswith("Z"))

    def test_json_writes_unicode_and_preserves_previous_file_on_failure(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "nested/result.json"
            write_json(path, {"name": "Café"})
            original = path.read_text(encoding="utf-8")
            self.assertIn("Café", original)
            self.assertEqual(json.loads(original), {"name": "Café"})
            with self.assertRaises(ValueError):
                write_json(path, {"bad": float("nan")})
            self.assertEqual(path.read_text(encoding="utf-8"), original)
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_atomic_json_supports_long_valid_destination_filename(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / ("r" * 246 + ".json")
            write_json(path, {"saved": True})
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"saved": True})
            self.assertEqual(list(path.parent.iterdir()), [path])


if __name__ == "__main__":
    unittest.main()
