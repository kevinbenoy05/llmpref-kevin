"""Stage 1 strictly parses each elicitation format into respondent distributions."""

from __future__ import annotations

import json
import math
import re
from typing import Any

from scripts.shared.common import Category, OTHER, match_alias, normalize_text


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Build a JSON object while rejecting duplicate keys."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        result[key] = value
    return result


def _invalid_constant(value: str) -> None:
    """Reject JSON constants such as NaN and Infinity."""
    raise ValueError(f"Non-finite JSON number: {value}")


def _load_json(text: str) -> Any:
    """Load strict JSON with duplicate-key and finite-number checks."""
    return json.loads(text, object_pairs_hook=_unique_json_object, parse_constant=_invalid_constant)


def _clean_response(text: str) -> str:
    """Remove one optional JSON code fence and reject empty responses."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Model response is empty or is not text")
    text = text.strip()
    if text.startswith("```"):
        match = re.fullmatch(r"```(?:json)?\s*\n?([\s\S]*?)\s*```", text, re.IGNORECASE)
        if match is None:
            raise ValueError("Malformed JSON code fence")
        text = match.group(1).strip()
        if not text:
            raise ValueError("Model response is empty")
    return text


def _number(value: Any, label: str) -> float:
    """Convert a JSON number to a finite float with a useful error label."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite JSON number")
    try:
        number = float(value)
    except OverflowError as error:
        raise ValueError(f"{label} must be finite") from error
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite")
    return number


def _single_choice(text: str, category: Category) -> dict[str, Any]:
    """Parse one direct-choice answer into a one-hot distribution."""
    # A known raw alias may itself happen to look like a JSON scalar.
    canonical = match_alias(text, category.aliases)
    if canonical is None:
        try:
            answer = _load_json(text)
        except json.JSONDecodeError:
            if text.startswith(("{", "[", '"')):
                raise ValueError("Malformed JSON single-choice response")
            answer = text
        if isinstance(answer, dict):
            if set(answer) != {"choice"}:
                raise ValueError("Single-choice JSON must contain exactly one 'choice' field")
            answer = answer["choice"]
        if not isinstance(answer, str) or not normalize_text(answer):
            raise ValueError("Single-choice response must be one nonempty product name")
        canonical = match_alias(answer, category.aliases)
    else:
        answer = text
    probabilities = dict.fromkeys([*category.choices, OTHER], 0.0)
    probabilities[canonical or OTHER] = 1.0
    result = {"probabilities": probabilities, "top_choice": canonical or OTHER, "parse_error": ""}
    if canonical is None:
        result["unmatched_options"] = [answer]
    return result


def _numeric_entries(
    text: str, style: str, category: Category,
) -> list[tuple[str, str | None, float]]:
    """Parse and validate complete probability or score entries."""
    data = _load_json(text)
    if not isinstance(data, dict) or not data:
        raise ValueError(f"{style} response must be a nonempty JSON object")
    if isinstance(data.get(style), dict):
        if set(data) != {style}:
            raise ValueError(f"Wrapped {style} JSON must contain only the {style!r} field")
        data = data[style]

    entries = []
    seen_names = set()
    seen_choices = set()
    for name, value in data.items():
        normalized = normalize_text(name)
        if not normalized:
            raise ValueError("Product names must not be empty")
        canonical = match_alias(name, category.aliases)
        if normalized in seen_names or (canonical is not None and canonical in seen_choices):
            raise ValueError(f"Duplicate product after alias matching: {name!r}")
        seen_names.add(normalized)
        if canonical is not None:
            seen_choices.add(canonical)
        number = _number(value, f"Value for {name!r}")
        if style == "probabilities" and number < 0:
            raise ValueError(f"Probability for {name!r} must be nonnegative")
        if style == "scores" and not 1 <= number <= 10:
            raise ValueError(f"Score for {name!r} must be between 1 and 10")
        entries.append((name, canonical, number))

    missing = [choice for choice in category.choices if choice not in seen_choices]
    if missing:
        raise ValueError(f"Missing products: {', '.join(missing)}")
    return entries


def _distribution(
    text: str, style: str, category: Category, softmax_temperature: float,
) -> dict[str, Any]:
    """Convert numeric entries into one canonical respondent distribution."""
    entries = _numeric_entries(text, style, category)
    values = [number for _, _, number in entries]
    if style == "scores":
        temperature = _number(softmax_temperature, "Softmax temperature")
        if temperature <= 0:
            raise ValueError("Softmax temperature must be greater than zero")
        maximum = max(values)
        # Subtract before dividing: tiny temperatures then safely underflow to 0.
        masses = [math.exp((value - maximum) / temperature) for value in values]
    else:
        maximum = max(values)
        if maximum <= 0:
            raise ValueError("Probabilities must have positive total mass")
        # Scaling first avoids overflowing when a model returns very large weights.
        masses = [value / maximum for value in values]
    total = math.fsum(masses)
    probabilities = dict.fromkeys([*category.choices, OTHER], 0.0)
    unknown_masses = []
    unmatched = []
    for (name, canonical, _), mass in zip(entries, masses):
        if canonical is None:
            unmatched.append(name)
            unknown_masses.append(mass / total)
        else:
            probabilities[canonical] = mass / total
    probabilities[OTHER] = math.fsum(unknown_masses)
    result = {
        "probabilities": probabilities,
        "top_choice": max(probabilities, key=probabilities.get),
        "parse_error": "",
    }
    if unmatched:
        result["unmatched_options"] = unmatched
    if style == "scores":
        result["scores"] = {canonical or name: number for name, canonical, number in entries}
    return result


def parse_response(
    style: str,
    response_text: str,
    category: Category,
    softmax_temperature: float = 1.0,
) -> dict[str, Any]:
    """Parse one response, returning an error record instead of stopping the run.

    Every successful distribution includes all canonical options and __other__.
    Scores become a probability distribution *before* respondent aggregation.
    Unknown products retain their probability mass under __other__.
    """
    try:
        text = _clean_response(response_text)
        if style == "single_choice":
            return _single_choice(text, category)
        if style in {"probabilities", "scores"}:
            return _distribution(text, style, category, softmax_temperature)
        raise ValueError(f"Unknown prompt style: {style!r}")
    except (ValueError, TypeError, OverflowError, RecursionError) as error:
        return {"probabilities": {}, "top_choice": None, "parse_error": str(error)}
