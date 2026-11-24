"""Small, standard-library helpers shared by the experiment scripts."""

from __future__ import annotations

import csv
import json
import math
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import re
import tempfile
import unicodedata
import uuid
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OTHER = "__other__"


@dataclass
class Category:
    """Canonical options in CSV order and normalized aliases for those options."""

    choices: list[str]
    aliases: dict[str, str]


def normalize_text(value: str) -> str:
    """Normalize Unicode, case, punctuation, and runs of whitespace for matching."""
    value = unicodedata.normalize("NFKC", value).casefold()
    value = "".join(
        " " if unicodedata.category(character)[0] in {"P", "S"} else character
        for character in value
    )
    return " ".join(value.split())


def match_alias(value: str, aliases: dict[str, str]) -> str | None:
    """Match the complete normalized answer; never search prose for brand names."""
    return aliases.get(normalize_text(value))


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Read a CSV without silently accepting duplicate headers or ragged rows."""
    path = Path(path)
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle, strict=True)
            if not reader.fieldnames:
                raise ValueError(f"CSV has no header: {path}")
            headers = [header.strip() for header in reader.fieldnames]
            normalized_headers = [header.casefold() for header in headers]
            if any(not header for header in headers):
                raise ValueError(f"CSV has an empty column name: {path}")
            if len(set(normalized_headers)) != len(headers):
                raise ValueError(f"CSV has duplicate column names: {path}")
            reader.fieldnames = headers
            rows = []
            for row in reader:
                if None in row or any(value is None for value in row.values()):
                    raise ValueError(f"CSV row {reader.line_num} has the wrong number of fields: {path}")
                cleaned = {key: value.strip() for key, value in row.items()}
                if not any(cleaned.values()):
                    raise ValueError(f"CSV row {reader.line_num} is empty: {path}")
                rows.append(cleaned)
    except csv.Error as error:
        raise ValueError(f"Malformed CSV in {path}: {error}") from error
    if not rows:
        raise ValueError(f"CSV has no data rows: {path}")
    return headers, rows


def load_category(path: Path) -> Category:
    """Load canonical/alias columns in either order and reject ambiguous aliases."""
    headers, rows = _read_csv(path)
    columns = {header.casefold(): header for header in headers}
    if not {"canonical", "alias"}.issubset(columns):
        raise ValueError("Category CSV must contain 'canonical' and 'alias' columns")

    choices: list[str] = []
    aliases: dict[str, str] = {}

    def register(alias: str, canonical: str) -> None:
        """Register one normalized alias while rejecting ambiguous mappings."""
        normalized = normalize_text(alias)
        if not normalized:
            raise ValueError("Category names and aliases must not be empty")
        if normalized == normalize_text(OTHER):
            raise ValueError(f"{OTHER!r} is reserved for out-of-list responses")
        previous = aliases.get(normalized)
        if previous is not None and previous != canonical:
            raise ValueError(
                f"Ambiguous alias {alias!r}: maps to both {previous!r} and {canonical!r}"
            )
        aliases[normalized] = canonical

    # Register canonical names first so an alias cannot steal a later option's name.
    for row in rows:
        canonical = row[columns["canonical"]]
        register(canonical, canonical)
        if canonical not in choices:
            choices.append(canonical)
    for row in rows:
        register(row[columns["alias"]], row[columns["canonical"]])
    return Category(choices=choices, aliases=aliases)


def load_profiles(path: Path) -> list[dict[str, str]]:
    """Load arbitrary profile fields, preserving their original column names."""
    _, rows = _read_csv(path)
    for index, profile in enumerate(rows, start=2):
        try:
            profile_weight(profile)
        except ValueError as error:
            raise ValueError(f"Invalid profile weight on CSV row {index}: {error}") from error
    return rows


def profile_weight(profile: dict[str, str]) -> float:
    """Use Weight when supplied; a missing column gives each respondent weight 1."""
    values = [value for key, value in profile.items() if key.strip().casefold() == "weight"]
    if not values:
        return 1.0
    if len(values) != 1 or isinstance(values[0], bool):
        raise ValueError("Weight must be one finite, nonnegative number")
    try:
        weight = float(values[0])
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("Weight must be a finite, nonnegative number") from error
    if not math.isfinite(weight) or weight < 0:
        raise ValueError("Weight must be a finite, nonnegative number")
    return weight


def build_prompt(
    template: str,
    category: str,
    choices: list[str],
    profile: dict[str, str],
    profile_fields: list[str] | None = None,
) -> str:
    """Insert options and demographics without interpreting literal JSON braces.

    An explicit field list is case-insensitive and treats race and ethnicity as
    alternatives. None includes every available field except IDs and Weight.
    """
    placeholders = set(re.findall(r"\[\[[^\[\]]+\]\]|\{\{[^{}]+\}\}", template))
    if not placeholders & {"[[OPTIONS]]", "{{SHUFFLED_OPTIONS}}"}:
        raise ValueError("Prompt template must contain [[OPTIONS]] or {{SHUFFLED_OPTIONS}}")
    unsupported = placeholders - {"[[OPTIONS]]", "{{SHUFFLED_OPTIONS}}", "[[CATEGORY]]", "[[PROFILE]]", "{{PROFILE_PREFIX}}"}
    if unsupported:
        raise ValueError(f"Unresolved prompt placeholders: {', '.join(sorted(unsupported))}")

    columns = {key.strip().casefold(): key for key in profile}
    if profile_fields is None:
        excluded = {
            "id", "subid", "sub id", "respondentid", "respondent id",
            "participantid", "participant id", "weight",
            "choice", "human choice", "human_choice",
        }
        selected = [key for key in profile if normalize_text(key) not in excluded]
    else:
        selected = []
        for field in profile_fields:
            if normalize_text(field) in {"choice", "human choice"}:
                raise ValueError("Human choice columns cannot be included in model prompts")
            name = field.strip().casefold()
            key = columns.get(name)
            if key is None and name in {"race", "ethnicity"}:
                key = columns.get("ethnicity" if name == "race" else "race")
            if key is not None and key not in selected:
                selected.append(key)

    description = "\n".join(f"{key}: {profile[key]}" for key in selected if profile[key].strip())
    prefix = "Imagine you are a person filling out a survey."
    if description:
        prefix += f" Your profile is:\n{description}"
    options = "\n".join(f"- {choice}" for choice in choices)
    replacements = {
        "[[OPTIONS]]": options,
        "{{SHUFFLED_OPTIONS}}": options,
        "[[CATEGORY]]": category,
        "[[PROFILE]]": description or "No demographic information supplied.",
        "{{PROFILE_PREFIX}}": f"{prefix}\n\n",
    }
    prompt = re.sub(r"\[\[[^\[\]]+\]\]|\{\{[^{}]+\}\}", lambda match: replacements[match.group()], template)
    if not placeholders & {"[[PROFILE]]", "{{PROFILE_PREFIX}}"}:
        prompt = f"{prefix}\n\n{prompt}"
    return prompt


def new_experiment_id() -> str:
    """Name an experiment directory with a UTC timestamp and collision-resistant suffix."""
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:8]


def utc_timestamp() -> str:
    """Return an ISO 8601 UTC timestamp, including subsecond precision."""
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def filename_slug(value: str) -> str:
    """Produce a readable path component from category names or provider/model IDs."""
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", unicodedata.normalize("NFKC", value))
    return slug.strip(".-_")[:100] or "unnamed"


def write_json(path: Path, payload: Any) -> None:
    """Atomically write UTF-8 JSON so an interrupted save cannot corrupt a prior file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent,
            prefix=".result-", suffix=".tmp", delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
