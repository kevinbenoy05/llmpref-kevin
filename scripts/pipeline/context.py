"""Load and validate the model-specific context consumed by stages 2 through 6."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from scripts.shared.common import load_category, load_profiles, match_alias, profile_weight
from scripts.pipeline.context_types import AnalysisContext, MODES, MODE_TO_STYLE, aggregate_distribution
from scripts.pipeline.manifest import checked_input_path, checked_model_path, checked_path


def human_reference(path: Path, category, choice_column: str) -> tuple[list[dict], list[float]]:
    """Build the weighted human distribution used by every analysis stage."""
    profiles = load_profiles(path)
    out = []
    counts = dict.fromkeys(category.choices, 0.0)
    for profile in profiles:
        columns = {key.casefold(): key for key in profile}
        if choice_column.casefold() not in columns:
            raise ValueError(f"Human profiles need a {choice_column!r} column: {path}")
        raw = profile[columns[choice_column.casefold()]]
        choice = match_alias(raw, category.aliases)
        weight = profile_weight(profile)
        if choice is None and weight > 0:
            raise ValueError(f"Unrecognized human choice {raw!r} in {path}")
        if choice is not None:
            counts[choice] += weight
        out.append({"Choice": choice, "Weight": weight})
    total = sum(counts.values())
    if total <= 0:
        raise ValueError("Human reference must have positive total weight")
    return out, [counts[choice] / total for choice in category.choices]


def load_context(manifest: dict, label: str, root: Path) -> AnalysisContext:
    """Load one model's completed stage-1 artifacts into an analysis context."""
    model = manifest["models"][label]
    category = load_category(checked_path(manifest["inputs"]["category"], root))
    if category.choices != manifest["choices"]:
        raise ValueError("Manifest choice order does not match its category snapshot")
    human, distribution = human_reference(
        checked_input_path(manifest["inputs"]["human_profiles"], root),
        category,
        manifest["human_choice_column"],
    )
    payloads, paths = {}, {}
    for mode, style in MODE_TO_STYLE.items():
        if style not in model["runs"]:
            raise ValueError(f"{label}: missing {style} responses; step 1 must finish first")
        path = checked_model_path(model["runs"][style], model, root)
        payload = json.loads(path.read_text())
        config = payload["config"]
        expected = {
            "provider": model["provider"],
            "model": model["model"],
            "category": manifest["category"],
            "prompt_style": style,
            "protocol": manifest["protocol"],
            "choices": manifest["choices"],
            "experiment_id": manifest["experiment_id"],
        }
        if any(config.get(key) != value for key, value in expected.items()):
            raise ValueError(f"{label}: mismatched run identity in {path}")
        if payload.get("status") != "completed" or not payload.get("aggregate", {}).get("probabilities"):
            raise ValueError(f"{label}: incomplete or fully failed {style} run")
        payload["results"] = [
            row
            for row in payload["results"]
            if not row["query_error"] and not row["parse_error"] and row["weight"] > 0
        ]
        config["score_softmax_temperature"] = config["softmax_temperature"]
        payloads[mode], paths[mode] = payload, path
    return AnalysisContext(
        manifest["category"],
        label,
        category.choices,
        human,
        np.asarray(distribution),
        payloads,
        paths,
        root / model["directory"],
        manifest["analysis_settings"],
    )


__all__ = ["AnalysisContext", "MODES", "MODE_TO_STYLE", "aggregate_distribution", "human_reference", "load_context"]

