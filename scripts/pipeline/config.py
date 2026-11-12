"""Define command-line options and convert them into validated pipeline settings."""

from __future__ import annotations

import json
from argparse import Namespace
from dataclasses import replace
from pathlib import Path

from scripts.shared.common import PROJECT_ROOT
from scripts.shared.config import build_argument_parser, experiment_configs


MODEL_OVERRIDES = {
    "temperature",
    "top_p",
    "max_tokens",
    "token_parameter",
    "openai_api",
    "model_seed",
    "timeout",
    "max_retries",
    "retry_delay",
    "api_base",
    "api_key_env",
}


def parser():
    """Build the public six-stage pipeline argument parser."""
    result = build_argument_parser()
    result.description = "Six-stage preference pipeline, with isolated analyses for every model."
    result.set_defaults(
        protocol="demo",
        seed=20260907,
        profiles=None,
        prompts_dir=None,
    )
    result.add_argument("--manifest", type=Path, help="Analyze an existing manifest; never makes API calls.")
    result.add_argument("--steps", nargs="+", type=int, choices=range(1, 7), help="Default: 1–6 for a new run, 2–6 with --manifest.")
    result.add_argument("--human-profiles", type=Path, help="Human Choice/Weight CSV; defaults to --profiles (all rows).")
    result.add_argument("--human-choice-column", default="Choice")
    result.add_argument("--model-settings", type=Path, help="JSON object mapping provider:model to request-setting overrides. No secret values.")
    result.add_argument("--analysis-models", nargs="+", help="Analyze only these provider:model labels in the manifest.")
    result.add_argument("--quick-analysis", action="store_true", help="Small analysis budgets for smoke checks, not research results.")
    return result


def resolve_configs(args):
    """Create stage-1 model configs after removing analysis-only arguments."""
    fields = vars(args).copy()
    for name in (
        "manifest",
        "steps",
        "human_profiles",
        "human_choice_column",
        "model_settings",
        "analysis_models",
        "quick_analysis",
    ):
        fields.pop(name)
    if fields["profiles"] is None:
        fields["profiles"] = PROJECT_ROOT / "data/profiles" / f"{args.category}.csv"
    if fields["prompts_dir"] is None:
        category_prompts = PROJECT_ROOT / "prompts" / args.category
        fields["prompts_dir"] = category_prompts if category_prompts.is_dir() else PROJECT_ROOT / "prompts/generic"
    configs = experiment_configs(Namespace(**fields))
    if args.model_settings:
        overrides = json.loads(args.model_settings.read_text())
        labels = {f"{config.provider}:{config.model}" for config in configs}
        if not isinstance(overrides, dict) or set(overrides) - labels:
            raise ValueError("--model-settings must be an object keyed by selected provider:model labels")
        updated = []
        for config in configs:
            values = overrides.get(f"{config.provider}:{config.model}", {})
            if not isinstance(values, dict) or set(values) - MODEL_OVERRIDES:
                raise ValueError(f"Model overrides may only contain {sorted(MODEL_OVERRIDES)}")
            config = replace(config, **values)
            config.validate()
            updated.append(config)
        configs = updated
    if any(config.protocol != "demo" for config in configs):
        raise ValueError("The full pipeline uses --protocol demo; use scripts.stages.s01_collect.stage for paired experiments")
    if any(set(config.prompt_styles) != {"single_choice", "probabilities", "scores"} for config in configs):
        raise ValueError("The full pipeline requires all three prompt styles")
    return configs

