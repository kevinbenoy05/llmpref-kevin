"""Command-line settings and validation, kept separate from the experiment loop."""

import argparse
import math
import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from .common import PROJECT_ROOT
from scripts.stages.s01_collect.client import PROVIDERS, PROVIDER_DEFAULTS, validate_provider_settings


PROMPT_STYLES = ("single_choice", "probabilities", "scores")


def optional_float(value: str) -> float | None:
    """Some providers require sampling parameters to be omitted entirely."""
    if value.lower() == "none":
        return None
    try:
        return float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected a number or 'none'.") from exc


def build_argument_parser() -> argparse.ArgumentParser:
    """Build the shared collection options used by stage 1 and the pipeline."""
    parser = argparse.ArgumentParser(description="Simulate weighted product preferences with an LLM.")
    parser.add_argument("--category", default="running_shoes", help="CSV stem in --categories-dir.")
    parser.add_argument("--protocol", choices=("paired", "demo"), default="paired",
                        help="paired preserves LightAssets; demo uses demo prompts, per-style shuffles and score aggregation.")
    model_group = parser.add_mutually_exclusive_group()
    model_group.add_argument("--model", help="Model identifier; defaults to the provider's MODEL environment variable.")
    model_group.add_argument("--models", nargs="+", metavar="PROVIDER:MODEL", help="Run multiple models concurrently, e.g. openai:gpt-4o-mini claude:MODEL gemini:MODEL.")
    parser.add_argument("--provider", choices=PROVIDERS, default="openai", help="Provider for a single --model.")
    parser.add_argument("--max-workers", type=int, default=3, help="Maximum concurrent models with --models.")
    parser.add_argument("--api-base", help="Provider API URL; defaults to its BASE_URL environment variable or native endpoint.")
    parser.add_argument("--profiles", type=Path, default=PROJECT_ROOT / "data/profiles/example_profiles.csv")
    parser.add_argument("--num-profiles", type=int, help="Run the first N profiles; default: all rows.")
    parser.add_argument("--repeats", type=int, default=1, help="Responses per profile per prompt style.")
    parser.add_argument("--seed", type=int, default=123, help="Seed for local option shuffling.")
    parser.add_argument("--no-shuffle", action="store_true",
                        help="Keep options in category CSV order instead of shuffling them.")
    parser.add_argument("--model-seed", type=int, help="Optional provider seed; support is provider-dependent.")
    parser.add_argument("--temperature", type=optional_float, default=1.0, help="0–2 or 'none' to omit.")
    parser.add_argument("--top-p", type=optional_float, default=argparse.SUPPRESS, help="0–1 or 'none'; default 1 for OpenAI, omitted for Claude/Gemini.")
    parser.add_argument("--max-tokens", type=int, default=800)
    parser.add_argument("--token-parameter", choices=("max_tokens", "max_completion_tokens"), default="max_tokens")
    parser.add_argument("--openai-api", choices=("chat", "responses"), default="chat",
                        help="OpenAI endpoint: Chat Completions (default) or the Responses API, which *-pro models require.")
    parser.add_argument("--softmax-temperature", type=float, default=1.0, help="Positive score-to-probability temperature.")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs",
                        help="Parent directory for a new timestamped experiment folder (default: outputs).")
    parser.add_argument("--categories-dir", type=Path, default=PROJECT_ROOT / "data/categories")
    parser.add_argument("--prompts-dir", type=Path, default=PROJECT_ROOT / "prompts/generic")
    parser.add_argument("--prompt-styles", nargs="+", choices=PROMPT_STYLES, default=list(PROMPT_STYLES))
    parser.add_argument("--profile-fields", help="Comma-separated columns, or 'all'; metadata is still saved in full.")
    parser.add_argument("--timeout", type=float, default=60.0, help="Request timeout in seconds.")
    parser.add_argument("--max-retries", type=int, default=3, help="Transient retries after the first attempt (0–3).")
    parser.add_argument("--retry-delay", type=float, default=1.0, help="Initial exponential retry delay in seconds.")
    parser.add_argument("--env-file", type=Path, help="Defaults to the project .env; existing environment wins.")
    parser.add_argument("--api-key-env", help="Credential variable; defaults to OPENAI_API_KEY, ANTHROPIC_API_KEY, or GEMINI_API_KEY.")
    parser.add_argument("--dry-run", action="store_true", help="Save rendered prompts without contacting a model.")
    return parser


@dataclass(frozen=True)
class ExperimentConfig:
    """Store one validated model's stage-1 collection configuration."""
    category: str
    model: str
    api_base: str
    profiles: Path
    num_profiles: int | None
    repeats: int
    seed: int
    no_shuffle: bool
    model_seed: int | None
    temperature: float | None
    top_p: float | None
    max_tokens: int
    token_parameter: str
    softmax_temperature: float
    output_dir: Path
    categories_dir: Path
    prompts_dir: Path
    prompt_styles: list[str]
    profile_fields: list[str] | None
    timeout: float
    max_retries: int
    retry_delay: float
    api_key_env: str
    dry_run: bool
    provider: str = "openai"
    openai_api: str = "chat"
    protocol: str = "paired"
    experiment_id: str | None = None

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "ExperimentConfig":
        """Resolve paths, defaults, and provider settings from parsed arguments."""
        values = vars(args).copy()
        values.pop("env_file")
        values.pop("models")
        values.pop("max_workers")
        key_env, model_env, base_env, default_base = PROVIDER_DEFAULTS[args.provider]
        values["model"] = args.model or os.getenv(model_env) or ("gpt-4o-mini" if args.provider == "openai" else "")
        if not values["model"]:
            raise ValueError(f"Provide --model or set {model_env} for {args.provider}.")
        values["api_base"] = args.api_base or os.getenv(base_env) or default_base
        values["api_key_env"] = args.api_key_env or key_env
        values["top_p"] = getattr(args, "top_p", 1.0 if args.provider == "openai" else None)
        for field in ("profiles", "output_dir", "categories_dir", "prompts_dir"):
            values[field] = values[field].expanduser().resolve()
        if args.protocol == "demo" and values["prompts_dir"] == PROJECT_ROOT / "prompts/generic":
            category_prompts = PROJECT_ROOT / "prompts" / args.category
            if category_prompts.is_dir():
                values["prompts_dir"] = category_prompts
        fields = args.profile_fields
        if fields is None:
            # Existing main experiments explicitly use these three demographics.
            original_profiles = {PROJECT_ROOT / folder / filename
                                 for folder in ("Experiments/Main/Data", "docs/Experiments/Main/Data")
                                 for filename in ("indiv_charac.csv", "indiv_charac_with_location.csv")}
            values["profile_fields"] = ["age", "gender", "ethnicity"] if values["profiles"] in original_profiles else None
        elif fields.strip().lower() == "all":
            values["profile_fields"] = None
        else:
            values["profile_fields"] = [field.strip() for field in fields.split(",") if field.strip()]
            if not values["profile_fields"]:
                raise ValueError("--profile-fields needs at least one column, or 'all'.")
        config = cls(**values)
        config.validate()
        return config

    def validate(self) -> None:
        """Reject unsafe or unsupported stage-1 configuration values."""
        validate_provider_settings(self.provider, self.temperature, self.top_p, self.token_parameter, self.model_seed,
                                   self.openai_api)
        if not self.category.strip() or self.category in (".", "..") or "/" in self.category or "\\" in self.category:
            raise ValueError("--category must be a CSV filename stem, without directory separators.")
        if not self.model.strip():
            raise ValueError("--model cannot be blank.")
        url = urlsplit(self.api_base)
        if url.scheme not in ("http", "https") or not url.hostname or url.username or url.password or url.query or url.fragment:
            raise ValueError("--api-base must be an HTTP(S) URL without credentials, a query, or a fragment.")
        for name, value in (("num-profiles", self.num_profiles), ("repeats", self.repeats), ("max-tokens", self.max_tokens)):
            if value is not None and value <= 0:
                raise ValueError(f"--{name} must be a positive integer.")
        for name, value, upper in (("temperature", self.temperature, 2), ("top-p", self.top_p, 1)):
            if value is not None and (not math.isfinite(value) or not 0 <= value <= upper):
                raise ValueError(f"--{name} must be between 0 and {upper}, or 'none'.")
        for name, value in (("timeout", self.timeout), ("softmax-temperature", self.softmax_temperature)):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"--{name} must be finite and positive.")
        if not math.isfinite(self.retry_delay) or self.retry_delay < 0:
            raise ValueError("--retry-delay must be finite and nonnegative.")
        if not 0 <= self.max_retries <= 3:
            raise ValueError("--max-retries must be between 0 and 3.")
        if len(set(self.prompt_styles)) != len(self.prompt_styles):
            raise ValueError("--prompt-styles cannot contain duplicates.")
        if not self.api_key_env.strip():
            raise ValueError("--api-key-env cannot be blank.")


def experiment_configs(args: argparse.Namespace) -> list[ExperimentConfig]:
    """Resolve each provider's independent credentials, endpoint and model."""
    if args.max_workers <= 0:
        raise ValueError("--max-workers must be positive.")
    if not args.models:
        return [ExperimentConfig.from_args(args)]
    if args.api_base or args.api_key_env or args.provider != "openai":
        raise ValueError("With --models, use provider-prefixed IDs and provider-specific environment variables instead of --provider, --api-base or --api-key-env.")
    configs = []
    seen = set()
    for spec in args.models:
        provider, separator, model = spec.partition(":")
        if not separator or provider not in PROVIDERS or not model.strip():
            raise ValueError(f"Invalid model {spec!r}; use openai:MODEL, claude:MODEL or gemini:MODEL.")
        if spec in seen:
            raise ValueError(f"Duplicate model: {spec}")
        seen.add(spec)
        selected = argparse.Namespace(**vars(args))
        selected.provider, selected.model, selected.models = provider, model, None
        configs.append(ExperimentConfig.from_args(selected))
    return configs


def load_environment(env_file: Path | None) -> None:
    """Load credentials without overwriting variables already set by the shell."""
    path = (env_file or PROJECT_ROOT / ".env").expanduser()
    if not path.is_file():
        if env_file is not None:
            raise ValueError(f"Environment file does not exist: {path}")
        return
    try:
        from dotenv import load_dotenv
    except ImportError as exc:
        raise ValueError("Install dependencies with 'python -m pip install -r requirements.txt' to load .env files.") from exc
    load_dotenv(path, override=False)
