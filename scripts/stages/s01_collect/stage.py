"""Stage 1 plans prompts, collects model replies, parses them, and aggregates them."""

import os
import random
import sys
from dataclasses import asdict, replace
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from threading import Event
from datetime import datetime, timezone
from pathlib import Path

# Support direct execution as well as the canonical module command.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from scripts.stages.s01_collect.aggregate import aggregate_results, write_aggregate_csv
from scripts.shared.common import build_prompt, filename_slug, load_category, load_profiles, new_experiment_id, profile_weight, utc_timestamp, write_json
from scripts.shared.config import ExperimentConfig, build_argument_parser, experiment_configs, load_environment
from scripts.stages.s01_collect.client import ModelClient
from scripts.stages.s01_collect.parser import parse_response
from scripts.stages.s01_collect.prompts import build_demo_prompt, aggregate_demo


def prepare_experiment(config: ExperimentConfig) -> tuple:
    """Validate every input and render every prompt before making any paid calls."""
    category_file = config.categories_dir / f"{config.category}.csv"
    if not category_file.is_file():
        available = ", ".join(path.stem for path in sorted(config.categories_dir.glob("*.csv"))) or "none"
        raise ValueError(f"Category CSV not found: {category_file}. Available categories: {available}.")
    category = load_category(category_file)
    profiles = load_profiles(config.profiles)
    if config.num_profiles is not None:
        if config.num_profiles > len(profiles):
            raise ValueError(f"Requested {config.num_profiles} profiles, but the CSV contains {len(profiles)}.")
        profiles = profiles[:config.num_profiles]
    weights = [profile_weight(profile) for profile in profiles]
    if not any(weight > 0 for weight in weights):
        raise ValueError("At least one selected profile must have a positive weight.")
    if config.profile_fields is not None:
        available_fields = {name.casefold() for name in profiles[0]}
        if {"race", "ethnicity"} & available_fields:
            available_fields.update({"race", "ethnicity"})
        missing = [name for name in config.profile_fields if name.casefold() not in available_fields]
        if missing:
            raise ValueError(f"Profile columns not found: {', '.join(missing)}.")

    templates = {}
    for style in config.prompt_styles:
        template_path = config.prompts_dir / f"{style}.txt"
        templates[style] = template_path.read_text(encoding="utf-8")

    # Local RNGs make the plan independent of model execution and retries.
    # Paired runs share an order across styles; demo runs use per-style offsets.
    rng = random.Random(config.seed)
    style_rngs = {style: random.Random(config.seed + index * 1009)
                  for index, style in enumerate(("single_choice", "probabilities", "scores"), start=1)}
    samples = []
    for profile_index, (profile, weight) in enumerate(zip(profiles, weights), start=1):
        for repeat_index in range(1, config.repeats + 1):
            choices = category.choices.copy()
            if not config.no_shuffle:
                rng.shuffle(choices)
            style_choices = {}
            for style in config.prompt_styles:
                order = category.choices.copy() if config.protocol == "demo" else choices.copy()
                if config.protocol == "demo" and not config.no_shuffle:
                    style_rngs[style].shuffle(order)
                style_choices[style] = order
            samples.append({
                "sample_index": len(samples) + 1,
                "profile_index": profile_index,
                "repeat_index": repeat_index,
                "profile": profile,
                "weight": weight,
                "shuffled_choices": choices,
                "choices_by_style": style_choices,
                "prompts": {
                    style: (build_demo_prompt(template, config.category, style_choices[style], profile, style,
                                              config.profile_fields)
                            if config.protocol == "demo" else
                            build_prompt(template, config.category, choices, profile, config.profile_fields))
                    for style, template in templates.items()
                },
            })
    return category, samples, templates


def output_config(config: ExperimentConfig, style: str, choices: list[str], template: str, sample_count: int) -> dict:
    """Describe one prompt style's stage-1 inputs and aggregation policy."""
    settings = {key: str(value) if isinstance(value, Path) else value for key, value in asdict(config).items()}
    settings.update({
        "prompt_style": style,
        "choices": choices,
        "prompt_template": template,
        "profiles_run": sample_count // config.repeats,
        "samples_per_style": sample_count,
        "score_aggregation": ("weighted_average_then_softmax" if config.protocol == "demo"
                              else "softmax_then_weighted_average"),
        "option_order": ("category_csv_order" if config.no_shuffle else
                         "seeded_per_style_profile_and_repeat" if config.protocol == "demo" else
                         "seeded_per_profile_and_repeat_paired_across_styles"),
        "parse_policy": "strict_complete_finite_responses",
    })
    return settings


def create_model_client(config: ExperimentConfig) -> ModelClient:
    """Build the provider client used for paid requests in stage 1."""
    api_key = os.getenv(config.api_key_env, "").strip()
    if not api_key or api_key in ("your-api-key-here", "replace-with-your-api-key"):
        raise ValueError(f"Set {config.api_key_env} in .env or your environment, or use --dry-run.")
    return ModelClient(
        api_key=api_key, api_base=config.api_base, model=config.model, provider=config.provider,
        temperature=config.temperature, top_p=config.top_p, max_tokens=config.max_tokens,
        token_parameter=config.token_parameter, model_seed=config.model_seed, openai_api=config.openai_api,
        timeout=config.timeout, max_retries=config.max_retries, retry_delay=config.retry_delay,
    )


def configure_output(config: ExperimentConfig, experiment_id: str) -> ExperimentConfig:
    """Group standalone outputs; pipeline configs already have an assigned directory."""
    if config.experiment_id is not None:
        return config
    return replace(config, output_dir=config.output_dir / experiment_id, experiment_id=experiment_id)


def run_experiment(config: ExperimentConfig, client=None, stop_event=None) -> dict:
    """An injected client lets tests exercise the complete pipeline without an API."""
    category, samples, templates = prepare_experiment(config)
    config = configure_output(config, new_experiment_id())
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    category_slug, model_slug = filename_slug(config.category), filename_slug(f"{config.provider}_{config.model}")
    config.output_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    aggregates = {}
    print(f"{len(samples)} samples × {len(config.prompt_styles)} styles = {len(samples) * len(config.prompt_styles)} planned requests.")

    if config.dry_run:
        for style in config.prompt_styles:
            path = config.output_dir / f"{category_slug}_{style}_{model_slug}_{timestamp}_preview.json"
            write_json(path, {
                "config": output_config(config, style, category.choices, templates[style], len(samples)),
                "created_at": utc_timestamp(),
                "dry_run": True,
                "planned_requests": [{key: value for key, value in sample.items() if key not in ("prompts", "choices_by_style")}
                                     | {"prompt": sample["prompts"][style], "shuffled_choices": sample["choices_by_style"][style]}
                                     for sample in samples],
            })
            paths[style] = path
            print(f"Saved prompt preview: {path}")
        return {"paths": paths, "aggregates": aggregates, "dry_run": True}

    owns_client = client is None
    if owns_client:
        client = create_model_client(config)
    try:
        for style in config.prompt_styles:
            path = config.output_dir / f"{category_slug}_{style}_{model_slug}_{timestamp}.json"
            payload = {
                "config": output_config(config, style, category.choices, templates[style], len(samples)),
                "started_at": utc_timestamp(), "completed_at": None, "status": "running", "results": [],
            }
            write_json(path, payload)
            for sample in samples:
                if stop_event is not None and stop_event.is_set():
                    raise KeyboardInterrupt()
                prompt = sample["prompts"][style]
                query = client.query(prompt)
                parsed = {"probabilities": {}, "top_choice": None, "parse_error": ""}
                if not query["query_error"]:
                    parsed = parse_response(style, query["response_text"], category, config.softmax_temperature)
                result = {key: value for key, value in sample.items() if key not in ("prompts", "choices_by_style")}
                result["shuffled_choices"] = sample["choices_by_style"][style]
                result.update({"prompt": prompt, **query, **parsed})
                payload["results"].append(result)
                # Checkpoint each response so interrupting a long run retains work.
                write_json(path, payload)
                state = "query error" if result["query_error"] else "parse error" if result["parse_error"] else "ok"
                print(f"[{config.provider}:{config.model} / {style}] {sample['sample_index']}/{len(samples)}: {state}", flush=True)
            aggregate = (aggregate_demo(payload["results"], category.choices, style, config.softmax_temperature)
                         if config.protocol == "demo" else aggregate_results(payload["results"], category.choices))
            aggregates[style] = aggregate
            payload.update({"aggregate": aggregate, "status": "completed", "completed_at": utc_timestamp()})
            write_json(path, payload)
            paths[style] = path
            print(f"Saved results: {path}")
            if aggregate["aggregation_error"]:
                print(f"[{style}] {aggregate['aggregation_error']}", file=sys.stderr)
        aggregate_path = config.output_dir / f"{category_slug}_aggregate_{model_slug}_{timestamp}.csv"
        write_aggregate_csv(aggregate_path, aggregates, category.choices)
        paths["aggregate"] = aggregate_path
        print(f"Saved comparison: {aggregate_path}")
    finally:
        if owns_client:
            client.close()
    return {"paths": paths, "aggregates": aggregates, "dry_run": False}


def run(config: ExperimentConfig, client=None, stop_event=None) -> dict:
    """Expose stage 1 through the same ``run`` boundary as analysis stages."""
    return run_experiment(config, client=client, stop_event=stop_event)


def run_experiments(configs: list[ExperimentConfig], max_workers: int = 3, result_callback=None) -> dict:
    """Run models concurrently, with independent files and matched seeded prompts."""
    if max_workers <= 0:
        raise ValueError("max_workers must be positive")
    labels = [f"{config.provider}:{config.model}" for config in configs]
    if len(set(labels)) != len(labels):
        raise ValueError("Duplicate provider/model combinations")
    # Validate every input and initialize every SDK before the first paid call.
    for config in configs:
        config.validate()
        prepare_experiment(config)
    experiment_id = new_experiment_id()
    configs = [configure_output(config, experiment_id) for config in configs]
    stop_event = Event()
    with ExitStack() as stack:
        clients = [None if config.dry_run else stack.enter_context(create_model_client(config)) for config in configs]
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {label: pool.submit(run_experiment, config, client, stop_event)
                       for label, config, client in zip(labels, configs, clients)}
            try:
                results = {}
                future_labels = {future: label for label, future in futures.items()}
                for future in as_completed(future_labels):
                    label = future_labels[future]
                    results[label] = future.result()
                    if result_callback is not None:
                        result_callback(label, results[label])
                return {label: results[label] for label in labels}
            except BaseException:
                stop_event.set()
                for future in futures.values():
                    future.cancel()
                raise


def main(argv: list[str] | None = None) -> int:
    """Run stage 1 as its canonical standalone collection command."""
    parser = build_argument_parser()
    args = parser.parse_args(argv)
    try:
        load_environment(args.env_file)
        configs = experiment_configs(args)
        reports = (list(run_experiments(configs, args.max_workers).values()) if args.models
                   else [run_experiment(configs[0])])
        # A fully failed style is a failed experiment, but its raw rows are saved.
        return 1 if any(value["probabilities"] is None for report in reports for value in report["aggregates"].values()) else 0
    except (ValueError, OSError, ImportError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("Interrupted. Completed responses remain in the JSON checkpoints.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
