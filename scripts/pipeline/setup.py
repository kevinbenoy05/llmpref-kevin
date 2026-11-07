"""Create a new experiment directory, immutable inputs, and initial manifest."""

from __future__ import annotations

from dataclasses import replace

from scripts.shared.common import filename_slug, load_category, new_experiment_id, utc_timestamp, write_json
from scripts.pipeline.context import human_reference
from scripts.pipeline.manifest import artifact, digest
from scripts.stages.s01_collect.stage import prepare_experiment


DEFAULT_ANALYSIS = dict(
    analysis_seed=20260907,
    mc_reps=200_000,
    sinkhorn_iters=70,
    adam_steps=260,
    lbfgs_steps=120,
    restarts=4,
    n_maps=20_000,
    n_rand_targets=12_000,
)
QUICK_ANALYSIS = dict(
    DEFAULT_ANALYSIS,
    mc_reps=200,
    sinkhorn_iters=10,
    adam_steps=5,
    lbfgs_steps=3,
    restarts=1,
    n_maps=100,
    n_rand_targets=100,
)


def new_experiment(args, configs):
    """Validate inputs and initialize one shared experiment for all models."""
    first = configs[0]
    category = load_category(first.categories_dir / f"{first.category}.csv")
    if len(category.choices) < 2:
        raise ValueError("Analysis requires at least two choices")
    human_path = (args.human_profiles or first.profiles).expanduser().resolve()
    human_reference(human_path, category, args.human_choice_column)
    safe_configs = []
    for config in configs:
        if config.profile_fields and args.human_choice_column.casefold() in {field.casefold() for field in config.profile_fields}:
            raise ValueError("Human choice column cannot be a prompt field")
        prepare_experiment(config)
        safe_configs.append(config)
    experiment_id = new_experiment_id()
    root = first.output_dir / experiment_id
    inputs = root / "inputs"
    inputs.mkdir(parents=True)
    (inputs / "categories").mkdir()
    (inputs / "prompts").mkdir()
    destinations = {"category": inputs / "categories" / f"{first.category}.csv"}
    destinations["category"].write_bytes((first.categories_dir / f"{first.category}.csv").read_bytes())
    for style in first.prompt_styles:
        destination = inputs / "prompts" / f"{style}.txt"
        destination.write_bytes((first.prompts_dir / f"{style}.txt").read_bytes())
        destinations[f"prompt_{style}"] = destination
    configured = []
    models = {}
    for index, config in enumerate(safe_configs, 1):
        label = f"{config.provider}:{config.model}"
        model_dir = root / "models" / f"{index:02d}_{filename_slug(label)}"
        configured.append(
            replace(
                config,
                categories_dir=inputs / "categories",
                prompts_dir=inputs / "prompts",
                output_dir=model_dir / "01_runs",
                experiment_id=experiment_id,
            )
        )
        models[label] = {
            "provider": config.provider,
            "model": config.model,
            "directory": str(model_dir.relative_to(root)),
            "status": "planned",
            "runs": {},
            "stages": {},
        }
    input_records = {name: artifact(path, root) for name, path in destinations.items()}
    for name, source in {"profiles": first.profiles, "human_profiles": human_path}.items():
        input_records[name] = {"source_path": str(source.resolve()), "sha256": digest(source)}
    manifest = {
        "schema_version": 2,
        "experiment_id": experiment_id,
        "created_at": utc_timestamp(),
        "category": first.category,
        "choices": category.choices,
        "protocol": "demo",
        "human_choice_column": args.human_choice_column,
        "human_reference_scope": "all rows in referenced human_profiles, independent of model profile limit",
        "analysis_settings": QUICK_ANALYSIS.copy() if args.quick_analysis else DEFAULT_ANALYSIS.copy(),
        "quick_analysis": args.quick_analysis,
        "inputs": input_records,
        "models": models,
        "status": "planned",
    }
    path = root / "manifest.json"
    write_json(path, manifest)
    return path, manifest, configured

