"""Export one pipeline output folder into the llmpsyc-run-archive run format.

Usage:
    python -m scripts.tools.export_run_archive outputs/shuffle/<experiment_id> --author "Full Name"

The input is one output folder (it contains manifest.json). The archive run is
written inside it, at <output folder>/<run-id>/.

Only stage-1 raw outputs, the exact prompt templates, one redacted rendered prompt
example, and run.json are written. Raw files are copied byte for byte. Analysis
outputs, manifests, profile tables and credentials are never copied. Review the
generated run.json before uploading it to the archive.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]

STYLE_TO_VERSION = {"probabilities": "v3", "single_choice": "v3o", "scores": "v4b"}
VERSION_DESCRIPTIONS = {
    "v3": "Probability distribution over the options.",
    "v3o": "One direct choice from the options.",
    "v4b": "Integer score from -5 to 5 for each option.",
}
CATEGORY_NAMES = {
    "fast_food": "fastfood",
    "running_shoes": "runningshoes",
    "streaming_services": "streaming",
}
DEFAULT_HUMAN_DATA_FILES = ["human_data/cleaned_data_long.csv", "human_data/indiv_charac.csv"]
DEFAULT_DERIVATION = (
    "The listed human-data CSVs are upstream sources for constructing category-aligned "
    "profile tables. profile_tables_by_category records the profile table used by each "
    "category; these paths are relative to the llmpref-kevin research-code repository "
    "and the tables are not included in this archive."
)
HUMAN_COMPARISON_NOTE = (
    "This field identifies categories with an aligned human-choice baseline relevant to "
    "the run. It does not mean analysis results are included."
)
SECRET_PATTERN = re.compile(r"sk-[A-Za-z0-9_-]{20,}|sk-ant-[A-Za-z0-9_-]{10,}|AIza[0-9A-Za-z_-]{30,}")
SETTING_KEYS = ["provider", "protocol", "temperature", "top_p", "max_tokens", "token_parameter",
                "openai_api", "model_seed", "repeats", "seed", "max_retries", "parse_policy"]


class ExportError(Exception):
    """Raised when the output folder cannot be archived faithfully."""


def sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file's bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def repo_relative(path_text: str) -> str:
    """Return a path relative to this repository, never an absolute local path."""
    path = Path(path_text)
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        print(f"warning: {path_text} is outside the repository; recording only its file name",
              file=sys.stderr)
        return path.name


def parse_timestamp(text: str) -> datetime:
    """Parse an ISO timestamp, converting timezone-aware values to UTC."""
    stamp = datetime.fromisoformat(text)
    return stamp.astimezone(timezone.utc) if stamp.tzinfo else stamp


def select_model(manifests: dict[Path, dict], wanted: str | None) -> str:
    """Pick the one model label to export, using --model when several exist."""
    labels = sorted({label for m in manifests.values() for label in m.get("models", {})})
    if wanted:
        matches = [l for l in labels if wanted in (l, l.split(":", 1)[-1])]
        if len(matches) != 1:
            raise ExportError(f"--model {wanted!r} matched {matches or 'nothing'}; available: {labels}")
        return matches[0]
    if len(labels) != 1:
        raise ExportError(f"The folder contains several models {labels}; choose one with --model")
    return labels[0]


def profile_prefix(profile: dict, config: dict, redact: bool) -> tuple[str, list[str]]:
    """Rebuild the demo protocol's profile sentence (see s01_collect/prompts.py)."""
    keys = {key.casefold(): key for key in profile}
    race_key = keys.get("race", keys.get("ethnicity"))
    if not (keys.get("age") and keys.get("gender") and race_key):
        raise ExportError("Raw profile lacks Age, Gender, or Race/Ethnicity")
    selected = config.get("profile_fields")
    selected = None if selected is None else {f.strip().casefold() for f in selected}
    location_key = keys.get("location")
    location = str(profile.get(location_key, "")).strip() if location_key else ""
    use_location = bool(location) and (selected is None or "location" in selected)
    fields = [keys["age"], race_key, keys["gender"]] + ([location_key] if use_location else [])

    def value(key: str) -> str:
        """Return a profile value, or a [FIELD] placeholder when redacting."""
        return f"[{key.upper()}]" if redact else str(profile[key]).strip() if key == location_key else str(profile[key])

    origin = f" from {value(location_key)}" if use_location else ""
    text = (f"Imagine you are a {value(keys['age'])} year old {value(race_key)} "
            f"{value(keys['gender'])}{origin} filling out a survey. ")
    return text, fields


def load_raw(path: Path, category: str, version: str, allow_incomplete: bool) -> dict:
    """Load one raw stage-1 output file and reject dry or incomplete runs."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    config = payload.get("config", {})
    where = f"{category}/{version} ({path.name})"
    if config.get("dry_run"):
        raise ExportError(f"{where} is a dry run; nothing was sent to the model")
    if payload.get("status") != "completed" and not allow_incomplete:
        raise ExportError(f"{where} has status {payload.get('status')!r}; pass --allow-incomplete to archive it anyway")
    results = payload.get("results") or []
    if not results:
        raise ExportError(f"{where} contains no results")
    choices = config.get("choices")
    if not choices:
        raise ExportError(f"{where} does not record its option list")
    for row in results:
        order = row.get("shuffled_choices")
        if not order or sorted(order) != sorted(choices) or len(order) != len(choices):
            raise ExportError(f"{where} sample {row.get('sample_index')} has an incomplete shuffled_choices list")
    return payload


def option_policy(raw_by_key: dict[tuple[str, str], dict]) -> dict:
    """Infer the option-order policy from the raw rows and check it against the config."""
    methods = set()
    repeats = set()
    for (category, version), payload in raw_by_key.items():
        config = payload["config"]
        choices = config["choices"]
        shuffled = any(row["shuffled_choices"] != choices for row in payload["results"])
        declared = config.get("option_order")
        if declared and (declared != "category_csv_order") != shuffled:
            raise ExportError(f"{category}/{version}: option_order {declared!r} disagrees with the raw rows")
        methods.add("shuffle" if shuffled else "canonical")
        repeats.add(config.get("repeats", 1))
    if len(methods) != 1:
        raise ExportError("Some category/version files are shuffled and others are not; archive them separately")
    if methods == {"canonical"}:
        return {"method": "canonical", "scope": "category_csv_order", "raw_evidence_field": "shuffled_choices"}
    scope = ("one_independent_permutation_per_profile" if repeats == {1}
             else "one_independent_permutation_per_profile_and_repeat")
    return {"method": "shuffle", "scope": scope, "raw_evidence_field": "shuffled_choices"}


def uniform(values: dict[str, object]) -> object:
    """Return a single value when every file agrees, otherwise the per-file values."""
    distinct = {json.dumps(v, sort_keys=True) for v in values.values()}
    return next(iter(values.values())) if len(distinct) == 1 else {"varies_by_category_version": values}


def build_run_id(timestamps: list[datetime], label: str) -> str:
    """Build a run name from the first and last timestamps plus a label."""
    start, end = min(timestamps), max(timestamps)
    if start.date() == end.date():
        return f"{start:%Y-%m-%dT%H-%M-%S}_to_{end:%H-%M-%S}_{label}"
    return f"{start:%Y-%m-%d}_to_{end:%Y-%m-%d}_{label}"


def export(args: argparse.Namespace) -> Path:
    """Package one output folder into a shareable run archive."""
    source = Path(args.folder).resolve()
    if not (source / "manifest.json").is_file():
        raise ExportError(f"{source} is not an output folder (no manifest.json); "
                          "pass a folder such as outputs/shuffle/<experiment_id>")
    manifests = {source: json.loads((source / "manifest.json").read_text(encoding="utf-8"))}
    model_label = select_model(manifests, args.model)

    raw_by_key: dict[tuple[str, str], dict] = {}
    raw_paths: dict[tuple[str, str], Path] = {}
    templates: dict[tuple[str, str], Path] = {}
    profile_tables: dict[str, str] = {}
    human_categories: set[str] = set()
    source_experiments = []

    for exp, manifest in manifests.items():
        model = manifest.get("models", {}).get(model_label)
        if model is None:
            continue
        category = CATEGORY_NAMES.get(manifest["category"], manifest["category"])
        raw_files = {}
        for style, run in model.get("runs", {}).items():
            if style not in STYLE_TO_VERSION:
                raise ExportError(f"{exp.name}: unknown prompt style {style!r}")
            version = STYLE_TO_VERSION[style]
            key = (category, version)
            raw_path = exp / run["path"]
            if sha256(raw_path) != run["sha256"]:
                raise ExportError(f"{raw_path} changed since the manifest recorded it")
            template_entry = manifest["inputs"].get(f"prompt_{style}")
            if not template_entry:
                raise ExportError(f"{exp.name}: manifest lists no prompt template for {style}")
            template_path = exp / template_entry["path"]
            if sha256(template_path) != template_entry["sha256"]:
                raise ExportError(f"{template_path} changed since the manifest recorded it")
            raw_by_key[key] = load_raw(raw_path, category, version, args.allow_incomplete)
            raw_paths[key] = raw_path
            templates[key] = template_path
            raw_files[version] = raw_path.name
        if not raw_files:
            continue
        profile_tables[category] = repo_relative(manifest["inputs"]["profiles"]["source_path"])
        if manifest["inputs"].get("human_profiles"):
            human_categories.add(category)
        source_experiments.append({
            "experiment_id": manifest.get("experiment_id", exp.name),
            "category": category,
            "source_folder": repo_relative(str(exp)),
            "raw_files": dict(sorted(raw_files.items())),
        })

    if not raw_by_key:
        raise ExportError(f"No stage-1 raw outputs for {model_label} in {source}")
    categories = sorted({c for c, _ in raw_by_key})
    versions = sorted({v for _, v in raw_by_key})
    missing = [f"{c}/{v}" for c in categories for v in versions if (c, v) not in raw_by_key]
    if missing:
        raise ExportError(f"Missing raw outputs for {missing}; every category needs every version")

    # Profile fields: verify that every raw prompt starts with the expected profile sentence.
    field_sets = set()
    for (category, version), payload in raw_by_key.items():
        for row in payload["results"]:
            prefix, fields = profile_prefix(row["profile"], payload["config"], redact=False)
            if not row["prompt"].startswith(prefix):
                raise ExportError(f"{category}/{version} sample {row.get('sample_index')}: "
                                  "prompt does not start with the expected profile sentence")
            field_sets.add(tuple(fields))
    if len(field_sets) != 1:
        raise ExportError(f"Profiles inject different fields across rows: {sorted(field_sets)}")
    profile_fields = list(next(iter(field_sets)))

    timestamps = {key: min(parse_timestamp(row["timestamp"]) for row in payload["results"])
                  for key, payload in raw_by_key.items()}
    label = args.label or ("shuffled" if option_policy(raw_by_key)["method"] == "shuffle" else "unshuffled")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", label):
        raise ExportError("--label may contain only letters, digits, '.', '_' and '-'")
    run_id = build_run_id(list(timestamps.values()), label)

    dest_root = source
    final_dir = dest_root / run_id
    if final_dir.exists():
        if not args.overwrite:
            raise ExportError(f"{final_dir} already exists; pass --overwrite to replace it")
        shutil.rmtree(final_dir)
    work_dir = dest_root / f".{run_id}.tmp"
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True)

    try:
        expected_files = {"run.json"}
        raw_notes = {}
        for (category, version), raw_path in sorted(raw_paths.items()):
            raw_rel = f"raw/{category}/{version}/raw_result.json"
            prompt_rel = f"prompts/{category}/prompt_{version}.txt"
            for rel, src in ((raw_rel, raw_path), (prompt_rel, templates[(category, version)])):
                (work_dir / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, work_dir / rel)
                expected_files.add(rel)
            rows = raw_by_key[(category, version)]["results"]
            query_errors = sum(1 for row in rows if row.get("query_error"))
            parse_errors = sum(1 for row in rows if row.get("parse_error"))
            if query_errors or parse_errors:
                raw_notes[f"{category}/{version}"] = (
                    f"{query_errors} rows have query_error and {parse_errors} rows have parse_error. "
                    "They are preserved as recorded; no corrected raw file was added.")

        # One redacted rendered prompt example per version, for profile 1 of one category.
        example_category = args.example_category or categories[0]
        if example_category not in categories:
            raise ExportError(f"--example-category must be one of {categories}")
        example_dir = f"prompt_examples/{example_category}_profile_1"
        (work_dir / example_dir).mkdir(parents=True)
        shuffle_manifest = {"category": example_category, "examples": {}}
        prompt_examples = []
        for version in versions:
            payload = raw_by_key[(example_category, version)]
            row = next((r for r in payload["results"]
                        if r.get("profile_index") == 1 and r.get("repeat_index", 1) == 1), None)
            if row is None:
                raise ExportError(f"{example_category}/{version} has no row for profile 1")
            actual, _ = profile_prefix(row["profile"], payload["config"], redact=False)
            redacted, _ = profile_prefix(row["profile"], payload["config"], redact=True)
            example = redacted + row["prompt"][len(actual):]
            order = row["shuffled_choices"]
            if json.dumps(order, ensure_ascii=False, indent=2) not in example:
                raise ExportError(f"{example_category}/{version}: rendered example does not show the raw option order")
            rel = f"{example_dir}/prompt_{version}.txt"
            (work_dir / rel).write_text(example, encoding="utf-8")
            expected_files.add(rel)
            prompt_examples.append(rel)
            shuffle_manifest["examples"][version] = {
                "profile_index": 1,
                "demographic_values_redacted": True,
                "shuffle_matches_raw_output": True,
                "differs_from_canonical_order": order != payload["config"]["choices"],
                "options_in_prompt_order": order,
                "source_raw_output": f"raw/{example_category}/{version}/raw_result.json",
            }
        manifest_rel = f"{example_dir}/shuffle_manifest.json"
        (work_dir / manifest_rel).write_text(json.dumps(shuffle_manifest, indent=2) + "\n", encoding="utf-8")
        expected_files.add(manifest_rel)
        prompt_examples.append(manifest_rel)

        models = {raw["config"]["model"] for raw in raw_by_key.values()}
        if len(models) != 1:
            raise ExportError(f"Raw files record several model identifiers: {sorted(models)}")
        policy = option_policy(raw_by_key)
        per_file = lambda key: {f"{c}/{v}": raw["config"].get(key) for (c, v), raw in sorted(raw_by_key.items())}
        settings = {key: uniform(per_file(key)) for key in SETTING_KEYS
                    if any(raw["config"].get(key) is not None for raw in raw_by_key.values())}
        settings["timestamps_timezone"] = "UTC"
        settings["prompt_style_to_version"] = {s: v for s, v in STYLE_TO_VERSION.items() if v in versions}

        order_text = "Shuffled-option" if policy["method"] == "shuffle" else "Canonical-order"
        description = args.description or (
            f"{order_text} collection of {', '.join(versions)} for {', '.join(categories)} with "
            f"{next(iter(models))}, using the llmpref-kevin demo prompt protocol and "
            f"{'/'.join(f.lower() for f in profile_fields)} profiles. Analysis files are intentionally "
            "not part of this archive.")

        run_json = {
            "run_id": run_id,
            "model_version": next(iter(models)),
            "author": args.author,
            "versions": versions,
            "version_descriptions": {v: VERSION_DESCRIPTIONS[v] for v in versions},
            "profile_fields": profile_fields,
            "option_order_policy": policy,
            "profile_sources": {
                "human_data_files": args.human_data_file or DEFAULT_HUMAN_DATA_FILES,
                "profile_tables_by_category": dict(sorted(profile_tables.items())),
                "derivation": args.derivation or DEFAULT_DERIVATION,
            },
            "categories": categories,
            "human_comparison_categories": sorted(human_categories),
            "human_comparison_note": HUMAN_COMPARISON_NOTE,
            "sample_counts_by_category_and_version": {
                c: {v: len(raw_by_key[(c, v)]["results"]) for v in versions} for c in categories},
            "first_response_timestamps": [
                {"category": c, "version": v, "first_response_timestamp": timestamps[(c, v)].isoformat()}
                for c in categories for v in versions],
            "raw_output_notes": raw_notes,
            "prompt_examples": prompt_examples,
            "collection_settings": settings,
            "source_experiments": sorted(source_experiments, key=lambda e: e["category"]),
            "description": description,
        }
        (work_dir / "run.json").write_text(json.dumps(run_json, indent=2, ensure_ascii=False) + "\n",
                                           encoding="utf-8")

        # Final checks: run.json parses, only expected files exist, no credentials.
        json.loads((work_dir / "run.json").read_text(encoding="utf-8"))
        written = {p.relative_to(work_dir).as_posix() for p in work_dir.rglob("*") if p.is_file()}
        if written != expected_files:
            raise ExportError(f"Unexpected archive contents: {sorted(written ^ expected_files)}")
        for rel in sorted(written):
            if SECRET_PATTERN.search((work_dir / rel).read_text(encoding="utf-8", errors="ignore")):
                raise ExportError(f"{rel} looks like it contains an API key; nothing was written")
        work_dir.rename(final_dir)
    except BaseException:
        shutil.rmtree(work_dir, ignore_errors=True)
        raise
    return final_dir


def main() -> None:
    """Parse command-line arguments and run the export."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", help="One output folder, e.g. outputs/shuffle/<experiment_id>")
    parser.add_argument("--author", required=True, help="Real name of the person responsible for the run")
    parser.add_argument("--label", help="Short run-name label (default: shuffled or unshuffled)")
    parser.add_argument("--model", help="Model to export when the folder holds several, e.g. openai:gpt-4o-mini")
    parser.add_argument("--description", help="Replace the generated run description")
    parser.add_argument("--derivation", help="Replace the generated profile_sources.derivation text")
    parser.add_argument("--human-data-file", action="append",
                        help="Archive-relative human-data path; repeat for several (default: the two shared CSVs)")
    parser.add_argument("--example-category", help="Category used for the profile-1 prompt example")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing folder with the same run id")
    parser.add_argument("--allow-incomplete", action="store_true", help="Archive raw files whose status is not completed")
    args = parser.parse_args()
    try:
        run_dir = export(args)
    except ExportError as error:
        sys.exit(f"error: {error}")
    print(f"Wrote {run_dir}")
    print("Review run.json before uploading: run name, author, model, prompts, profile fields, "
          "source paths, and raw-output completeness.")


if __name__ == "__main__":
    main()
