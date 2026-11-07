"""Tool for running stage-3 Aitchison decomposition on manifests or extracts."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.shared.math import (
    compute_reliability_weights,
    normalize,
    weighted_clr,
    weighted_dot,
    weighted_norm,
)
from scripts.shared.common import PROJECT_ROOT, load_category, load_profiles, match_alias, profile_weight
from scripts.tools.plot_extract_calibration import (
    DISTRIBUTIONS,
    EXTRACTS,
    aggregate_probability,
    aggregate_scores,
    human_distribution,
    read_extract,
    read_saved_distribution,
)


ALPHA = 0.5
MODES = ("v3o", "v3", "v4b")
STYLE_TO_MODE = {"single_choice": "v3o", "probabilities": "v3", "scores": "v4b"}
MODE_LABELS = {"v3o": "direct choice", "v3": "prob elic", "v4b": "preference"}


def safe_angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    """Original demo angle: ordinary Euclidean cosine, not weighted cosine."""
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 0 or nb <= 0:
        return float("nan")
    cosine = float(np.dot(a, b) / (na * nb))
    return float(np.degrees(np.arccos(min(1.0, max(-1.0, cosine)))))


def resolve_path(path: Path, kind: str) -> Path:
    """Resolve a CLI path and verify that it has the requested filesystem kind."""
    expanded = path.expanduser()
    candidates = [expanded] if expanded.is_absolute() else [expanded, PROJECT_ROOT / expanded, PROJECT_ROOT.parent / expanded]
    predicate = Path.is_file if kind == "file" else Path.is_dir
    resolved = next((candidate.resolve() for candidate in candidates if predicate(candidate)), None)
    if resolved is None:
        raise FileNotFoundError(f"{kind.title()} not found: {path}")
    return resolved


def human_from_profile_file(path: Path, choice_column: str, choices: list[str], aliases: dict[str, str]) -> tuple[np.ndarray, float]:
    """Build the human reference and total weight for a standalone plot."""
    counts = dict.fromkeys(choices, 0.0)
    total_weight = 0.0
    for profile in load_profiles(path):
        columns = {key.casefold(): key for key in profile}
        weight = profile_weight(profile)
        total_weight += weight
        choice = match_alias(profile[columns[choice_column.casefold()]], aliases)
        if choice is not None:
            counts[choice] += weight
    recognized = sum(counts.values())
    if recognized <= 0 or total_weight <= 0:
        raise ValueError("Human reference has no positive recognized weight")
    return np.asarray([counts[choice] / recognized for choice in choices], dtype=float), total_weight


def manifest_inputs(path: Path, selected_model: str | None) -> tuple[list[str], np.ndarray, float, dict[str, np.ndarray], dict[str, str], Path]:
    """Load stage-3 plotting inputs from one pipeline manifest."""
    manifest = json.loads(path.read_text(encoding="utf-8"))
    root = path.parent
    labels = list(manifest["models"])
    label = selected_model or (labels[0] if len(labels) == 1 else None)
    if label not in manifest["models"]:
        raise ValueError(f"Select one model with --model; available: {', '.join(labels)}")
    model = manifest["models"][label]
    category_record = manifest["inputs"]["category"]
    category_path = Path(category_record["source_path"]) if "source_path" in category_record else root / category_record["path"]
    category = load_category(category_path)
    human_record = manifest["inputs"]["human_profiles"]
    human_path = Path(human_record["source_path"]) if "source_path" in human_record else root / human_record["path"]
    human, n_human = human_from_profile_file(
        human_path, manifest.get("human_choice_column", "Choice"), category.choices, category.aliases
    )
    distributions = {}
    sources = {}
    for style, mode in STYLE_TO_MODE.items():
        run_path = root / model["runs"][style]["path"]
        payload = json.loads(run_path.read_text(encoding="utf-8"))
        probabilities = payload.get("aggregate", {}).get("probabilities")
        if not isinstance(probabilities, dict):
            raise ValueError(f"Missing aggregate distribution for {style}")
        distributions[mode] = normalize(np.asarray([float(probabilities[choice]) for choice in category.choices]))
        sources[mode] = run_path.name
    output_dir = root / model["directory"] / "03_aitchison_decomposition"
    return category.choices, human, n_human, distributions, sources, output_dir


def extract_inputs(
    path: Path,
    score_temperature: float,
    category_name: str = "running_shoes",
    output_dir: Path | None = None,
    distribution_dir: Path | None = None,
) -> tuple[list[str], np.ndarray, float, dict[str, np.ndarray], dict[str, str], Path]:
    """Load stage-3 plotting inputs from raw extracts or saved distributions."""
    category = load_category(PROJECT_ROOT / "data/categories" / f"{category_name}.csv")
    choices, aliases = category.choices, category.aliases
    method_to_mode = {"direct_choice": "v3o", "prob_elic": "v3", "preference": "v4b"}
    distributions = {}
    sources = {}
    human = None
    n_human = None
    if distribution_dir:
        for method, filename in DISTRIBUTIONS.items():
            model, method_human, method_n_human = read_saved_distribution(
                distribution_dir / filename, choices, aliases
            )
            if human is None:
                human, n_human = method_human, method_n_human
            mode = method_to_mode[method]
            distributions[mode] = model
            sources[mode] = filename
    else:
        for method, (filename, column) in EXTRACTS.items():
            source = path / filename
            rows = read_extract(source, column, choices, aliases)
            if human is None:
                human = human_distribution(rows, source, choices, aliases)
                with source.open(encoding="utf-8", newline="") as handle:
                    weights = []
                    for row in csv.DictReader(handle):
                        try:
                            weight = float(row.get("weight") or 1.0)
                        except ValueError:
                            continue
                        if np.isfinite(weight) and weight > 0:
                            weights.append(weight)
                n_human = float(sum(weights))
            mode = method_to_mode[method]
            distributions[mode] = (
                aggregate_scores(rows, choices, score_temperature)
                if method == "preference"
                else aggregate_probability(rows, choices)
            )
            sources[mode] = filename
    assert human is not None and n_human is not None
    return choices, human, n_human, distributions, sources, output_dir or path


def write_decomposition(
    choices: list[str],
    human: np.ndarray,
    n_human: float,
    distributions: dict[str, np.ndarray],
    sources: dict[str, str],
    output_dir: Path,
    title: str | None = None,
) -> tuple[Path, Path]:
    """Compute and write the standalone stage-3 decomposition table and plot."""
    del choices  # Choice order is already reflected in all aligned arrays.
    output_dir.mkdir(parents=True, exist_ok=True)
    human_smoothed = normalize(human * n_human + ALPHA)
    reliability = compute_reliability_weights(human_smoothed, n_human)
    human_clr = weighted_clr(human_smoothed, reliability)
    human_norm = weighted_norm(human_clr, reliability)

    rows = []
    for mode in MODES:
        model_smoothed = normalize(distributions[mode] * n_human + ALPHA)
        model_clr = weighted_clr(model_smoothed, reliability)
        model_norm = weighted_norm(model_clr, reliability)
        angle = safe_angle_deg(human_clr, model_clr)
        cosine = float(weighted_dot(human_clr, model_clr, reliability) / (human_norm * model_norm)) if human_norm > 0 and model_norm > 0 else float("nan")
        cosine = min(1.0, max(-1.0, cosine)) if np.isfinite(cosine) else cosine
        difference = human_clr - model_clr
        total_sq = float(weighted_dot(difference, difference, reliability))
        scale_sq = float((human_norm - model_norm) ** 2)
        direction_sq = float(2.0 * human_norm * model_norm * (1.0 - cosine)) if np.isfinite(cosine) else float("nan")
        rows.append(
            {
                "mode": mode,
                "result_file": sources[mode],
                "geometry": "weighted_aitchison_human_reference",
                "human_norm": round(human_norm, 8),
                "model_norm": round(model_norm, 8),
                "scale_ratio_model_over_human": round(model_norm / human_norm, 8) if human_norm > 0 else float("nan"),
                "angle_deg": round(angle, 8),
                "cosine": round(cosine, 8),
                "aitchison_distance": round(float(np.sqrt(total_sq)), 8),
                "aitchison_distance_sq": round(total_sq, 8),
                "scale_component_sq": round(scale_sq, 8),
                "direction_component_sq": round(direction_sq, 8),
                "component_sum_sq": round(scale_sq + direction_sq, 8),
            }
        )

    csv_path = output_dir / "aitchison_decomposition_demo_method.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    figure, axes = plt.subplots(1, 2, figsize=(10.8, 4.2))
    x = np.arange(len(rows))
    labels = [MODE_LABELS[row["mode"]] for row in rows]
    axes[0].bar(x, [float(row["angle_deg"]) for row in rows], color="#4C78A8", alpha=0.9)
    axes[0].set_xticks(x, labels)
    axes[0].set_ylabel("degrees")
    axes[0].set_title("Direction difference (angle)")
    axes[0].grid(axis="y", alpha=0.25)
    axes[1].bar(x - 0.18, [float(row["scale_component_sq"]) for row in rows], width=0.36, label="scale", color="#F58518", alpha=0.9)
    axes[1].bar(x + 0.18, [float(row["direction_component_sq"]) for row in rows], width=0.36, label="direction", color="#54A24B", alpha=0.9)
    axes[1].set_xticks(x, labels)
    axes[1].set_title("Aitchison sq decomposition")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(frameon=False)
    if title:
        figure.suptitle(f"{title}: Aitchison decomposition")
        figure.tight_layout(rect=(0, 0, 1, 0.94))
    else:
        figure.tight_layout()
    png_path = output_dir / "aitchison_decomposition_demo_method.png"
    figure.savefig(png_path, dpi=220)
    plt.close(figure)
    return csv_path, png_path


def main() -> None:
    """Parse standalone stage-3 plotting arguments and generate its artifacts."""
    parser = argparse.ArgumentParser(description="Apply the original demo Aitchison decomposition to explicit inputs.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest", type=Path)
    source.add_argument("--extract-dir", type=Path)
    parser.add_argument("--model", help="Provider:model label for a multi-model manifest")
    parser.add_argument("--category", default="running_shoes", help="Category CSV stem for --extract-dir")
    parser.add_argument("--output-dir", type=Path, help="Output directory for --extract-dir")
    parser.add_argument("--distribution-dir", type=Path, help="Directory containing standardized saved distribution CSVs")
    parser.add_argument("--score-temperature", type=float, default=1.0)
    args = parser.parse_args()
    if args.manifest:
        if args.output_dir:
            parser.error("--output-dir only applies to --extract-dir")
        manifest_path = resolve_path(args.manifest, "file")
        inputs = manifest_inputs(manifest_path, args.model)
        category_name = json.loads(manifest_path.read_text(encoding="utf-8"))["category"]
    else:
        output_dir = args.output_dir.expanduser().resolve() if args.output_dir else None
        distribution_dir = args.distribution_dir.expanduser().resolve() if args.distribution_dir else None
        inputs = extract_inputs(
            resolve_path(args.extract_dir, "directory"),
            args.score_temperature,
            args.category,
            output_dir,
            distribution_dir,
        )
        category_name = args.category
    title = category_name.replace("_", " ").title()
    csv_path, png_path = write_decomposition(*inputs, title=title)
    print(csv_path)
    print(png_path)


if __name__ == "__main__":
    main()
