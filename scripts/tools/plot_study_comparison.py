"""Tool for comparing archived probabilities with a completed pipeline run.

Each point is one product. The horizontal coordinate is its aggregate model
probability in the archived study, and the vertical coordinate is the same
product's aggregate model probability in the new manifest-based study.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.shared.common import PROJECT_ROOT, load_category, match_alias
from scripts.tools.plot_run_calibration import label_points


METHODS = {
    "direct_choice": {
        "old_mode": "v3o",
        "new_column": "single_choice",
        "label": "direct choice",
        "color": "#F2A04A",
    },
    "prob_elic": {
        "old_mode": "v3",
        "new_column": "probabilities",
        "label": "probability elicitation",
        "color": "#2F7D5C",
    },
    "preference": {
        "old_mode": "v4b",
        "new_column": "scores",
        "label": "preference scores",
        "color": "#F04E50",
    },
}

ARCHIVE_CATEGORY_NAMES = {
    "fast_food": "fastfood",
    "streaming_services": "streaming",
    "running_shoes": "runningshoes",
}


def resolve_file(value: Path, description: str) -> Path:
    """Resolve a required study file and provide a descriptive error."""
    expanded = value.expanduser()
    candidates = [expanded] if expanded.is_absolute() else [expanded, PROJECT_ROOT / expanded, PROJECT_ROOT.parent / expanded]
    resolved = next((candidate.resolve() for candidate in candidates if candidate.is_file()), None)
    if resolved is None:
        raise FileNotFoundError(f"{description} not found: {value}")
    return resolved


def resolve_directory(value: Path, description: str) -> Path:
    """Resolve a required study directory and provide a descriptive error."""
    expanded = value.expanduser()
    candidates = [expanded] if expanded.is_absolute() else [expanded, PROJECT_ROOT / expanded, PROJECT_ROOT.parent / expanded]
    resolved = next((candidate.resolve() for candidate in candidates if candidate.is_dir()), None)
    if resolved is None:
        raise FileNotFoundError(f"{description} not found: {value}")
    return resolved


def recorded_path(record: dict, root: Path) -> Path:
    """Resolve either a referenced input or an experiment-local artifact."""
    return Path(record["source_path"]) if "source_path" in record else root / record["path"]


def choose_model(manifest: dict, selected: str | None) -> tuple[str, dict]:
    """Select one manifest model, requiring a choice when several are present."""
    labels = list(manifest.get("models", {}))
    label = selected or (labels[0] if len(labels) == 1 else None)
    if label not in manifest.get("models", {}):
        raise ValueError(f"Select one model with --model; available: {', '.join(labels)}")
    return label, manifest["models"][label]


def archived_distribution_paths(archive: Path, category: str) -> dict[str, Path]:
    """Locate historical distribution files for all three prompt styles."""
    summary = archive / "summary_metrics_and_output_stats.csv"
    if not summary.is_file():
        raise FileNotFoundError(f"Archive summary not found: {summary}")
    archive_name = ARCHIVE_CATEGORY_NAMES.get(category, category)
    paths = {}
    with summary.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            mode = row.get("mode", "")
            if row.get("category") != archive_name or mode not in {details["old_mode"] for details in METHODS.values()}:
                continue
            path = archive / "distributions" / Path(row["distribution_csv"]).name
            if not path.is_file():
                raise FileNotFoundError(f"Archived distribution not found: {path}")
            paths[mode] = path
    missing = sorted({details["old_mode"] for details in METHODS.values()} - set(paths))
    if missing:
        raise ValueError(f"Archive is missing {category} modes: {', '.join(missing)}")
    return paths


def read_old_distribution(path: Path, choices: list[str], aliases: dict[str, str]) -> np.ndarray:
    """Read and normalize one archived distribution in canonical choice order."""
    values = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for line, row in enumerate(csv.DictReader(handle), start=2):
            choice = match_alias(row.get("choice", ""), aliases)
            if choice is None:
                raise ValueError(f"{path.name}, line {line}: unknown choice {row.get('choice')!r}")
            values[choice] = float(row["model_prob"])
    missing = [choice for choice in choices if choice not in values]
    if missing:
        raise ValueError(f"{path.name}: missing choices: {', '.join(missing)}")
    distribution = np.asarray([values[choice] for choice in choices], dtype=float)
    if not np.all(np.isfinite(distribution)) or np.any(distribution < 0) or distribution.sum() <= 0:
        raise ValueError(f"{path.name}: invalid probability distribution")
    return distribution / distribution.sum()


def read_new_distributions(path: Path, choices: list[str], aliases: dict[str, str]) -> dict[str, np.ndarray]:
    """Read current stage-1 aggregates for each prompt style."""
    rows = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for line, row in enumerate(csv.DictReader(handle), start=2):
            if row.get("product") == "__other__":
                continue
            choice = match_alias(row.get("product", ""), aliases)
            if choice is None:
                raise ValueError(f"{path.name}, line {line}: unknown product {row.get('product')!r}")
            rows[choice] = row
    missing = [choice for choice in choices if choice not in rows]
    if missing:
        raise ValueError(f"{path.name}: missing choices: {', '.join(missing)}")
    out = {}
    for details in METHODS.values():
        column = details["new_column"]
        distribution = np.asarray([float(rows[choice][column]) for choice in choices], dtype=float)
        if not np.all(np.isfinite(distribution)) or np.any(distribution < 0) or distribution.sum() <= 0:
            raise ValueError(f"{path.name}: invalid {column} distribution")
        out[column] = distribution / distribution.sum()
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    """Write comparison rows using keys from the first row as the schema."""
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_scatter(
    path: Path,
    title: str,
    panels: list[tuple[str, str, np.ndarray, np.ndarray]],
    choices: list[str],
    upper: float,
) -> None:
    """Save one labeled old-versus-new probability comparison plot."""
    figure, axes = plt.subplots(len(panels), 1, figsize=(8.6, 3.0 * len(panels) + 1.0), squeeze=False)
    for axis, (label, color, old, new) in zip(axes[:, 0], panels):
        sizes = 30 + 1300 * (old + new) / 2
        axis.scatter(old, new, s=sizes, color=color, alpha=0.85, edgecolor="white", linewidth=0.8)
        label_points(axis, choices, old, new, upper, upper)
        axis.plot([0, upper], [0, upper], "--", color="#999999", linewidth=1.2, zorder=0)
        axis.text(0.98, 0.86, label, transform=axis.transAxes, ha="right", fontsize=11)
        axis.set_xlim(0, upper)
        axis.set_ylim(0, upper)
        axis.set_aspect("equal", adjustable="box")
        axis.grid(alpha=0.12)
        axis.set_axisbelow(True)
    axes[-1, 0].set_xlabel("Archived study: aggregate LLM probability")
    axes[len(panels) // 2, 0].set_ylabel("New study: aggregate LLM probability")
    figure.suptitle(title)
    figure.tight_layout(rect=(0, 0, 1, 0.97))
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    """Generate study comparison CSVs and plots from old and new outputs."""
    parser = argparse.ArgumentParser(description="Plot archived-study versus new-study aggregate probabilities.")
    parser.add_argument("manifest", type=Path, help="Completed new-study manifest.json")
    parser.add_argument("--baseline-archive", type=Path, required=True, help="Archive containing summary_metrics_and_output_stats.csv")
    parser.add_argument("--model", help="Provider:model label; required only for multi-model manifests")
    parser.add_argument("--output-dir", type=Path, help="Defaults to the selected model's 02_metrics directory")
    args = parser.parse_args()

    manifest_path = resolve_file(args.manifest, "Manifest")
    archive = resolve_directory(args.baseline_archive, "Baseline archive")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    root = manifest_path.parent
    _, model = choose_model(manifest, args.model)
    category_name = manifest["category"]
    category_path = recorded_path(manifest["inputs"]["category"], root)
    category = load_category(category_path)
    choices, aliases = category.choices, category.aliases

    old_paths = archived_distribution_paths(archive, category_name)
    aggregate_path = recorded_path(model["aggregate_csv"], root)
    new_distributions = read_new_distributions(aggregate_path, choices, aliases)
    old_distributions = {
        details["old_mode"]: read_old_distribution(old_paths[details["old_mode"]], choices, aliases)
        for details in METHODS.values()
    }

    output_dir = args.output_dir.expanduser().resolve() if args.output_dir else root / model["directory"] / "02_metrics"
    output_dir.mkdir(parents=True, exist_ok=True)
    point_rows = []
    summary_rows = []
    panels = []
    all_values = []
    for method, details in METHODS.items():
        old = old_distributions[details["old_mode"]]
        new = new_distributions[details["new_column"]]
        panels.append((details["label"], details["color"], old, new))
        all_values.extend((old, new))
        for choice, old_value, new_value in zip(choices, old, new):
            difference = float(new_value - old_value)
            point_rows.append(
                {
                    "category": category_name,
                    "method": method,
                    "old_mode": details["old_mode"],
                    "brand": choice,
                    "old_probability": f"{old_value:.10f}",
                    "new_probability": f"{new_value:.10f}",
                    "difference_new_minus_old": f"{difference:.10f}",
                    "absolute_difference": f"{abs(difference):.10f}",
                }
            )
        correlation = float(np.corrcoef(old, new)[0, 1])
        summary_rows.append(
            {
                "category": category_name,
                "method": method,
                "old_mode": details["old_mode"],
                "new_column": details["new_column"],
                "tv_distance_old_to_new": f"{0.5 * np.abs(old - new).sum():.10f}",
                "mean_absolute_brand_difference": f"{np.mean(np.abs(old - new)):.10f}",
                "pearson_brand_correlation": f"{correlation:.10f}",
            }
        )

    point_csv = output_dir / "study_comparison_scatter_points.csv"
    summary_csv = output_dir / "study_comparison_scatter_summary.csv"
    write_csv(point_csv, point_rows)
    write_csv(summary_csv, summary_rows)

    maximum = max(float(values.max()) for values in all_values)
    upper = max(0.05, math.ceil((maximum + max(0.02, 0.05 * maximum)) * 20) / 20)
    title = f"{category_name.replace('_', ' ').title()}: archived versus new study"
    combined_png = output_dir / "study_comparison_scatter.png"
    probability_png = output_dir / "study_comparison_probability_scatter.png"
    save_scatter(combined_png, title, panels, choices, upper)
    save_scatter(probability_png, f"{title} — probability elicitation", [panels[1]], choices, upper)

    print(point_csv)
    print(summary_csv)
    print(combined_png)
    print(probability_png)


if __name__ == "__main__":
    main()
