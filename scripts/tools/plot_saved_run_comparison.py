"""Compare two groups of completed manifest-based LLM preference runs.

Each input directory must contain one completed manifest for fast food,
streaming services, and running shoes. The tool reads saved outputs only and
makes no model or API requests.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.tools.plot_replication_comparison import (
    CATEGORIES,
    CATEGORY_COLORS,
    METHODS,
    METRICS,
    load_kevin_distribution,
    load_manifest_outputs,
    read_rows,
    write_rows,
)


RUN_STYLES = {
    "old": {"color": "#4C78A8", "marker": "o"},
    "new": {"color": "#54A24B", "marker": "^"},
}


def discover_manifests(folder: Path) -> dict[str, Path]:
    """Find exactly one completed manifest for every supported category."""
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    manifests: dict[str, Path] = {}
    for path in sorted(folder.glob("*/manifest.json")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        category = manifest.get("category")
        if category not in CATEGORIES:
            continue
        if manifest.get("status") != "completed":
            raise ValueError(f"Run is not completed: {path}")
        if category in manifests:
            raise ValueError(f"Multiple {category} manifests found in {folder}")
        manifests[category] = path.resolve()
    missing = sorted(set(CATEGORIES) - set(manifests))
    if missing:
        raise ValueError(f"Missing manifests in {folder}: {', '.join(missing)}")
    return manifests


def human_distribution(path: Path) -> dict[str, float]:
    """Read one saved human distribution using normalized product names."""
    return {
        row["choice"].strip().lower(): float(row["human_probability"])
        for row in read_rows(path)
    }


def validate_human_references(old_path: Path, new_path: Path, category: str) -> None:
    """Ensure both runs use the same human comparison distribution."""
    old = human_distribution(old_path)
    new = human_distribution(new_path)
    if set(old) != set(new):
        raise ValueError(f"Human-reference products differ for {category}")
    maximum_difference = max(abs(old[name] - new[name]) for name in old)
    if maximum_difference > 5e-8:
        raise ValueError(
            f"Human-reference probabilities differ for {category}; "
            f"maximum difference {maximum_difference:.3e}"
        )


def gather_data(
    old_manifests: dict[str, Path],
    new_manifests: dict[str, Path],
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    """Build distance, product-level, and replication-summary tables."""
    distance_rows: list[dict[str, object]] = []
    point_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []

    for category in CATEGORIES:
        old_metrics, old_aggregate, old_human = load_manifest_outputs(old_manifests[category])
        new_metrics, new_aggregate, new_human = load_manifest_outputs(new_manifests[category])
        validate_human_references(old_human, new_human, category)

        for method in METHODS:
            for run, metrics in (("old", old_metrics), ("new", new_metrics)):
                row: dict[str, object] = {
                    "category": category,
                    "method": method,
                    "run": run,
                }
                row.update(metrics[method])
                distance_rows.append(row)

        old_distributions = load_kevin_distribution(old_aggregate)
        new_distributions = load_kevin_distribution(new_aggregate)
        for method in METHODS:
            old = old_distributions[method]
            new = new_distributions[method]
            if set(old) != set(new):
                raise ValueError(f"Product set differs for {category}/{method}")
            products = list(old)
            old_values = np.asarray([old[name] for name in products], dtype=float)
            new_values = np.asarray([new[name] for name in products], dtype=float)
            differences = new_values - old_values
            correlation = float(np.corrcoef(old_values, new_values)[0, 1])
            for product, old_value, new_value, difference in zip(
                products, old_values, new_values, differences
            ):
                point_rows.append(
                    {
                        "category": category,
                        "method": method,
                        "product": product,
                        "old_probability": f"{old_value:.10f}",
                        "new_probability": f"{new_value:.10f}",
                        "new_minus_old": f"{difference:.10f}",
                        "absolute_difference": f"{abs(difference):.10f}",
                    }
                )
            summary_rows.append(
                {
                    "category": category,
                    "method": method,
                    "tv_distance_old_to_new": f"{0.5 * np.abs(differences).sum():.10f}",
                    "mean_absolute_product_difference": f"{np.mean(np.abs(differences)):.10f}",
                    "pearson_product_correlation": f"{correlation:.10f}",
                }
            )
    return distance_rows, point_rows, summary_rows


def plot_distance_comparison(
    rows: list[dict[str, object]],
    destination: Path,
    old_label: str,
    new_label: str,
) -> None:
    """Plot old and new distances in a category-by-metric grid."""
    labels = {"old": old_label, "new": new_label}
    offsets = {"old": -0.09, "new": 0.09}
    figure, axes = plt.subplots(3, 3, figsize=(14.4, 11.0), sharey=True)
    x = np.arange(len(METHODS))
    maximum = max(float(row[metric]) for row in rows for metric in METRICS)
    upper = math.ceil((maximum + 0.05) * 10) / 10

    for row_index, (category, category_details) in enumerate(CATEGORIES.items()):
        for column_index, (metric, metric_details) in enumerate(METRICS.items()):
            axis = axes[row_index, column_index]
            for run, style in RUN_STYLES.items():
                values = [
                    float(
                        next(
                            row[metric]
                            for row in rows
                            if row["category"] == category
                            and row["method"] == method
                            and row["run"] == run
                        )
                    )
                    for method in METHODS
                ]
                axis.scatter(
                    x + offsets[run],
                    values,
                    s=76,
                    color=style["color"],
                    marker=style["marker"],
                    edgecolor="white",
                    linewidth=0.8,
                    zorder=3,
                )
            axis.set_xticks(
                x,
                [METHODS[method]["label"] for method in METHODS],
                rotation=16,
                ha="right",
            )
            axis.set_ylim(0, upper)
            axis.grid(axis="y", alpha=0.22)
            axis.set_axisbelow(True)
            if row_index == 0:
                axis.set_title(metric_details["label"], fontsize=12, weight="semibold")
            if column_index == 0:
                axis.set_ylabel(f"{category_details['label']}\nDistance from humans")

    handles = [
        Line2D(
            [0],
            [0],
            marker=style["marker"],
            color="none",
            markerfacecolor=style["color"],
            markeredgecolor="white",
            markersize=9,
            label=labels[run],
        )
        for run, style in RUN_STYLES.items()
    ]
    figure.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.01))
    figure.suptitle("Distance from human preferences: old versus new shuffle run", fontsize=16, weight="bold")
    figure.text(0.5, 0.945, "Lower values mean the LLM distribution is closer to the human distribution.", ha="center")
    figure.tight_layout(rect=(0, 0.065, 1, 0.93))
    figure.savefig(destination, dpi=300, bbox_inches="tight")
    plt.close(figure)


def plot_study_replication(
    point_rows: list[dict[str, object]],
    summary_rows: list[dict[str, object]],
    destination: Path,
    old_label: str,
    new_label: str,
) -> None:
    """Plot product probabilities from the old and new runs."""
    figure, axes = plt.subplots(3, 3, figsize=(14.2, 13.0))
    for row_index, (category, category_details) in enumerate(CATEGORIES.items()):
        category_points = [row for row in point_rows if row["category"] == category]
        maximum = max(
            max(float(row["old_probability"]), float(row["new_probability"]))
            for row in category_points
        )
        upper = max(0.2, math.ceil((maximum + max(0.025, 0.04 * maximum)) * 10) / 10)
        for column_index, (method, method_details) in enumerate(METHODS.items()):
            axis = axes[row_index, column_index]
            selected = [row for row in category_points if row["method"] == method]
            old = np.asarray([float(row["old_probability"]) for row in selected])
            new = np.asarray([float(row["new_probability"]) for row in selected])
            axis.scatter(
                old,
                new,
                s=58,
                color=CATEGORY_COLORS[category],
                alpha=0.82,
                edgecolor="white",
                linewidth=0.8,
                zorder=3,
            )
            axis.plot([0, upper], [0, upper], "--", color="#888888", linewidth=1.1, zorder=1)
            largest = sorted(
                selected,
                key=lambda row: float(row["absolute_difference"]),
                reverse=True,
            )[:2]
            for label_index, point in enumerate(largest):
                x_value = float(point["old_probability"])
                y_value = float(point["new_probability"])
                x_offset = -5 if x_value > 0.78 * upper else 5
                y_offset = -12 if y_value > 0.9 * upper else (7 if label_index == 0 else -13)
                axis.annotate(
                    str(point["product"]),
                    (x_value, y_value),
                    xytext=(x_offset, y_offset),
                    textcoords="offset points",
                    fontsize=8,
                    ha="right" if x_offset < 0 else "left",
                    va="top" if y_offset < 0 else "bottom",
                )
            summary = next(
                row for row in summary_rows if row["category"] == category and row["method"] == method
            )
            axis.text(
                0.04,
                0.94,
                f"Run TV = {float(summary['tv_distance_old_to_new']):.3f}\n"
                f"Product r = {float(summary['pearson_product_correlation']):.2f}",
                transform=axis.transAxes,
                va="top",
                fontsize=9,
                bbox={"facecolor": "white", "alpha": 0.82, "edgecolor": "none"},
            )
            axis.set_xlim(0, upper)
            axis.set_ylim(0, upper)
            axis.set_aspect("equal", adjustable="box")
            axis.grid(alpha=0.18)
            axis.set_axisbelow(True)
            if row_index == 0:
                axis.set_title(method_details["label"], fontsize=12, weight="semibold")
            axis.set_ylabel(f"{category_details['label']}\n{new_label} probability" if column_index == 0 else f"{new_label} probability")
            axis.set_xlabel(f"{old_label} probability")

    figure.suptitle("Old versus new shuffle run at the product level", fontsize=16, weight="bold")
    figure.text(0.5, 0.945, "Each dot is one product; points on the dashed line have identical probabilities.", ha="center")
    figure.tight_layout(rect=(0, 0, 1, 0.93))
    figure.savefig(destination, dpi=300, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    """Create old-versus-new comparison graphs and supporting tables."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old_folder", type=Path, help="Folder containing the old category runs")
    parser.add_argument("new_folder", type=Path, help="Folder containing the new category runs")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--old-label", default="Old shuffle")
    parser.add_argument("--new-label", default="New shuffle")
    args = parser.parse_args()

    old_folder = args.old_folder.expanduser().resolve()
    new_folder = args.new_folder.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    old_manifests = discover_manifests(old_folder)
    new_manifests = discover_manifests(new_folder)
    distance_rows, point_rows, summary_rows = gather_data(old_manifests, new_manifests)

    distance_csv = output_dir / "llmpref_comparison_distances.csv"
    point_csv = output_dir / "llmpref_replication_points.csv"
    summary_csv = output_dir / "llmpref_replication_summary.csv"
    distance_png = output_dir / "llmpref_distance_comparison.png"
    replication_png = output_dir / "llmpref_study_replication.png"

    write_rows(distance_csv, distance_rows)
    write_rows(point_csv, point_rows)
    write_rows(summary_csv, summary_rows)
    plot_distance_comparison(distance_rows, distance_png, args.old_label, args.new_label)
    plot_study_replication(point_rows, summary_rows, replication_png, args.old_label, args.new_label)

    for path in (distance_png, replication_png, distance_csv, point_csv, summary_csv):
        print(path)


if __name__ == "__main__":
    main()
