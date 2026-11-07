"""Build cross-study YY/YK/KK comparison graphs from saved outputs.

YY = Yuxiang synthetic data measured by Yuxiang's distance script.
YK = Yuxiang synthetic data measured by Kevin's distance script.
KK = Kevin synthetic data measured by Kevin's distance script.

The tool only reads completed saved outputs. It makes no model/API requests.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = PROJECT_ROOT.parent

CATEGORIES = {
    "fast_food": {
        "label": "Fast food",
        "archive_name": "fastfood",
        "manifest": PROJECT_ROOT / "outputs/20261026T041955-dfb02d39/manifest.json",
    },
    "streaming_services": {
        "label": "Streaming services",
        "archive_name": "streaming",
        "manifest": PROJECT_ROOT / "outputs/20261026T041955-3f08b955/manifest.json",
    },
    "running_shoes": {
        "label": "Running shoes",
        "archive_name": "runningshoes",
        "manifest": PROJECT_ROOT / "outputs/20261026T041956-162150ef/manifest.json",
    },
}

METHODS = {
    "direct_choice": {
        "label": "Direct choice",
        "mode": "v3o",
        "aggregate_column": "single_choice",
    },
    "prob_elic": {
        "label": "Probabilities",
        "mode": "v3",
        "aggregate_column": "probabilities",
    },
    "preference": {
        "label": "Preference scores",
        "mode": "v4b",
        "aggregate_column": "scores",
    },
}

METRICS = {
    "tv": {"label": "TV distance", "field": "tv_vs_human"},
    "js": {"label": "JS distance", "field": "js_vs_human"},
    "hellinger": {"label": "Hellinger distance", "field": "hellinger_vs_human"},
}

CONDITIONS = {
    "YY": {"label": "YY: Yuxiang data + Yuxiang script", "color": "#4C78A8", "marker": "o"},
    "YK": {"label": "YK: Yuxiang data + Kevin script", "color": "#F58518", "marker": "s"},
    "KK": {"label": "KK: Kevin data + Kevin script", "color": "#54A24B", "marker": "^"},
}

CATEGORY_COLORS = {
    "fast_food": "#E45756",
    "streaming_services": "#4C78A8",
    "running_shoes": "#54A24B",
}

METHOD_MARKERS = {"direct_choice": "o", "prob_elic": "s", "preference": "^"}


def read_rows(path: Path) -> list[dict[str, str]]:
    """Read a CSV and reject missing or empty inputs."""
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"CSV is empty: {path}")
    return rows


def write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    """Write a non-empty list of dictionaries as a CSV."""
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def metric_values(rows: list[dict[str, str]], label_field: str) -> dict[str, dict[str, float]]:
    """Convert one saved metric table to canonical method and metric keys."""
    aliases = {
        "v3o": "direct_choice",
        "v3": "prob_elic",
        "v4b": "preference",
        "direct_choice": "direct_choice",
        "prob_elic": "prob_elic",
        "preference": "preference",
    }
    values: dict[str, dict[str, float]] = {}
    for row in rows:
        method = aliases.get(row.get(label_field, ""))
        if method is None:
            continue
        values[method] = {metric: float(row[details["field"]]) for metric, details in METRICS.items()}
    missing = sorted(set(METHODS) - set(values))
    if missing:
        raise ValueError(f"Metric table is missing methods: {', '.join(missing)}")
    return values


def load_manifest_outputs(manifest_path: Path) -> tuple[dict[str, dict[str, float]], Path, Path]:
    """Read Kevin's completed metric, aggregate, and human-reference paths."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "completed":
        raise ValueError(f"Experiment is not completed: {manifest_path}")
    models = manifest.get("models", {})
    if len(models) != 1:
        raise ValueError(f"Expected one model in {manifest_path}, found {len(models)}")
    model = next(iter(models.values()))
    if model.get("status") != "completed":
        raise ValueError(f"Model is not completed: {manifest_path}")
    root = manifest_path.parent
    metrics_path = root / model["stages"]["2"]["artifacts"]["summary"]["path"]
    human_path = root / model["stages"]["2"]["artifacts"]["human"]["path"]
    aggregate_path = root / model["aggregate_csv"]["path"]
    return metric_values(read_rows(metrics_path), "mode"), aggregate_path, human_path


def load_yuxiang_archive_metrics(archive: Path) -> dict[str, dict[str, dict[str, float]]]:
    """Read YY metrics for fast food and streaming from Yuxiang's saved summary."""
    rows = read_rows(archive / "summary_metrics_and_output_stats.csv")
    output: dict[str, dict[str, dict[str, float]]] = {}
    for category in ("fast_food", "streaming_services"):
        archive_name = CATEGORIES[category]["archive_name"]
        selected = [row for row in rows if row.get("category") == archive_name]
        converted = []
        for row in selected:
            converted.append(
                {
                    "mode": row["mode"],
                    "tv_vs_human": row["tv"],
                    "js_vs_human": row["js"],
                    "hellinger_vs_human": row["hellinger"],
                }
            )
        output[category] = metric_values(converted, "mode")
    return output


def load_yuxiang_archive_distributions(archive: Path) -> dict[str, dict[str, dict[str, float]]]:
    """Read saved Yuxiang product distributions for fast food and streaming."""
    summary_rows = read_rows(archive / "summary_metrics_and_output_stats.csv")
    output: dict[str, dict[str, dict[str, float]]] = {}
    for category in ("fast_food", "streaming_services"):
        archive_name = CATEGORIES[category]["archive_name"]
        output[category] = {}
        for method, details in METHODS.items():
            matches = [
                row
                for row in summary_rows
                if row.get("category") == archive_name and row.get("mode") == details["mode"]
            ]
            if len(matches) != 1:
                raise ValueError(f"Expected one {archive_name}/{details['mode']} archive row, found {len(matches)}")
            distribution_path = archive / "distributions" / Path(matches[0]["distribution_csv"]).name
            distribution = {
                row["choice"].strip().lower(): float(row["model_prob"])
                for row in read_rows(distribution_path)
            }
            output[category][method] = normalize(distribution, distribution_path)
    return output


def normalize(values: dict[str, float], source: Path) -> dict[str, float]:
    """Validate and normalize a named probability distribution."""
    array = np.asarray(list(values.values()), dtype=float)
    if not np.all(np.isfinite(array)) or np.any(array < 0) or array.sum() <= 0:
        raise ValueError(f"Invalid probability distribution: {source}")
    total = float(array.sum())
    return {name: value / total for name, value in values.items()}


def load_running_yuxiang_distribution(running_archive: Path) -> dict[str, dict[str, float]]:
    """Read the complete v3o/v3/v4b running-shoes distribution extract."""
    aliases = {method: method for method in METHODS}
    rows = read_rows(running_archive / "calibration_scatter_points.csv")
    output: dict[str, dict[str, float]] = {method: {} for method in METHODS}
    for row in rows:
        method = aliases.get(row["method"])
        if method is None:
            continue
        output[method][row["brand"].strip().lower()] = float(row["llm_simulated_choice_probability"])
    for method in METHODS:
        output[method] = normalize(output[method], running_archive / "calibration_scatter_points.csv")
    return output


def load_yuxiang_human_distributions(archive: Path, running_archive: Path) -> dict[str, dict[str, float]]:
    """Read the human reference packaged with each saved Yuxiang study."""
    summary_rows = read_rows(archive / "summary_metrics_and_output_stats.csv")
    output: dict[str, dict[str, float]] = {}
    for category in ("fast_food", "streaming_services"):
        archive_name = CATEGORIES[category]["archive_name"]
        match = next(
            row
            for row in summary_rows
            if row.get("category") == archive_name and row.get("mode") == "v3o"
        )
        distribution_path = archive / "distributions" / Path(match["distribution_csv"]).name
        output[category] = {
            row["choice"].strip().lower(): float(row["human_prob"])
            for row in read_rows(distribution_path)
        }
    running_rows = [
        row
        for row in read_rows(running_archive / "calibration_scatter_points.csv")
        if row["method"] == "direct_choice"
    ]
    output["running_shoes"] = {
        row["brand"].strip().lower(): float(row["human_observed_choice_probability"])
        for row in running_rows
    }
    return output


def validate_human_reference(yuxiang: dict[str, float], kevin_path: Path, category: str) -> None:
    """Require both studies to use the same human comparison distribution."""
    kevin = {
        row["choice"].strip().lower(): float(row["human_probability"])
        for row in read_rows(kevin_path)
    }
    if set(yuxiang) != set(kevin):
        raise ValueError(f"Human-reference products differ for {category}")
    maximum_difference = max(abs(yuxiang[name] - kevin[name]) for name in yuxiang)
    if maximum_difference > 5e-8:
        raise ValueError(
            f"Human-reference probabilities differ for {category}; maximum difference {maximum_difference:.3e}"
        )


def load_kevin_distribution(path: Path) -> dict[str, dict[str, float]]:
    """Read the three aggregate distributions from a completed Kevin run."""
    rows = [row for row in read_rows(path) if row["product"] != "__other__"]
    output: dict[str, dict[str, float]] = {}
    for method, details in METHODS.items():
        values = {
            row["product"].strip().lower(): float(row[details["aggregate_column"]])
            for row in rows
        }
        output[method] = normalize(values, path)
    return output


def gather_data(
    archive: Path,
    running_archive: Path,
    manifests: dict[str, Path],
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    """Assemble long-form distance, product-point, and replication-summary rows."""
    yy_metrics = load_yuxiang_archive_metrics(archive)
    yy_metrics["running_shoes"] = metric_values(
        read_rows(running_archive / "tv_js_hellinger_vs_human_demo_script.csv"), "mode"
    )

    yk_metrics = {
        category: metric_values(
            read_rows(archive / "graphs" / category / "tv_js_hellinger_vs_human.csv"), "method"
        )
        for category in ("fast_food", "streaming_services")
    }
    yk_metrics["running_shoes"] = metric_values(
        read_rows(running_archive / "tv_js_hellinger_vs_human.csv"), "method"
    )

    yuxiang_distributions = load_yuxiang_archive_distributions(archive)
    yuxiang_distributions["running_shoes"] = load_running_yuxiang_distribution(running_archive)
    yuxiang_humans = load_yuxiang_human_distributions(archive, running_archive)

    kk_metrics: dict[str, dict[str, dict[str, float]]] = {}
    kevin_distributions: dict[str, dict[str, dict[str, float]]] = {}
    for category, manifest_path in manifests.items():
        kk_metrics[category], aggregate_path, human_path = load_manifest_outputs(manifest_path)
        validate_human_reference(yuxiang_humans[category], human_path, category)
        kevin_distributions[category] = load_kevin_distribution(aggregate_path)

    distance_rows: list[dict[str, object]] = []
    for category in CATEGORIES:
        by_condition = {"YY": yy_metrics[category], "YK": yk_metrics[category], "KK": kk_metrics[category]}
        for method in METHODS:
            for condition in CONDITIONS:
                row: dict[str, object] = {
                    "category": category,
                    "method": method,
                    "condition": condition,
                    "data_source": "Yuxiang" if condition in {"YY", "YK"} else "Kevin",
                    "distance_script": "Yuxiang" if condition == "YY" else "Kevin",
                }
                row.update(by_condition[condition][method])
                distance_rows.append(row)

    point_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []
    for category in CATEGORIES:
        for method in METHODS:
            old = yuxiang_distributions[category][method]
            new = kevin_distributions[category][method]
            if set(old) != set(new):
                missing_from_kevin = sorted(set(old) - set(new))
                missing_from_yuxiang = sorted(set(new) - set(old))
                raise ValueError(
                    f"Product mismatch for {category}/{method}; "
                    f"missing from Kevin: {missing_from_kevin}; missing from Yuxiang: {missing_from_yuxiang}"
                )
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
                        "yuxiang_probability": f"{old_value:.10f}",
                        "kevin_probability": f"{new_value:.10f}",
                        "kevin_minus_yuxiang": f"{difference:.10f}",
                        "absolute_difference": f"{abs(difference):.10f}",
                    }
                )
            summary_rows.append(
                {
                    "category": category,
                    "method": method,
                    "tv_distance_yuxiang_to_kevin": f"{0.5 * np.abs(differences).sum():.10f}",
                    "mean_absolute_product_difference": f"{np.mean(np.abs(differences)):.10f}",
                    "pearson_product_correlation": f"{correlation:.10f}",
                }
            )
    return distance_rows, point_rows, summary_rows


def plot_distance_overview(rows: list[dict[str, object]], destination: Path) -> None:
    """Plot YY, YK, and KK distances in a category-by-metric grid."""
    figure, axes = plt.subplots(3, 3, figsize=(14.4, 11.0), sharey=True)
    x = np.arange(len(METHODS))
    offsets = {"YY": -0.16, "YK": 0.0, "KK": 0.16}
    maximum = max(float(row[metric]) for row in rows for metric in METRICS)
    upper = math.ceil((maximum + 0.05) * 10) / 10
    for row_index, (category, category_details) in enumerate(CATEGORIES.items()):
        for column_index, (metric, metric_details) in enumerate(METRICS.items()):
            axis = axes[row_index, column_index]
            for condition, condition_details in CONDITIONS.items():
                values = []
                for method in METHODS:
                    match = next(
                        row
                        for row in rows
                        if row["category"] == category
                        and row["method"] == method
                        and row["condition"] == condition
                    )
                    values.append(float(match[metric]))
                axis.scatter(
                    x + offsets[condition],
                    values,
                    s=72,
                    color=condition_details["color"],
                    marker=condition_details["marker"],
                    edgecolor="white",
                    linewidth=0.8,
                    zorder=3,
                )
            axis.set_xticks(x, [METHODS[method]["label"] for method in METHODS], rotation=16, ha="right")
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
            marker=details["marker"],
            color="none",
            markerfacecolor=details["color"],
            markeredgecolor="white",
            markersize=9,
            label=details["label"],
        )
        for details in CONDITIONS.values()
    ]
    figure.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.01))
    figure.suptitle("Distance from human preferences: data source vs. calculation script", fontsize=16, weight="bold")
    figure.text(0.5, 0.945, "Lower values mean the LLM distribution is closer to the human distribution.", ha="center")
    figure.tight_layout(rect=(0, 0.065, 1, 0.93))
    figure.savefig(destination, dpi=300, bbox_inches="tight")
    plt.close(figure)


def plot_script_agreement(rows: list[dict[str, object]], destination: Path) -> None:
    """Plot YY against YK to isolate calculation-script agreement."""
    figure, axes = plt.subplots(1, 3, figsize=(13.8, 4.8))
    for axis, (metric, details) in zip(axes, METRICS.items()):
        pairs = []
        for category in CATEGORIES:
            for method in METHODS:
                yy = next(
                    float(row[metric])
                    for row in rows
                    if row["category"] == category and row["method"] == method and row["condition"] == "YY"
                )
                yk = next(
                    float(row[metric])
                    for row in rows
                    if row["category"] == category and row["method"] == method and row["condition"] == "YK"
                )
                pairs.append((yy, yk))
                axis.scatter(
                    yy,
                    yk,
                    s=74,
                    color=CATEGORY_COLORS[category],
                    marker=METHOD_MARKERS[method],
                    edgecolor="white",
                    linewidth=0.8,
                    zorder=3,
                )
        maximum = max(max(pair) for pair in pairs)
        upper = math.ceil((maximum + 0.035) * 10) / 10
        axis.plot([0, upper], [0, upper], "--", color="#777777", linewidth=1.2, zorder=1)
        axis.set_xlim(0, upper)
        axis.set_ylim(0, upper)
        axis.set_aspect("equal", adjustable="box")
        axis.grid(alpha=0.2)
        axis.set_axisbelow(True)
        axis.set_title(details["label"], weight="semibold")
        axis.set_xlabel("Yuxiang script")
        axis.set_ylabel("Kevin script")
        max_difference = max(abs(yy - yk) for yy, yk in pairs)
        axis.text(
            0.04,
            0.93,
            f"Largest difference: {max_difference:.2e}",
            transform=axis.transAxes,
            va="top",
            fontsize=9,
            bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"},
        )
    category_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=color, markersize=8, label=CATEGORIES[key]["label"])
        for key, color in CATEGORY_COLORS.items()
    ]
    method_handles = [
        Line2D([0], [0], marker=METHOD_MARKERS[key], color="#555555", linestyle="none", markersize=8, label=details["label"])
        for key, details in METHODS.items()
    ]
    figure.legend(
        handles=category_handles + method_handles,
        loc="lower center",
        ncol=6,
        frameon=False,
        bbox_to_anchor=(0.5, -0.02),
    )
    figure.suptitle("Script agreement on the same Yuxiang synthetic data", fontsize=16, weight="bold")
    figure.tight_layout(rect=(0, 0.09, 1, 0.91))
    figure.savefig(destination, dpi=300, bbox_inches="tight")
    plt.close(figure)


def plot_study_replication(
    point_rows: list[dict[str, object]],
    summary_rows: list[dict[str, object]],
    destination: Path,
) -> None:
    """Plot product probabilities from Yuxiang's and Kevin's studies."""
    figure, axes = plt.subplots(3, 3, figsize=(14.2, 13.0))
    for row_index, (category, category_details) in enumerate(CATEGORIES.items()):
        category_points = [row for row in point_rows if row["category"] == category]
        maximum = max(
            max(float(row["yuxiang_probability"]), float(row["kevin_probability"]))
            for row in category_points
        )
        upper = max(0.2, math.ceil((maximum + max(0.025, 0.04 * maximum)) * 10) / 10)
        for column_index, (method, method_details) in enumerate(METHODS.items()):
            axis = axes[row_index, column_index]
            selected = [
                row for row in category_points if row["method"] == method
            ]
            old = np.asarray([float(row["yuxiang_probability"]) for row in selected])
            new = np.asarray([float(row["kevin_probability"]) for row in selected])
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
            largest = sorted(selected, key=lambda row: float(row["absolute_difference"]), reverse=True)[:2]
            for point in largest:
                axis.annotate(
                    str(point["product"]),
                    (float(point["yuxiang_probability"]), float(point["kevin_probability"])),
                    xytext=(5, 5),
                    textcoords="offset points",
                    fontsize=8,
                )
            summary = next(
                row for row in summary_rows if row["category"] == category and row["method"] == method
            )
            axis.text(
                0.04,
                0.94,
                f"Study TV = {float(summary['tv_distance_yuxiang_to_kevin']):.3f}\n"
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
            if column_index == 0:
                axis.set_ylabel(f"{category_details['label']}\nKevin study probability")
            else:
                axis.set_ylabel("Kevin study probability")
            if row_index == 2:
                axis.set_xlabel("Yuxiang study probability")
            else:
                axis.set_xlabel("Yuxiang study probability")
    figure.suptitle("Study replication at the product level", fontsize=16, weight="bold")
    figure.text(0.5, 0.945, "Each dot is one product; points on the dashed line have identical probabilities.", ha="center")
    figure.tight_layout(rect=(0, 0, 1, 0.93))
    figure.savefig(destination, dpi=300, bbox_inches="tight")
    plt.close(figure)


def write_readme(
    path: Path,
    distance_rows: list[dict[str, object]],
    summary_rows: list[dict[str, object]],
    archive: Path,
    running_archive: Path,
    manifests: dict[str, Path],
) -> None:
    """Write a concise, data-derived explanation beside the figures."""
    script_differences = [
        abs(
            next(
                float(row[metric])
                for row in distance_rows
                if row["category"] == category and row["method"] == method and row["condition"] == "YY"
            )
            - next(
                float(row[metric])
                for row in distance_rows
                if row["category"] == category and row["method"] == method and row["condition"] == "YK"
            )
        )
        for category in CATEGORIES
        for method in METHODS
        for metric in METRICS
    ]
    lines = [
        "# LLM preference replication graphs",
        "",
        "These files separate two possible sources of disagreement:",
        "",
        "- **YY:** Yuxiang synthetic data analyzed by Yuxiang's distance script.",
        "- **YK:** the same Yuxiang data analyzed by Kevin's distance script.",
        "- **KK:** Kevin synthetic data analyzed by Kevin's distance script.",
        "",
        "Therefore, YY versus YK isolates the calculation script. YK versus KK isolates the synthetic study data.",
        "",
        "## How this was made",
        "",
        "### 1. I used completed saved results",
        "",
        "No new LLM requests were made. The comparison reads Yuxiang's archived outputs and Kevin's three completed experiment manifests. Fast food and streaming come from Yuxiang's multi-category archive. The complete running-shoes v3o/v3/v4b data comes from the separate running-shoes archive because the multi-category archive does not contain that full set.",
        "",
        "### 2. I matched the three prompt methods",
        "",
        "The two projects use different names for the same methods:",
        "",
        "| Shared meaning | Yuxiang name | Kevin name |",
        "| --- | --- | --- |",
        "| Direct choice | `v3o` | `single_choice` |",
        "| Probability allocation | `v3` | `probabilities` |",
        "| Preference scores | `v4b` | `scores` |",
        "",
        "Product names were converted to lowercase and matched within each category. Every distribution was checked for finite, nonnegative values and normalized to sum to 1.",
        "",
        "### 3. I assembled the three comparison conditions",
        "",
        "- **YY** uses the TV, JS, and Hellinger values saved by Yuxiang's analysis.",
        "- **YK** uses the same Yuxiang response distributions but the values produced by Kevin's distance implementation.",
        "- **KK** uses Kevin's newly generated response distributions and Kevin's distance implementation.",
        "",
        "This setup changes only one thing at a time: YY versus YK changes the script while keeping the data fixed; YK versus KK changes the synthetic data while keeping the script fixed.",
        "",
        "### 4. I validated the comparison",
        "",
        "Before graphing, the tool requires each Kevin manifest to be complete, requires all three methods, requires the same product set on both sides, and verifies that Kevin and Yuxiang use the same human reference probabilities. A human-reference difference larger than 0.00000005 stops the tool instead of producing a misleading graph.",
        "",
        "### 5. I calculated product-level replication",
        "",
        "For each category and prompt method, the tool compares Yuxiang's product probabilities with Kevin's product probabilities and calculates:",
        "",
        "- **Study-to-study TV distance:** half the sum of the absolute product-probability differences. Zero means the two product distributions are identical; larger values mean more probability mass moved between products.",
        "- **Mean absolute product difference:** the average absolute probability change for one product.",
        "- **Pearson product correlation:** whether products that received relatively high probabilities in one study also received high probabilities in the other. A value near 1 means the overall product pattern is similar.",
        "",
        "TV and correlation answer different questions. Two studies can rank products similarly but assign noticeably different probability amounts, so both are shown.",
        "",
        "### 6. I created the graphs",
        "",
        "The distance overview plots the saved YY, YK, and KK values for each category, method, and metric. The script-agreement graph plots YY against YK with a diagonal equality line. The replication graph plots one point per product, with Yuxiang on the horizontal axis and Kevin on the vertical axis; points on the diagonal are exact matches. The two products with the largest absolute changes are labeled in each panel.",
        "",
        "## Graphs",
        "",
        "- `llmpref_distance_comparison.png`: TV, JS, and Hellinger distance from the human distribution. Lower is closer to humans.",
        "- `llmpref_script_agreement.png`: YY on the horizontal axis and YK on the vertical axis. The diagonal means the scripts agree.",
        "- `llmpref_study_replication.png`: product probabilities from Yuxiang's and Kevin's studies. The diagonal means exact replication.",
        "",
        "## Main finding",
        "",
        f"The largest YY-versus-YK metric difference is {max(script_differences):.3e}. This means the two distance scripts agree to ordinary displayed precision on these saved data.",
        "The larger visible differences therefore come from the newly generated synthetic responses, not from the TV/JS/Hellinger formulas.",
        "The tool also verified that both studies use the same human reference distribution in every category.",
        "",
        "## Product-level replication summary",
        "",
        "| Category | Prompt method | Study-to-study TV | Product correlation |",
        "| --- | --- | ---: | ---: |",
    ]
    for category in CATEGORIES:
        for method in METHODS:
            row = next(
                item for item in summary_rows if item["category"] == category and item["method"] == method
            )
            lines.append(
                f"| {CATEGORIES[category]['label']} | {METHODS[method]['label']} | "
                f"{float(row['tv_distance_yuxiang_to_kevin']):.3f} | "
                f"{float(row['pearson_product_correlation']):.2f} |"
            )
    lines.extend(
        [
            "",
            "A smaller study-to-study TV value and a correlation nearer 1 indicate a closer replication. These are descriptive comparisons of the saved runs, not confidence intervals or statistical significance tests.",
            "",
            "## Inputs",
            "",
            f"- Yuxiang multi-category archive: `{archive}`",
            f"- Complete Yuxiang running-shoes archive: `{running_archive}`",
        ]
    )
    for category, manifest in manifests.items():
        lines.append(f"- Kevin {CATEGORIES[category]['label'].lower()} manifest: `{manifest}`")
    lines.extend(
        [
            "",
            "Supporting tables:",
            "",
            "- `llmpref_comparison_distances.csv` contains every YY/YK/KK distance point.",
            "- `llmpref_replication_points.csv` contains every product-level comparison point.",
            "- `llmpref_replication_summary.csv` contains the study-to-study TV, mean absolute difference, and correlation.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    """Create the three comparison graphs and their supporting tables."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive",
        type=Path,
        default=WORKSPACE_ROOT / "extract_three_categories_nolocation_20261003",
        help="Yuxiang's multi-category saved-output archive",
    )
    parser.add_argument(
        "--running-archive",
        type=Path,
        default=PROJECT_ROOT / "outputs/extract_runningshoes_v3o_v3_v4b_20260921",
        help="Complete Yuxiang running-shoes v3o/v3/v4b extract",
    )
    for category, details in CATEGORIES.items():
        parser.add_argument(
            f"--{category.replace('_', '-')}-manifest",
            type=Path,
            default=details["manifest"],
            help=f"Completed Kevin {details['label'].lower()} manifest",
        )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=WORKSPACE_ROOT,
        help="Destination directory; defaults to the shared Darden parent folder",
    )
    args = parser.parse_args()

    archive = args.archive.expanduser().resolve()
    running_archive = args.running_archive.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifests = {
        category: getattr(args, f"{category}_manifest").expanduser().resolve()
        for category in CATEGORIES
    }

    distance_rows, point_rows, summary_rows = gather_data(archive, running_archive, manifests)

    distance_csv = output_dir / "llmpref_comparison_distances.csv"
    point_csv = output_dir / "llmpref_replication_points.csv"
    summary_csv = output_dir / "llmpref_replication_summary.csv"
    overview_png = output_dir / "llmpref_distance_comparison.png"
    agreement_png = output_dir / "llmpref_script_agreement.png"
    replication_png = output_dir / "llmpref_study_replication.png"
    readme = output_dir / "llmpref_comparison_README.md"

    write_rows(distance_csv, distance_rows)
    write_rows(point_csv, point_rows)
    write_rows(summary_csv, summary_rows)
    plot_distance_overview(distance_rows, overview_png)
    plot_script_agreement(distance_rows, agreement_png)
    plot_study_replication(point_rows, summary_rows, replication_png)
    write_readme(readme, distance_rows, summary_rows, archive, running_archive, manifests)

    for path in (overview_png, agreement_png, replication_png, distance_csv, point_csv, summary_csv, readme):
        print(path)


if __name__ == "__main__":
    main()
