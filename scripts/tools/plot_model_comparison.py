"""Compare stage-2 distance metrics across several models, one chart per category.

Each model folder must contain one completed manifest for fast food, streaming
services, and running shoes (the layout written by ``run_all.sh --output-dir``).
The tool reads saved outputs only and makes no model or API requests.

Example:
    python -m scripts.tools.plot_model_comparison \
        Luna=outputs/luna Terra=outputs/terra Sol=outputs/sol \
        --output-dir outputs/compare/models
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.tools.plot_replication_comparison import CATEGORIES, METHODS, METRICS, load_manifest_outputs
from scripts.tools.plot_saved_run_comparison import discover_manifests

# Fixed categorical order (validated: blue, orange, aqua); hatches add a non-color cue.
MODEL_STYLES = [
    {"color": "#2a78d6", "hatch": ""},
    {"color": "#eb6834", "hatch": "//"},
    {"color": "#1baf7a", "hatch": ".."},
]
TEXT = "#0b0b0b"
MUTED = "#52514e"


def parse_model(value: str) -> tuple[str, Path]:
    """Parse LABEL=FOLDER."""
    label, separator, folder = value.partition("=")
    if not separator or not label or not folder:
        raise argparse.ArgumentTypeError("Use LABEL=FOLDER, e.g. Luna=outputs/luna")
    return label, Path(folder).expanduser().resolve()


def gather(models: list[tuple[str, Path]]) -> list[dict[str, object]]:
    """Read every model's stage-2 metrics for every category."""
    rows: list[dict[str, object]] = []
    for label, folder in models:
        manifests = discover_manifests(folder)
        for category in CATEGORIES:
            metrics, _, _ = load_manifest_outputs(manifests[category])
            for method in METHODS:
                rows.append({"category": category, "model": label, "method": method, **metrics[method]})
    return rows


def plot_category(rows: list[dict[str, object]], labels: list[str], category: str, destination: Path) -> None:
    """Draw one figure: a panel per metric, grouped bars per prompt style."""
    selected = [row for row in rows if row["category"] == category]
    upper = max(float(row[metric]) for row in selected for metric in METRICS) * 1.18
    x = np.arange(len(METHODS))
    width = 0.8 / len(labels)

    figure, axes = plt.subplots(1, len(METRICS), figsize=(14, 4.8), sharey=True)
    for axis, (metric, metric_details) in zip(axes, METRICS.items()):
        for index, label in enumerate(labels):
            style = MODEL_STYLES[index % len(MODEL_STYLES)]
            values = [
                next(float(r[metric]) for r in selected if r["model"] == label and r["method"] == method)
                for method in METHODS
            ]
            positions = x + (index - (len(labels) - 1) / 2) * width
            bars = axis.bar(
                positions,
                values,
                width=width * 0.92,
                color=style["color"],
                hatch=style["hatch"],
                edgecolor="white",
                linewidth=0.8,
                label=label,
                zorder=3,
            )
            axis.bar_label(bars, labels=[f"{v:.2f}" for v in values], padding=2, fontsize=7.5, color=MUTED)
        axis.set_xticks(x, [details["label"] for details in METHODS.values()])
        axis.set_title(metric_details["label"], fontsize=12, weight="bold", color=TEXT)
        axis.set_ylim(0, upper)
        axis.grid(axis="y", alpha=0.22)
        axis.set_axisbelow(True)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
    axes[0].set_ylabel("Distance from humans (lower is closer)")

    handles, legend_labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, legend_labels, loc="lower center", ncol=len(labels), frameon=False, bbox_to_anchor=(0.5, -0.02))
    figure.suptitle(f"{CATEGORIES[category]['label']}: distance from human preferences by model", fontsize=15, weight="bold")
    figure.tight_layout(rect=(0, 0.07, 1, 0.95))
    figure.savefig(destination, dpi=300, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="+", type=parse_model, metavar="LABEL=FOLDER")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    labels = [label for label, _ in args.models]
    if len(set(labels)) != len(labels):
        parser.error("Model labels must be unique")
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = gather(args.models)
    csv_path = output_dir / "model_distance_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["category", "model", "method", *METRICS])
        writer.writeheader()
        writer.writerows(rows)
    print(csv_path)

    for category in CATEGORIES:
        destination = output_dir / f"{category}_model_distance_comparison.png"
        plot_category(rows, labels, category, destination)
        print(destination)


if __name__ == "__main__":
    main()
