"""Compare stage-3 Aitchison decompositions across models and prompt styles.

Top row: one scatter per prompt style. The x-axis is the ranking angle (0 = same
ranking as people, 90 = unrelated) and the y-axis is the scale ratio (1 = as
decisive as people). Colour is the model, marker shape the category.
Bottom row: the matching squared Aitchison distance, stacked into its ranking
(direction) and confidence (scale) parts.

Every folder is searched recursively for ``comparison/03_decomposition.csv``.
Saved outputs only; no model or API requests.

Example:
    python -m scripts.tools.plot_stage3_comparison outputs/gpt-56 outputs/sol \
        --output-dir outputs/compare/stage3
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, NullLocator
import matplotlib.pyplot as plt
import numpy as np

MODES = {
    "v3o": "Single choice",
    "v3": "Probabilities",
    "v4b": "Scores",
}
CATEGORIES = {
    "running_shoes": {"label": "Running shoes", "marker": "o"},
    "fast_food": {"label": "Fast food", "marker": "s"},
    "streaming_services": {"label": "Streaming", "marker": "^"},
}
# Validated categorical order (light surface): blue, orange, aqua, yellow, magenta.
MODEL_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
TEXT = "#0b0b0b"
MUTED = "#52514e"
GRID = "#e6e6e6"
REFERENCE = "#969696"
SCALE_TICKS = [0.4, 0.5, 0.7, 1, 1.5, 2, 3]


def gather(folders: list[Path]) -> list[dict[str, object]]:
    """Read every stage-3 comparison row under the given folders."""
    rows: list[dict[str, object]] = []
    for folder in folders:
        for path in sorted(folder.rglob("comparison/03_decomposition.csv")):
            manifest = json.loads((path.parent.parent / "manifest.json").read_text(encoding="utf-8"))
            category = manifest.get("category")
            if category not in CATEGORIES:
                continue
            with path.open(newline="", encoding="utf-8") as handle:
                for row in csv.DictReader(handle):
                    if row["mode"] not in MODES:
                        continue
                    rows.append(
                        {
                            "model": row["model"],
                            "category": category,
                            "mode": row["mode"],
                            "angle_deg": float(row["angle_deg"]),
                            "scale_ratio": float(row["scale_ratio_model_over_human"]),
                            "distance_sq": float(row["aitchison_distance_sq"]),
                            "direction_sq": float(row["direction_component_sq"]),
                            "scale_sq": float(row["scale_component_sq"]),
                            "source": str(path),
                        }
                    )
    keys = [(r["model"], r["category"], r["mode"]) for r in rows]
    duplicates = sorted({k for k in keys if keys.count(k) > 1})
    if duplicates:
        raise ValueError(f"More than one run for: {duplicates}")
    return rows


def style_axis(axis) -> None:
    axis.grid(color=GRID, linewidth=0.6)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(REFERENCE)
    axis.tick_params(colors=MUTED, labelsize=8.5)


def plot(rows: list[dict[str, object]], models: list[str], destination: Path) -> None:
    colors = {model: MODEL_COLORS[i] for i, model in enumerate(models)}
    lookup = {(r["model"], r["category"], r["mode"]): r for r in rows}
    ratios = [float(r["scale_ratio"]) for r in rows]
    y_low, y_high = min(min(ratios), 1) / 1.15, max(max(ratios), 1) * 1.15
    x_high = max(100.0, max(float(r["angle_deg"]) for r in rows) + 5)

    figure, axes = plt.subplots(
        2, len(MODES), figsize=(15, 9.6), gridspec_kw={"height_ratios": [1.15, 1], "hspace": 0.42, "wspace": 0.18}
    )

    # Top row: direction (angle) vs scale ratio.
    for column, (mode, mode_label) in enumerate(MODES.items()):
        axis = axes[0, column]
        style_axis(axis)
        axis.set_yscale("log")
        axis.set_xlim(0, x_high)
        axis.set_ylim(y_low, y_high)
        axis.yaxis.set_major_locator(FixedLocator([t for t in SCALE_TICKS if y_low <= t <= y_high]))
        axis.yaxis.set_minor_locator(NullLocator())
        axis.set_yticklabels([f"{t:g}×" for t in SCALE_TICKS if y_low <= t <= y_high])
        axis.axhline(1, color=REFERENCE, linewidth=0.9, zorder=1)
        axis.axvline(90, color=REFERENCE, linewidth=0.9, zorder=1)
        axis.text(89, y_high / 1.04, "unrelated\nranking", ha="right", va="top", fontsize=7.5, color=MUTED)
        axis.text(88, 1.04, "↑ overconfident", ha="right", va="bottom", fontsize=7.5, color=MUTED)
        axis.text(88, 1 / 1.04, "↓ too flat", ha="right", va="top", fontsize=7.5, color=MUTED)
        axis.scatter([0], [1], marker="*", s=260, color=TEXT, clip_on=False, zorder=5)
        axis.annotate("people", (0, 1), xytext=(7, 6), textcoords="offset points", fontsize=8, color=TEXT)
        for model in models:
            for category, details in CATEGORIES.items():
                row = lookup.get((model, category, mode))
                if row is None:
                    continue
                axis.scatter(
                    row["angle_deg"],
                    row["scale_ratio"],
                    marker=details["marker"],
                    s=70,
                    color=colors[model],
                    edgecolors="white",
                    linewidths=1.2,
                    zorder=4,
                )
        axis.set_title(mode_label, fontsize=13, weight="bold", color=TEXT, loc="left")
        axis.set_xlabel("Ranking angle vs people (degrees, lower = closer)", fontsize=9, color=MUTED)
        if column == 0:
            axis.set_ylabel("Confidence vs people (scale ratio)", fontsize=9, color=MUTED)

    # Bottom row: squared distance split into ranking and confidence parts.
    width = 0.8 / len(models)
    x = np.arange(len(CATEGORIES))
    for column, mode in enumerate(MODES):
        axis = axes[1, column]
        style_axis(axis)
        axis.grid(axis="x", visible=False)
        for index, model in enumerate(models):
            positions = x + (index - (len(models) - 1) / 2) * width
            direction = [lookup[(model, c, mode)]["direction_sq"] if (model, c, mode) in lookup else 0 for c in CATEGORIES]
            scale = [lookup[(model, c, mode)]["scale_sq"] if (model, c, mode) in lookup else 0 for c in CATEGORIES]
            axis.bar(positions, direction, width=width * 0.9, color=colors[model], edgecolor="white", linewidth=1, zorder=3)
            axis.bar(
                positions,
                scale,
                bottom=direction,
                width=width * 0.9,
                color=colors[model],
                alpha=0.35,
                hatch="////",
                edgecolor="white",
                linewidth=1,
                zorder=3,
            )
        axis.set_xticks(x, [details["label"] for details in CATEGORIES.values()], fontsize=9, color=TEXT)
        axis.tick_params(axis="x", length=0)
        axis.set_ylim(0, None)
        if column == 0:
            axis.set_ylabel("Squared Aitchison distance\n(lower = closer; y-axes differ)", fontsize=9, color=MUTED)

    model_handles = [Line2D([], [], marker="o", linestyle="", markersize=8, color=colors[m], label=m) for m in models]
    category_handles = [
        Line2D([], [], marker=d["marker"], linestyle="", markersize=8, color=MUTED, label=d["label"])
        for d in CATEGORIES.values()
    ]
    part_handles = [
        Patch(facecolor=MUTED, label="Ranking error (direction)"),
        Patch(facecolor=MUTED, alpha=0.35, hatch="////", edgecolor="white", label="Confidence error (scale)"),
    ]
    figure.legend(
        handles=model_handles + category_handles,
        loc="upper center",
        ncol=len(models) + len(CATEGORIES),
        frameon=False,
        bbox_to_anchor=(0.5, 0.955),
        fontsize=9,
    )
    figure.legend(handles=part_handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0), fontsize=9)
    figure.suptitle(
        "Stage 3: how each model's preferences differ from people's, by prompt style",
        fontsize=15,
        weight="bold",
        color=TEXT,
        y=0.995,
    )
    figure.savefig(destination, dpi=200, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", nargs="+", type=Path, metavar="FOLDER")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    folders = [folder.expanduser().resolve() for folder in args.folders]
    rows = gather(folders)
    if not rows:
        parser.error("No comparison/03_decomposition.csv files found")
    models = sorted({str(r["model"]) for r in rows})
    if len(models) > len(MODEL_COLORS):
        parser.error(f"At most {len(MODEL_COLORS)} models per figure; found {len(models)}")

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "stage3_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        fields = ["model", "category", "mode", "angle_deg", "scale_ratio", "distance_sq", "direction_sq", "scale_sq", "source"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: (r["mode"], r["category"], r["model"])))
    print(csv_path)

    destination = output_dir / "stage3_comparison.png"
    plot(rows, models, destination)
    print(destination)


if __name__ == "__main__":
    main()
