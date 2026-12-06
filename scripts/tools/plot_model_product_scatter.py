"""Plot human versus model product shares for several models, one figure per category.

Each figure is a grid with one row per model and one column per prompt style. Each
point is one product: x is its human share, y is its aggregate model share. Points on
the diagonal match humans exactly. Each model folder must contain one
completed manifest per category (the layout written by ``run_all.sh --output-dir``).
The tool reads saved outputs only and makes no model or API requests.

Example:
    python -m scripts.tools.plot_model_product_scatter \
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
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.tools.plot_model_comparison import MUTED, TEXT, parse_model
from scripts.tools.plot_replication_comparison import CATEGORIES, METHODS, load_manifest_outputs
from scripts.tools.plot_saved_run_comparison import discover_manifests

# Same fixed color order as the distance chart; shapes add a non-color cue.
MODEL_STYLES = [
    {"color": "#2a78d6", "marker": "o"},
    {"color": "#eb6834", "marker": "s"},
    {"color": "#1baf7a", "marker": "^"},
]
# Shares span roughly 0.003 to 0.9, so both axes use a symlog scale: logarithmic above
# LINTHRESH (spreads the many small shares apart) and linear below it, so a share of
# exactly zero still has a place on the chart.
LINTHRESH = 0.005
TICKS = [0, 0.01, 0.03, 0.1, 0.3, 1.0]
LABEL_FONTSIZE = 6.5


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def gather(models: list[tuple[str, Path]]) -> list[dict[str, object]]:
    """Return one row per category, model, prompt style, and product."""
    rows: list[dict[str, object]] = []
    for label, folder in models:
        manifests = discover_manifests(folder)
        for category in CATEGORIES:
            _, aggregate_path, human_path = load_manifest_outputs(manifests[category])
            human = {row["choice"]: float(row["human_probability"]) for row in read_csv(human_path)}
            for row in read_csv(aggregate_path):
                product = row["product"]
                for method, details in METHODS.items():
                    rows.append(
                        {
                            "category": category,
                            "model": label,
                            "method": method,
                            "product": product,
                            "human_share": human.get(product, 0.0),
                            "model_share": float(row[details["aggregate_column"]] or 0.0),
                        }
                    )
    return rows


def style_share_axis(axis_kind: object, upper: float) -> None:
    """Apply the shared symlog scale, tick positions, and decimal labels to one axis."""
    axis_kind.set_major_locator(FixedLocator([tick for tick in TICKS if tick <= upper]))
    axis_kind.set_minor_locator(NullLocator())
    axis_kind.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))


def label_points(axis: plt.Axes, points: list[dict[str, object]]) -> None:
    """Name every product, nudging each label until it overlaps no other label or point."""
    renderer = axis.figure.canvas.get_renderer()
    to_pixels = axis.transData.transform
    pixels_per_point = axis.figure.dpi / 72
    frame = axis.get_window_extent(renderer)
    anchors = [(float(r["human_share"]), float(r["model_share"])) for r in points]
    anchor_pixels = [to_pixels(anchor) for anchor in anchors]
    # Treat every marker as an obstacle so labels never cover a point.
    radius = 4 * pixels_per_point
    blocked = [(x - radius, y - radius, x + radius, y + radius) for x, y in anchor_pixels]

    def overlaps(box: tuple[float, float, float, float]) -> bool:
        if box[0] < frame.x0 or box[2] > frame.x1 or box[1] < frame.y0 or box[3] > frame.y1:
            return True
        return any(box[0] < b[2] and b[0] < box[2] and box[1] < b[3] and b[1] < box[3] for b in blocked)

    # Place the highest points first; they tend to be the most spread out.
    order = sorted(range(len(points)), key=lambda i: -anchor_pixels[i][1])
    for index in order:
        name = str(points[index]["product"]).strip("_").title()
        probe = axis.text(0, 0, name, fontsize=LABEL_FONTSIZE)
        extent = probe.get_window_extent(renderer)
        probe.remove()
        width, height = extent.width, extent.height
        gap = 4 * pixels_per_point
        x_pixel, y_pixel = anchor_pixels[index]

        chosen = None
        for step in range(0, 25):
            for direction in ((0,) if step == 0 else (1, -1)):
                shift = direction * step * height * 0.9
                for side in (1, -1):  # right of the point, then left
                    left = x_pixel + gap if side == 1 else x_pixel - gap - width
                    box = (left, y_pixel + shift - height / 2, left + width, y_pixel + shift + height / 2)
                    if not overlaps(box):
                        chosen = (side, shift, box)
                        break
                if chosen:
                    break
            if chosen:
                break
        if chosen is None:
            continue
        side, shift, box = chosen
        blocked.append(box)
        axis.annotate(
            name,
            anchors[index],
            xytext=(side * gap / pixels_per_point, shift / pixels_per_point),
            textcoords="offset points",
            ha="left" if side == 1 else "right",
            va="center",
            fontsize=LABEL_FONTSIZE,
            color=TEXT,
            zorder=4,
            arrowprops=(
                {"arrowstyle": "-", "color": MUTED, "linewidth": 0.4, "shrinkA": 0, "shrinkB": 2}
                if abs(shift) > height
                else None
            ),
        )


def draw_panel(axis: plt.Axes, points: list[dict[str, object]], x_upper: float, style: dict[str, str]) -> None:
    """Draw one human-vs-model scatter panel with the diagonal and product labels."""
    lower = -LINTHRESH * 0.3
    y_upper = max(float(r["model_share"]) for r in points) * 1.6

    axis.set_xscale("symlog", linthresh=LINTHRESH, linscale=0.3)
    axis.set_yscale("symlog", linthresh=LINTHRESH, linscale=0.3)
    axis.set_xlim(lower, x_upper)
    axis.set_ylim(lower, y_upper)
    style_share_axis(axis.xaxis, x_upper)
    style_share_axis(axis.yaxis, y_upper)

    line_end = max(x_upper, y_upper)
    axis.plot([0, line_end], [0, line_end], color=MUTED, linewidth=1, linestyle="--", zorder=1)
    axis.scatter(
        [float(r["human_share"]) for r in points],
        [float(r["model_share"]) for r in points],
        s=34,
        color=style["color"],
        marker=style["marker"],
        edgecolor="white",
        linewidth=0.6,
        zorder=3,
    )
    label_points(axis, points)

    axis.grid(alpha=0.22)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)


def finish_grid_figure(figure: plt.Figure, title: str, destination: Path) -> None:
    """Add the shared title and reading note, then save."""
    figure.suptitle(title, fontsize=16, weight="bold")
    figure.text(
        0.5,
        0.958,
        "Each point is one product. Above the dashed line = model over-picks it; below = under-picks it.\n"
        "Both axes are log-scaled so small shares spread out; a share of 0 sits on the axis line.",
        ha="center",
        va="top",
        color=MUTED,
    )
    figure.savefig(destination, dpi=300, bbox_inches="tight")
    plt.close(figure)


def plot_category(rows: list[dict[str, object]], labels: list[str], category: str, destination: Path) -> None:
    """Draw one figure: a row per model, a column per prompt style, every product labeled."""
    # __other__ has no human share and sits at (0, 0), so leave it off the chart.
    selected = [row for row in rows if row["category"] == category and row["product"] != "__other__"]
    methods = list(METHODS.items())
    # Human share is identical in every panel, so all panels share one x range; the model
    # share differs per panel, so each y range fits its own data.
    x_upper = max(float(r["human_share"]) for r in selected) * 1.6

    figure, axes = plt.subplots(len(labels), len(methods), figsize=(16, 5.2 * len(labels)), squeeze=False)
    figure.subplots_adjust(left=0.08, right=0.98, top=0.9, bottom=0.07, wspace=0.18, hspace=0.22)

    for row_index, label in enumerate(labels):
        style = MODEL_STYLES[row_index % len(MODEL_STYLES)]
        for column_index, (method, method_details) in enumerate(methods):
            axis = axes[row_index][column_index]
            points = [r for r in selected if r["model"] == label and r["method"] == method]
            draw_panel(axis, points, x_upper, style)
            if row_index == 0:
                axis.set_title(method_details["label"], fontsize=13, weight="bold", color=TEXT, pad=10)
            if row_index == len(labels) - 1:
                axis.set_xlabel("Human share")
            if column_index == 0:
                axis.set_ylabel("Model share")
                axis.annotate(label, xy=(-0.24, 0.5), xycoords="axes fraction", rotation=90,
                              ha="center", va="center", fontsize=14, weight="bold", color=style["color"])

    finish_grid_figure(figure, f"{CATEGORIES[category]['label']}: human vs model share by product", destination)


def plot_model(rows: list[dict[str, object]], label: str, style: dict[str, str], destination: Path) -> None:
    """Draw one figure for one model: a row per category, a column per prompt style."""
    selected = [row for row in rows if row["model"] == label and row["product"] != "__other__"]
    categories = [category for category in CATEGORIES if any(r["category"] == category for r in selected)]
    methods = list(METHODS.items())

    figure, axes = plt.subplots(len(categories), len(methods), figsize=(16, 5.2 * len(categories)), squeeze=False)
    figure.subplots_adjust(left=0.08, right=0.98, top=0.9, bottom=0.07, wspace=0.18, hspace=0.22)

    for row_index, category in enumerate(categories):
        in_category = [r for r in selected if r["category"] == category]
        # Human shares differ by category, so each row gets its own x range.
        x_upper = max(float(r["human_share"]) for r in in_category) * 1.6
        for column_index, (method, method_details) in enumerate(methods):
            axis = axes[row_index][column_index]
            points = [r for r in in_category if r["method"] == method]
            draw_panel(axis, points, x_upper, style)
            if row_index == 0:
                axis.set_title(method_details["label"], fontsize=13, weight="bold", color=TEXT, pad=10)
            if row_index == len(categories) - 1:
                axis.set_xlabel("Human share")
            if column_index == 0:
                axis.set_ylabel("Model share")
                axis.annotate(CATEGORIES[category]["label"], xy=(-0.24, 0.5), xycoords="axes fraction",
                              rotation=90, ha="center", va="center", fontsize=14, weight="bold", color=TEXT)

    finish_grid_figure(figure, f"{label}: human vs model share by product", destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="+", type=parse_model, metavar="LABEL=FOLDER")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--by",
        choices=("category", "model"),
        default="category",
        help="One figure per category (rows = models) or one figure per model (rows = categories)",
    )
    args = parser.parse_args()

    labels = [label for label, _ in args.models]
    if len(set(labels)) != len(labels):
        parser.error("Model labels must be unique")
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = gather(args.models)
    csv_path = output_dir / "model_product_shares.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(csv_path)

    if args.by == "model":
        for index, label in enumerate(labels):
            slug = "".join(ch if ch.isalnum() or ch in "-." else "_" for ch in label)
            destination = output_dir / f"{slug}_human_vs_model_scatter.png"
            plot_model(rows, label, MODEL_STYLES[index % len(MODEL_STYLES)], destination)
            print(destination)
        return

    for category in CATEGORIES:
        destination = output_dir / f"{category}_human_vs_model_scatter.png"
        plot_category(rows, labels, category, destination)
        print(destination)


if __name__ == "__main__":
    main()
