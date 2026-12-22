"""Draw the stage-4 Aitchison sphere results.

Writes two PNGs into the sphere output folder:
- aitchison_sphere_dotplot.png: circle area (% of sphere) for every model run,
  one dot per category, against the random-dots baseline.
- aitchison_sphere_examples.png: the tightest and loosest runs drawn on a
  3D sphere, showing the three format dots and their smallest enclosing circle.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from scripts.shared.common import PROJECT_ROOT
from scripts.tools.summarize_aitchison_sphere import DEFAULT_OUTPUT, collect

SURFACE, TEXT, TEXT_2, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
CATEGORY_COLORS = {"running_shoes": "#257de0", "streaming_services": "#f47230", "fast_food": "#00b894"}
CATEGORY_NAMES = {"running_shoes": "Running shoes", "streaming_services": "Streaming services", "fast_food": "Fast food"}
FORMATS = {"v3o": ("Single choice", "o"), "v3": ("Probability", "s"), "v4b": ("Ratings", "^")}
CAP_COLOR, CAP_FILL = "#257de0", "#cce3fd"
POINTS_FILE = "weighted_aitchison_sphere_points_results.csv"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2, "xtick.color": TEXT_2,
    "ytick.color": TEXT, "text.color": TEXT, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
})


def row_labels(rows: list[dict]) -> list[str]:
    """Model name per row, with the run group appended when a model has several groups."""
    groups: dict[str, set] = {}
    for row in rows:
        groups.setdefault(row["model"], set()).add(row["run_group"])
    labels = []
    for row in rows:
        name = row["model"].split(":", 1)[-1]
        if len(groups[row["model"]]) > 1:
            name += f" ({row['run_group'].rsplit('/', 1)[-1]})"
        labels.append(name)
    return labels


def dotplot(rows: list[dict], path: Path) -> None:
    """One row per model run, one dot per category, plus the random baseline."""
    labels = row_labels(rows)
    order = sorted(set(labels))
    y_of = {label: len(order) - 1 - i for i, label in enumerate(order)}
    baseline = float(np.mean([float(r["null_mean_cap_area_pct"]) for r in rows]))

    fig, ax = plt.subplots(figsize=(9, 0.42 * len(order) + 2.2))
    for label in order:
        values = [float(r["cap_area_pct"]) for r, l in zip(rows, labels) if l == label]
        ax.plot([min(values), max(values)], [y_of[label]] * 2, color=GRID, lw=2, zorder=1)
    for row, label in zip(rows, labels):
        ax.scatter(float(row["cap_area_pct"]), y_of[label], s=70, color=CATEGORY_COLORS[row["category"]],
                   edgecolors=SURFACE, linewidths=2, zorder=3)

    ax.axvline(baseline, color=TEXT_2, lw=1.5, ls=(0, (6, 4)), zorder=2)
    ax.text(baseline - 0.3, len(order) - 0.35, f"Random dots: {baseline:.1f}%", ha="right", va="bottom",
            color=TEXT_2, fontsize=9)

    ax.set_yticks([y_of[l] for l in order], order)
    ax.set_ylim(-0.6, len(order) - 0.1)
    ax.set_xlim(0, max(baseline, max(float(r["cap_area_pct"]) for r in rows)) * 1.08)
    ax.set_xlabel("Smallest circle around the 3 format dots (% of sphere surface)")
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)

    handles = [Line2D([], [], marker="o", ls="", markersize=8, markerfacecolor=c, markeredgecolor=SURFACE,
                      label=CATEGORY_NAMES[k]) for k, c in CATEGORY_COLORS.items()]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False,
              handletextpad=0.3, columnspacing=1.4)
    fig.suptitle("How closely the 3 elicitation formats agree on preference structure",
                 x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.01, 0.905, "Each format's preferences become one direction on a unit sphere; "
             "a smaller circle means the formats agree more.", ha="left", color=TEXT_2, fontsize=9.5)
    fig.subplots_adjust(left=0.21, right=0.98, top=0.83, bottom=0.12)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def rotation_to(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Rotation matrix taking unit vector a onto unit vector b."""
    v, c = np.cross(a, b), float(a @ b)
    if c < -1 + 1e-9:
        axis = np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0])
        axis /= np.linalg.norm(axis)
        return 2 * np.outer(axis, axis) - np.eye(3)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / (1 + c)


def front_segments(ax, curve: np.ndarray, **style) -> None:
    """Draw only the parts of a 3D curve facing the viewer (z > 0), projected to x, y."""
    visible = curve[:, 2] > 0
    start = None
    for i, flag in enumerate(np.append(visible, False)):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            ax.plot(curve[start:i, 0], curve[start:i, 1], **style)
            start = None


def draw_sphere(ax, points: dict, row: dict, title: str) -> None:
    """Orthographic view of the sphere with the three dots and their enclosing circle."""
    target = np.array([0.0, 0.3, 1.0])
    target /= np.linalg.norm(target)
    rot = rotation_to(points["cap_centre"], target)
    t = np.linspace(0, 2 * np.pi, 361)

    # Globe: outline plus a graticule tilted toward the viewer.
    ax.plot(np.cos(t), np.sin(t), color=TEXT_2, lw=1)
    tilt = np.radians(25)
    tilt_x = np.array([[1, 0, 0], [0, np.cos(tilt), -np.sin(tilt)], [0, np.sin(tilt), np.cos(tilt)]])
    for lat in np.radians(np.arange(-60, 61, 30)):
        ring = np.stack([np.cos(lat) * np.cos(t), np.full_like(t, np.sin(lat)), np.cos(lat) * np.sin(t)], axis=1)
        front_segments(ax, ring @ tilt_x.T, color=GRID, lw=0.8)
    for lon in np.radians(np.arange(0, 180, 30)):
        meridian = np.stack([np.cos(t) * np.cos(lon), np.sin(t), np.cos(t) * np.sin(lon)], axis=1)
        front_segments(ax, meridian @ tilt_x.T, color=GRID, lw=0.8)

    # Enclosing circle on the sphere surface.
    radius = np.radians(float(row["cap_radius_deg"]))
    e1 = np.cross(target, [1.0, 0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(target, e1)
    circle = (np.cos(radius) * target[None, :]
              + np.sin(radius) * (np.cos(t)[:, None] * e1 + np.sin(t)[:, None] * e2))
    ax.fill(circle[:, 0], circle[:, 1], color=CAP_FILL, alpha=0.7, lw=0, zorder=2)
    ax.plot(circle[:, 0], circle[:, 1], color=CAP_COLOR, lw=2, zorder=3)

    for mode, (name, marker) in FORMATS.items():
        x, y, _ = rot @ points[mode]
        ax.scatter(x, y, marker=marker, s=60, color=TEXT, edgecolors=SURFACE, linewidths=1.5, zorder=4)

    ax.set_title(title, loc="left", fontsize=10.5, color=TEXT, pad=8)
    ax.text(0, -1.17, f"{float(row['cap_area_pct']):.1f}% of the sphere", ha="center", va="top",
            fontsize=15, fontweight="bold")
    ax.text(0, -1.36, f"circle radius {float(row['cap_radius_deg']):.1f}°", ha="center", va="top",
            fontsize=9.5, color=TEXT_2)
    ax.set_xlim(-1.08, 1.08)
    ax.set_ylim(-1.5, 1.08)
    ax.set_aspect("equal")
    ax.axis("off")


def read_points(outputs_root: Path, row: dict) -> dict:
    """Load one run's 3D dot and cap-centre coordinates written by stage 4."""
    path = (outputs_root / row["source"]).parent / POINTS_FILE
    with path.open(encoding="utf-8") as handle:
        return {r["point"]: np.array([float(r[k]) for k in "xyz"]) for r in csv.DictReader(handle)}


def examples(rows: list[dict], outputs_root: Path, path: Path) -> None:
    """Draw the tightest and loosest runs side by side."""
    labels = dict(zip((id(r) for r in rows), row_labels(rows)))
    tight = min(rows, key=lambda r: float(r["cap_area_pct"]))
    loose = max(rows, key=lambda r: float(r["cap_area_pct"]))

    fig, axes = plt.subplots(1, 2, figsize=(10, 5.9))
    for ax, row, kind in ((axes[0], tight, "Tightest"), (axes[1], loose, "Loosest")):
        title = f"{kind}: {labels[id(row)]}, {CATEGORY_NAMES.get(row['category'], row['category']).lower()}"
        draw_sphere(ax, read_points(outputs_root, row), row, title)

    handles = [Line2D([], [], marker=m, ls="", markersize=8, color=TEXT, markeredgecolor=SURFACE, label=n)
               for n, m in FORMATS.values()]
    handles.append(Line2D([], [], color=CAP_COLOR, lw=2, label="Smallest enclosing circle"))
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Each format is one dot on the sphere; the circle holds all three",
                 x=0.02, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.02, 0.905, "Angles between the dots are exact; the sphere's orientation is arbitrary.",
             ha="left", color=TEXT_2, fontsize=9.5)
    fig.tight_layout(rect=(0, 0.06, 1, 0.9))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    """Write both figures."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--outputs", type=Path, default=PROJECT_ROOT / "outputs", help="folder holding saved runs")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT, help="folder for the figures")
    args = parser.parse_args()

    rows, _ = collect(args.outputs)
    rows = [r for r in rows if r["category"] in CATEGORY_COLORS]
    if not rows:
        raise SystemExit("No stage-4 sphere results found; run stage 4 first.")
    args.out.mkdir(parents=True, exist_ok=True)
    dotplot(rows, args.out / "aitchison_sphere_dotplot.png")
    examples(rows, args.outputs, args.out / "aitchison_sphere_examples.png")
    print(f"Wrote figures to {args.out}")


if __name__ == "__main__":
    main()
