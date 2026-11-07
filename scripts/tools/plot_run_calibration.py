"""Tool for creating calibration plots from a completed pipeline run."""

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

from scripts.shared.common import PROJECT_ROOT, load_category, load_profiles, match_alias, profile_weight


STYLES = {
    "single_choice": ("direct_choice", "direct choice", "#F2A04A"),
    "probabilities": ("prob_elic", "prob elic", "#2F7D5C"),
    "scores": ("preference", "preference", "#F04E50"),
}


def recorded_path(record: dict, root: Path) -> Path:
    """Resolve either a referenced input or experiment-local manifest artifact."""
    return Path(record["source_path"]) if "source_path" in record else root / record["path"]


def human_distribution(path: Path, choice_column: str, choices: list[str], aliases: dict[str, str]) -> np.ndarray:
    """Build a normalized human reference distribution from a profile CSV."""
    counts = dict.fromkeys(choices, 0.0)
    for profile in load_profiles(path):
        columns = {key.casefold(): key for key in profile}
        raw = profile[columns[choice_column.casefold()]]
        choice = match_alias(raw, aliases)
        if choice is not None:
            counts[choice] += profile_weight(profile)
    total = sum(counts.values())
    if total <= 0:
        raise ValueError("Human profile file has no recognized positive-weight choices")
    return np.asarray([counts[c] / total for c in choices], dtype=float)


def label_points(ax, labels: list[str], x_values: np.ndarray, y_values: np.ndarray, x_upper: float, y_upper: float) -> None:
    """Label every point while vertically separating labels in dense clusters."""
    order = np.argsort(y_values)
    label_y = np.asarray(y_values, dtype=float).copy()
    gap = 0.04 * y_upper
    for previous, current in zip(order, order[1:]):
        label_y[current] = max(label_y[current], label_y[previous] + gap)
    overflow = max(0.0, label_y[order[-1]] - 0.97 * y_upper)
    label_y -= overflow
    underflow = max(0.0, 0.015 * y_upper - label_y[order[0]])
    label_y += underflow

    for label, x, y, text_y in zip(labels, x_values, y_values, label_y):
        place_left = x > 0.82 * x_upper
        text_x = x + (-0.009 if place_left else 0.009) * x_upper
        ax.annotate(
            label,
            (x, y),
            xytext=(text_x, text_y),
            textcoords="data",
            ha="right" if place_left else "left",
            va="center",
            fontsize=7,
            alpha=0.85,
            arrowprops={"arrowstyle": "-", "color": "#777777", "linewidth": 0.45, "alpha": 0.55},
        )


def main() -> None:
    """Generate calibration plots for one completed stage-1 pipeline run."""
    parser = argparse.ArgumentParser(description="Plot LLM-versus-human calibration from a completed LightAssets manifest.")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--model", help="Provider:model label; required only for multi-model runs")
    args = parser.parse_args()

    manifest_arg = args.manifest.expanduser()
    candidates = [manifest_arg]
    if not manifest_arg.is_absolute():
        candidates.extend((PROJECT_ROOT / manifest_arg, PROJECT_ROOT.parent / manifest_arg))
    manifest_path = next((path.resolve() for path in candidates if path.is_file()), None)
    if manifest_path is None:
        raise FileNotFoundError(f"Manifest not found: {args.manifest}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    root = manifest_path.parent
    labels = list(manifest.get("models", {}))
    label = args.model or (labels[0] if len(labels) == 1 else None)
    if label not in manifest.get("models", {}):
        raise ValueError(f"Select one manifest model with --model; available: {', '.join(labels)}")
    model = manifest["models"][label]
    missing = set(STYLES) - set(model.get("runs", {}))
    if missing:
        raise ValueError(f"Run does not contain all three response styles: missing {', '.join(sorted(missing))}")

    category = load_category(recorded_path(manifest["inputs"]["category"], root))
    choices, aliases = category.choices, category.aliases
    human = human_distribution(recorded_path(manifest["inputs"]["human_profiles"], root), manifest.get("human_choice_column", "Choice"), choices, aliases)
    distributions = {}
    for style, (method, _, _) in STYLES.items():
        payload = json.loads((root / model["runs"][style]["path"]).read_text(encoding="utf-8"))
        probabilities = payload.get("aggregate", {}).get("probabilities")
        if not isinstance(probabilities, dict):
            raise ValueError(f"{style} has no valid aggregate distribution")
        distributions[method] = np.asarray([float(probabilities[c]) for c in choices], dtype=float)

    output_dir = root / model["directory"] / "02_metrics"
    output_dir.mkdir(parents=True, exist_ok=True)
    point_rows, summary_rows = [], []
    for _, (method, _, _) in STYLES.items():
        llm = distributions[method]
        point_rows.extend({"method": method, "brand": brand, "llm_simulated_choice_probability": f"{x:.10f}", "human_observed_choice_probability": f"{y:.10f}", "absolute_error": f"{abs(x-y):.10f}"} for brand, x, y in zip(choices, llm, human))
        summary_rows.append({"method": method, "tv_distance_to_human": f"{0.5 * np.abs(llm-human).sum():.10f}", "mean_absolute_brand_error": f"{np.mean(np.abs(llm-human)):.10f}", "pearson_brand_correlation": f"{np.corrcoef(llm, human)[0, 1]:.10f}"})
    for filename, rows in (("calibration_scatter_points.csv", point_rows), ("calibration_scatter_summary.csv", summary_rows)):
        with (output_dir / filename).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    x_upper = max(0.05, math.ceil(max(float(d.max()) for d in distributions.values()) * 20) / 20)
    y_upper = max(0.05, math.ceil(float(human.max()) * 20) / 20)
    fig, axes = plt.subplots(3, 1, figsize=(8.2, 7.6), sharex=True, sharey=True)
    for ax, (_, (method, display, color)) in zip(axes, STYLES.items()):
        llm = distributions[method]
        ax.scatter(llm, human, s=30 + 1300 * llm, color=color, alpha=0.85, edgecolor="white", linewidth=0.8)
        label_points(ax, choices, llm, human, x_upper, y_upper)
        diagonal = min(x_upper, y_upper)
        ax.plot([0, diagonal], [0, diagonal], "--", color="#999999", linewidth=1.2, zorder=0)
        ax.text(.98, .78, display, transform=ax.transAxes, ha="right", fontsize=12)
        ax.grid(alpha=.12)
        ax.set_axisbelow(True)
    axes[-1].set_xlabel("LLM synthetic data: Simulated choice probability")
    axes[1].set_ylabel("Human data: Observed choice probability")
    axes[-1].set_xlim(0, x_upper)
    axes[-1].set_ylim(0, y_upper)
    fig.tight_layout()
    figure = output_dir / "calibration_scatter.png"
    fig.savefig(figure, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(figure)
    print(output_dir / "calibration_scatter_points.csv")
    print(output_dir / "calibration_scatter_summary.csv")


if __name__ == "__main__":
    main()
