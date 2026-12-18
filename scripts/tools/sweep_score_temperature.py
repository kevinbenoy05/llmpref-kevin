"""Re-aggregate saved preference-score runs at several softmax temperatures.

Stage 1 stores every respondent's raw scores, and the demo protocol applies the
softmax only after averaging them, so a different score temperature can be
evaluated offline. This tool makes no model or API requests and never edits the
runs it reads. Only the preference-score method depends on the temperature;
direct choice and probability elicitation are reported unchanged for reference.

Each model folder must contain one completed manifest per category (the layout
used by ``plot_model_comparison``). The recorded run temperature (1.0 for every
run so far) is always included as the baseline.

Example:
    python -m scripts.tools.sweep_score_temperature \\
        "GPT-5.6 Luna=outputs/gpt-56/luna" "GPT-5.6 Terra=outputs/gpt-56/terra" \\
        "GPT-5.6 Sol=outputs/gpt-56/sol" "GPT-6 Sol=outputs/sol/gpt-6-sol" \\
        "GPT-6.1 Sol=outputs/sol/gpt-6.1-sol" \\
        --output-dir outputs/compare/temperature
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.pipeline.manifest import checked_model_path
from scripts.shared.math import hellinger_distance, js_distance, normalize, tv_distance
from scripts.stages.s01_collect.prompts import aggregate_demo
from scripts.tools.plot_model_comparison import parse_model
from scripts.tools.plot_replication_comparison import CATEGORIES
from scripts.tools.plot_saved_run_comparison import discover_manifests

DEFAULT_TEMPERATURES = [0.25, 0.5, 0.75, 1.25, 1.5, 1.75]
METRICS = {
    "tv": {"label": "TV distance", "field": "tv_vs_human", "fn": tv_distance},
    "js": {"label": "JS distance", "field": "js_vs_human", "fn": lambda p, q: js_distance(p, q, base=2.0)},
    "hellinger": {"label": "Hellinger distance", "field": "hellinger_vs_human", "fn": hellinger_distance},
}
# Validated categorical order (adjacent CVD ΔE >= 11.8); markers add a non-color cue.
MODEL_STYLES = [
    {"color": "#257de0", "marker": "o"},
    {"color": "#f47230", "marker": "s"},
    {"color": "#00b894", "marker": "^"},
    {"color": "#f2a600", "marker": "D"},
    {"color": "#ee7fac", "marker": "v"},
]
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"


def load_run(manifest_path: Path) -> dict:
    """Read one run's raw score responses, human reference, and stored metrics."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("protocol") != "demo":
        raise ValueError(f"Only demo-protocol runs average scores before the softmax: {manifest_path}")
    models = manifest["models"]
    if len(models) != 1:
        raise ValueError(f"Expected one model in {manifest_path}, found {len(models)}")
    model = next(iter(models.values()))
    root = manifest_path.parent
    choices = manifest["choices"]

    scores_path = checked_model_path(model["runs"]["scores"], model, root)
    payload = json.loads(scores_path.read_text(encoding="utf-8"))
    stage2 = model["stages"]["2"]["artifacts"]
    with checked_model_path(stage2["human"], model, root).open(encoding="utf-8") as handle:
        human_map = {row["choice"]: float(row["human_probability"]) for row in csv.DictReader(handle)}
    with checked_model_path(stage2["summary"], model, root).open(encoding="utf-8") as handle:
        stored = {row["mode"]: row for row in csv.DictReader(handle)}

    run = {
        "choices": choices,
        "results": payload["results"],
        "human": normalize(np.array([human_map.get(choice, 0.0) for choice in choices])),
        "run_temperature": float(payload["config"]["softmax_temperature"]),
        "stored": stored,
    }
    # Guard: recomputing at the run's own temperature must reproduce stage 1 exactly.
    recorded = np.array([payload["aggregate"]["probabilities"][choice] for choice in choices])
    if not np.allclose(score_distribution(run, run["run_temperature"]), normalize(recorded), atol=1e-9):
        raise ValueError(f"Recomputed scores aggregate does not match the stored one: {scores_path}")
    return run


def score_distribution(run: dict, temperature: float) -> np.ndarray:
    """Aggregate the saved score responses with the pipeline's own demo rule."""
    summary = aggregate_demo(run["results"], run["choices"], "scores", temperature)
    if summary["probabilities"] is None:
        raise ValueError(summary["aggregation_error"])
    return normalize(np.array([summary["probabilities"][choice] for choice in run["choices"]]))


def sweep(models: list[tuple[str, Path]], temperatures: list[float]) -> tuple[list[dict], list[dict], list[dict]]:
    """Compute metrics, product shares, and per-metric best temperatures."""
    metric_rows, share_rows, best_rows = [], [], []
    for label, folder in models:
        manifests = discover_manifests(folder)
        for category in CATEGORIES:
            run = load_run(manifests[category])
            baseline_t = run["run_temperature"]
            grid = sorted(set(temperatures) | {baseline_t})
            per_t = []
            for temperature in grid:
                dist = score_distribution(run, temperature)
                values = {metric: info["fn"](dist, run["human"]) for metric, info in METRICS.items()}
                per_t.append((temperature, values))
                metric_rows.append({
                    "category": category, "model": label, "temperature": temperature,
                    "is_run_temperature": temperature == baseline_t,
                    **{metric: round(value, 8) for metric, value in values.items()},
                })
                for choice, model_share, human_share in zip(run["choices"], dist, run["human"]):
                    share_rows.append({
                        "category": category, "model": label, "temperature": temperature,
                        "product": choice, "model_share": round(float(model_share), 8),
                        "human_share": round(float(human_share), 8),
                    })
            baseline = dict(per_t)[baseline_t]
            for metric, info in METRICS.items():
                best_t, best_values = min(per_t, key=lambda item: item[1][metric])
                best_rows.append({
                    "category": category, "model": label, "metric": metric,
                    "best_temperature": best_t,
                    "best_value": round(best_values[metric], 8),
                    "run_temperature": baseline_t,
                    "run_temperature_value": round(baseline[metric], 8),
                    "improvement": round(baseline[metric] - best_values[metric], 8),
                    "direct_choice_value": float(run["stored"]["v3o"][info["field"]]),
                    "probabilities_value": float(run["stored"]["v3"][info["field"]]),
                })
    return metric_rows, share_rows, best_rows


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(path)


def style_axis(axis: plt.Axes) -> None:
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(MUTED)
    axis.tick_params(colors=MUTED, labelsize=9)


def plot_metric(rows: list[dict], best_rows: list[dict], labels: list[str], metric: str, destination: Path) -> None:
    """One panel per category: distance vs temperature, one line per model."""
    temperatures = sorted({row["temperature"] for row in rows})
    baselines = sorted({row["temperature"] for row in rows if row["is_run_temperature"]})
    # Nudge each model sideways so points at the same temperature do not stack;
    # the tick still marks the true temperature and values are unchanged.
    step = min(np.diff(temperatures)) if len(temperatures) > 1 else 1.0
    offsets = (np.arange(len(labels)) - (len(labels) - 1) / 2) * step * 0.07
    # One shared y-scale, fitted tightly to the data so panels compare directly.
    all_values = [r[metric] for r in rows]
    low, high = min(all_values), max(all_values)
    pad = (high - low) * 0.04
    top = high + pad * 2.5
    figure, axes = plt.subplots(1, len(CATEGORIES), figsize=(16, 6.6), sharey=True)
    axes[0].set_ylim(low - pad, top)
    for axis, category in zip(axes, CATEGORIES):
        for baseline in baselines:
            axis.axvline(baseline, color=MUTED, linestyle=(0, (4, 3)), linewidth=1, zorder=1)
        for index, label in enumerate(labels):
            style = MODEL_STYLES[index % len(MODEL_STYLES)]
            points = sorted((r["temperature"], r[metric]) for r in rows if r["category"] == category and r["model"] == label)
            xs, ys = zip(*points)
            axis.plot(np.array(xs) + offsets[index], ys, color=style["color"], marker=style["marker"], markersize=6.5,
                      linewidth=2, markeredgecolor="white", markeredgewidth=1, zorder=3)
            best = next(r for r in best_rows if r["category"] == category and r["model"] == label and r["metric"] == metric)
            axis.plot(best["best_temperature"] + offsets[index], best["best_value"], marker=style["marker"], markersize=13,
                      markerfacecolor="none", markeredgecolor=TEXT, markeredgewidth=1.4, zorder=4)
        axis.set_title(CATEGORIES[category]["label"], fontsize=12, weight="bold", color=TEXT)
        axis.set_xticks(temperatures, [f"{t:g}" for t in temperatures])
        axis.set_xlabel("Softmax temperature (higher = flatter shares)", color=MUTED, fontsize=9.5)
        style_axis(axis)
        axis.text(baselines[0], top, " run temperature", color=MUTED, fontsize=8, va="top", ha="left")
    axes[0].set_ylabel(f"{METRICS[metric]['label']} from humans (lower is closer)", color=TEXT)
    figure.text(0.5, 0.905, "All panels share one y-axis scale; markers are nudged sideways so models at the same temperature don't overlap.",
                ha="center", color=MUTED, fontsize=9.5)

    handles = [Line2D([], [], color=MODEL_STYLES[i % len(MODEL_STYLES)]["color"],
                      marker=MODEL_STYLES[i % len(MODEL_STYLES)]["marker"], linewidth=2, markersize=6,
                      markeredgecolor="white", label=label) for i, label in enumerate(labels)]
    handles.append(Line2D([], [], linestyle="none", marker="o", markersize=12, markerfacecolor="none",
                          markeredgecolor=TEXT, label="Lowest distance for that model"))
    figure.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
                  bbox_to_anchor=(0.5, -0.03), fontsize=9.5, labelcolor=TEXT)
    figure.suptitle(f"Preference scores: {METRICS[metric]['label']} to humans across softmax temperatures",
                    fontsize=14, weight="bold", color=TEXT)
    figure.tight_layout(rect=(0, 0.06, 1, 0.89))
    figure.savefig(destination, dpi=250, bbox_inches="tight")
    plt.close(figure)
    print(destination)


def plot_bars(rows: list[dict], best_rows: list[dict], labels: list[str], metric: str, destination: Path) -> None:
    """One row per category; groups = method / temperature, one bar per model."""
    temperatures = sorted({row["temperature"] for row in rows})
    baselines = {row["temperature"] for row in rows if row["is_run_temperature"]}
    groups = [("Direct choice", None), ("Probabilities", None)] + [(f"Scores\nT={t:g}", t) for t in temperatures]
    # Leave an extra gap between the two fixed methods and the temperature sweep.
    centers = np.array([i if i < 2 else i + 0.6 for i in range(len(groups))], dtype=float)
    width = 0.84 / len(labels)
    best = {(r["category"], r["model"]): r for r in best_rows if r["metric"] == metric}
    value = {(r["category"], r["model"], r["temperature"]): r[metric] for r in rows}
    upper = max([r[metric] for r in rows] + [max(r["direct_choice_value"], r["probabilities_value"]) for r in best.values()]) * 1.06

    figure, axes = plt.subplots(len(CATEGORIES), 1, figsize=(15, 4.0 * len(CATEGORIES) + 1.2), sharey=True)
    for axis, category in zip(axes, CATEGORIES):
        for group_index, (_, temperature) in enumerate(groups):
            if temperature in baselines:
                axis.axvspan(centers[group_index] - 0.48, centers[group_index] + 0.48, color="#f2f2f2", zorder=0)
        axis.axvline((centers[1] + centers[2]) / 2, color=MUTED, linestyle=(0, (2, 3)), linewidth=1, zorder=1)
        for model_index, label in enumerate(labels):
            color = MODEL_STYLES[model_index % len(MODEL_STYLES)]["color"]
            record = best[(category, label)]
            heights, edges, widths = [], [], []
            for _, temperature in groups:
                if temperature is None:
                    heights.append(record["direct_choice_value"] if not heights else record["probabilities_value"])
                    edges.append("white"), widths.append(0.8)
                else:
                    heights.append(value[(category, label, temperature)])
                    is_best = temperature == record["best_temperature"]
                    edges.append(TEXT if is_best else "white"), widths.append(1.8 if is_best else 0.8)
            positions = centers + (model_index - (len(labels) - 1) / 2) * width
            axis.bar(positions, heights, width=width, color=color, edgecolor=edges, linewidth=widths,
                     label=label, zorder=3)
        axis.set_title(CATEGORIES[category]["label"], fontsize=12.5, weight="bold", color=TEXT, loc="left")
        axis.set_xticks(centers, [name for name, _ in groups])
        for tick, (_, temperature) in zip(axis.get_xticklabels(), groups):
            if temperature in baselines:
                tick.set_fontweight("bold")
                tick.set_text(tick.get_text())
        axis.set_xlim(centers[0] - 0.6, centers[-1] + 0.6)
        axis.set_ylim(0, upper)
        axis.set_ylabel(f"{METRICS[metric]['label']} (lower is closer)", color=TEXT, fontsize=9.5)
        style_axis(axis)
        axis.tick_params(axis="x", colors=TEXT, labelsize=9.5)
        axis.text((centers[2] + centers[-1]) / 2, upper, "Preference scores at each softmax temperature",
                  ha="center", va="top", fontsize=9, color=MUTED)

    handles = [plt.Rectangle((0, 0), 1, 1, color=MODEL_STYLES[i % len(MODEL_STYLES)]["color"], label=label)
               for i, label in enumerate(labels)]
    handles.append(plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=TEXT, linewidth=1.8,
                                 label="Best temperature for that model"))
    handles.append(plt.Rectangle((0, 0), 1, 1, facecolor="#f2f2f2", label="Run temperature (bold label)"))
    figure.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
                  bbox_to_anchor=(0.5, -0.01), fontsize=9.5, labelcolor=TEXT)
    figure.suptitle(f"{METRICS[metric]['label']} to humans: fixed methods vs preference scores across temperatures",
                    fontsize=14, weight="bold", color=TEXT)
    figure.tight_layout(rect=(0, 0.04, 1, 0.97))
    figure.savefig(destination, dpi=250, bbox_inches="tight")
    plt.close(figure)
    print(destination)


MODEL_HATCHES = ["", "//", "..", "xx", "\\\\"]
# Dot chart: validated categorical order (MODEL_STYLES) + hatch + marker per model.
# (tint, shade) per colour gives a light-to-dark temperature ramp; each ramp is checked
# as ordinal (monotone, visible steps, light end >= 2:1 on white). A negative tint darkens.
RAMP_RANGES = [(0.4, 0.38), (0.3, 0.42), (0.15, 0.35), (-0.08, 0.3), (0.0, 0.3)]


def dot_style(index: int) -> dict:
    style = MODEL_STYLES[index % len(MODEL_STYLES)]
    return {**style, "hatch": MODEL_HATCHES[index % len(MODEL_HATCHES)]}


def temperature_ramp(index: int, steps: int) -> list[str]:
    """Light-to-dark shades of one model's colour, one per temperature."""
    base = np.array(matplotlib.colors.to_rgb(dot_style(index)["color"]))
    tint, shade = RAMP_RANGES[index % len(RAMP_RANGES)]
    light = base + (1 - base) * tint if tint >= 0 else base * (1 + tint)
    dark = base * shade
    return [matplotlib.colors.to_hex(light * (1 - t) + dark * t) for t in np.linspace(0, 1, steps)]


def plot_category_metrics(rows: list[dict], best_rows: list[dict], labels: list[str], category: str, destination: Path) -> None:
    """Match plot_model_comparison: one panel per metric, bars per model, with
    preference scores split into one group per softmax temperature."""
    temperatures = sorted({row["temperature"] for row in rows})
    baselines = {row["temperature"] for row in rows if row["is_run_temperature"]}
    groups = [("Direct\nchoice", None), ("Proba-\nbilities", None)] + [(f"Scores\nT={t:g}", t) for t in temperatures]
    centers = np.array([i if i < 2 else i + 0.5 for i in range(len(groups))], dtype=float)
    width = 0.84 / len(labels)
    best = {(r["model"], r["metric"]): r for r in best_rows if r["category"] == category}
    value = {(r["model"], r["temperature"]): r for r in rows if r["category"] == category}
    show_values = len(labels) <= 3

    def heights_for(label: str, metric: str) -> list[float]:
        record = best[(label, metric)]
        fixed = [record["direct_choice_value"], record["probabilities_value"]]
        return fixed + [value[(label, t)][metric] for t in temperatures]

    upper = max(max(heights_for(label, metric)) for label in labels for metric in METRICS) * (1.2 if show_values else 1.08)
    figure, axes = plt.subplots(1, len(METRICS), figsize=(23, 5.6), sharey=True)
    for axis, (metric, details) in zip(axes, METRICS.items()):
        for index, (_, temperature) in enumerate(groups):
            if temperature in baselines:
                axis.axvspan(centers[index] - 0.47, centers[index] + 0.47, color="#f2f2f2", zorder=0)
        axis.axvline((centers[1] + centers[2]) / 2, color=MUTED, linestyle=(0, (2, 3)), linewidth=1, zorder=1)
        for model_index, label in enumerate(labels):
            style = MODEL_STYLES[model_index % len(MODEL_STYLES)]
            heights = heights_for(label, metric)
            best_t = best[(label, metric)]["best_temperature"]
            is_best = [False, False] + [t == best_t for t in temperatures]
            positions = centers + (model_index - (len(labels) - 1) / 2) * width
            bars = axis.bar(positions, heights, width=width * 0.92, color=style["color"],
                            hatch=MODEL_HATCHES[model_index % len(MODEL_HATCHES)],
                            edgecolor="white", linewidth=0.8, label=label, zorder=3)
            for bar, flag in zip(bars, is_best):
                if flag:  # outline drawn separately so the hatch keeps its white strokes
                    axis.add_patch(plt.Rectangle(bar.get_xy(), bar.get_width(), bar.get_height(), fill=False,
                                                 edgecolor=TEXT, linewidth=1.6, zorder=4))
            if show_values:
                axis.bar_label(bars, labels=[f"{v:.2f}" for v in heights], padding=2, fontsize=6.5,
                               color=MUTED, rotation=90)
        axis.set_xticks(centers, [name for name, _ in groups], fontsize=8.5)
        for tick, (_, temperature) in zip(axis.get_xticklabels(), groups):
            if temperature in baselines:
                tick.set_fontweight("bold")
        axis.set_xlim(centers[0] - 0.6, centers[-1] + 0.6)
        axis.set_ylim(0, upper)
        axis.set_title(details["label"], fontsize=12, weight="bold", color=TEXT)
        style_axis(axis)
        axis.tick_params(axis="x", colors=TEXT)
    axes[0].set_ylabel("Distance from humans (lower is closer)", color=TEXT)

    handles, legend_labels = axes[0].get_legend_handles_labels()
    handles += [plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=TEXT, linewidth=1.6),
                plt.Rectangle((0, 0), 1, 1, facecolor="#f2f2f2")]
    legend_labels += ["Best temperature for that model", "Run temperature (bold label)"]
    figure.legend(handles, legend_labels, loc="lower center", ncol=len(handles), frameon=False,
                  bbox_to_anchor=(0.5, -0.02), fontsize=10)
    figure.suptitle(f"{CATEGORIES[category]['label']}: distance from human preferences by model and score temperature",
                    fontsize=15, weight="bold", color=TEXT)
    figure.tight_layout(rect=(0, 0.06, 1, 0.95))
    figure.savefig(destination, dpi=250, bbox_inches="tight")
    plt.close(figure)
    print(destination)


def plot_category_dots(rows: list[dict], best_rows: list[dict], labels: list[str], category: str, destination: Path) -> None:
    """Same layout as plot_model_comparison, but preference scores are a thin
    column of dots per model: one dot per temperature, light (low T) to dark (high T)."""
    temperatures = sorted({row["temperature"] for row in rows})
    groups = ["Direct choice", "Probabilities", "Preference scores"]
    x = np.arange(len(groups))
    width = 0.8 / len(labels)
    best = {(r["model"], r["metric"]): r for r in best_rows if r["category"] == category}
    value = {(r["model"], r["temperature"]): r for r in rows if r["category"] == category}
    ramps = [temperature_ramp(i, len(temperatures)) for i in range(len(labels))]
    upper = max(max(best[(label, metric)]["direct_choice_value"], best[(label, metric)]["probabilities_value"],
                    *(value[(label, t)][metric] for t in temperatures))
                for label in labels for metric in METRICS) * 1.18

    figure, axes = plt.subplots(1, len(METRICS), figsize=(max(14, 4 + 3.6 * len(labels)), 4.8 if len(labels) <= 3 else 6.2), sharey=True)
    for axis, (metric, details) in zip(axes, METRICS.items()):
        for index, label in enumerate(labels):
            style = dot_style(index)
            marker = style["marker"]
            record = best[(label, metric)]
            heights = [record["direct_choice_value"], record["probabilities_value"]]
            positions = x + (index - (len(labels) - 1) / 2) * width
            bars = axis.bar(positions[:2], heights, width=width * 0.92, color=style["color"], hatch=style["hatch"],
                            edgecolor="white", linewidth=0.8, label=label, zorder=3)
            axis.bar_label(bars, labels=[f"{v:.2f}" for v in heights], padding=2, fontsize=7.5, color=MUTED)
            # Preference scores: all temperatures stacked at one x, linked by a thin model-colored stem.
            dots = [value[(label, t)][metric] for t in temperatures]
            column = positions[2]
            axis.vlines(column, min(dots), max(dots), color=style["color"], linewidth=1.5, zorder=3)
            axis.scatter([column] * len(dots), dots, s=42, marker=marker, c=ramps[index],
                         edgecolor="white", linewidth=0.8, zorder=4)
            axis.scatter([column], [record["best_value"]], s=150, marker=marker, facecolor="none",
                         edgecolor=TEXT, linewidth=1.2, zorder=5)
            # The best dot is the lowest, so its label sits just below the column;
            # with many models, every other label drops a step so neighbours don't touch.
            stagger = (index % 2) * upper * 0.075 if len(labels) > 3 else 0.0
            axis.text(column, record["best_value"] - upper * 0.035 - stagger,
                      f"T={record['best_temperature']:g}\n{record['best_value']:.2f}",
                      ha="center", va="top", fontsize=7, color=MUTED, linespacing=1.1)
        axis.set_xticks(x, groups)
        axis.set_title(details["label"], fontsize=12, weight="bold", color=TEXT)
        axis.set_ylim(0, upper)
        style_axis(axis)
        axis.tick_params(axis="x", colors=TEXT, labelsize=10)
    axes[0].set_ylabel("Distance from humans (lower is closer)", color=TEXT)

    # One legend entry per model: its bar swatch followed by its light-to-dark dots.
    handles, legend_labels = [], []
    for index, label in enumerate(labels):
        style = dot_style(index)
        swatch = plt.Rectangle((0, 0), 1, 1, facecolor=style["color"], hatch=style["hatch"], edgecolor="white")
        dots = [Line2D([], [], linestyle="none", marker=style["marker"], markersize=6, markerfacecolor=color,
                       markeredgecolor="white") for color in ramps[index][::2]]
        handles.append((swatch, *dots))
        legend_labels.append(label)
    handles.append(Line2D([], [], linestyle="none", marker="o", markersize=9, markerfacecolor="none", markeredgecolor=TEXT))
    legend_labels.append("Best temperature")
    figure.legend(handles, legend_labels, handler_map={tuple: HandlerTuple(ndivide=None, pad=0.1)},
                  loc="lower center", ncol=len(handles), frameon=False, bbox_to_anchor=(0.5, -0.02), fontsize=9.5)
    figure.suptitle(f"{CATEGORIES[category]['label']}: distance from human preferences by model",
                    fontsize=15, weight="bold", color=TEXT)
    figure.text(0.5, 0.905, f"Preference scores: one dot per softmax temperature, light = T={temperatures[0]:g} "
                f"to dark = T={temperatures[-1]:g}", ha="center", color=MUTED, fontsize=9.5)
    figure.tight_layout(rect=(0, 0.07, 1, 0.91))
    figure.savefig(destination, dpi=300, bbox_inches="tight")
    plt.close(figure)
    print(destination)


def plot_best_table(best_rows: list[dict], labels: list[str], metric: str, destination: Path) -> None:
    """Grid of models x categories: best temperature, its distance, and the gain over the run temperature."""
    categories = list(CATEGORIES)
    cell = {(r["model"], r["category"]): r for r in best_rows if r["metric"] == metric}
    gains = np.array([[cell[(label, category)]["improvement"] for category in categories] for label in labels])
    cmap = plt.get_cmap("Blues")
    upper = max(gains.max(), 1e-9)

    figure, axis = plt.subplots(figsize=(10, 0.75 * len(labels) + 1.9))
    axis.imshow(gains, cmap=cmap, vmin=-upper * 0.15, vmax=upper * 1.25, aspect="auto")
    for i, label in enumerate(labels):
        for j, category in enumerate(categories):
            row = cell[(label, category)]
            shade = (gains[i, j] + upper * 0.15) / (upper * 1.4)
            color = "white" if shade > 0.6 else TEXT
            axis.text(j, i - 0.13, f"best T = {row['best_temperature']:g}", ha="center", va="center",
                      fontsize=10.5, weight="bold", color=color)
            axis.text(j, i + 0.2, f"{row['best_value']:.3f}  (T={row['run_temperature']:g}: {row['run_temperature_value']:.3f})",
                      ha="center", va="center", fontsize=8.5, color=color)
    axis.set_xticks(range(len(categories)), [CATEGORIES[c]["label"] for c in categories], fontsize=10, color=TEXT)
    axis.set_yticks(range(len(labels)), labels, fontsize=10, color=TEXT)
    axis.tick_params(length=0)
    axis.xaxis.tick_top()
    axis.set_xticks(np.arange(-0.5, len(categories)), minor=True)
    axis.set_yticks(np.arange(-0.5, len(labels)), minor=True)
    axis.grid(which="minor", color="white", linewidth=2)
    axis.tick_params(which="both", length=0)
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.set_title(f"Best softmax temperature per model ({METRICS[metric]['label']}; darker = bigger gain over the run temperature)",
                   fontsize=11.5, weight="bold", color=TEXT, pad=30)
    figure.tight_layout()
    figure.savefig(destination, dpi=250, bbox_inches="tight")
    plt.close(figure)
    print(destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="+", type=parse_model, metavar="LABEL=FOLDER")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--temperatures", type=float, nargs="+", default=DEFAULT_TEMPERATURES,
                        help="Softmax temperatures to evaluate; the run temperature is always added")
    args = parser.parse_args()

    labels = [label for label, _ in args.models]
    if len(set(labels)) != len(labels):
        parser.error("Model labels must be unique")
    if any(t <= 0 for t in args.temperatures):
        parser.error("Temperatures must be positive")
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    metric_rows, share_rows, best_rows = sweep(args.models, args.temperatures)
    write_csv(output_dir / "temperature_sweep_metrics.csv", metric_rows)
    write_csv(output_dir / "temperature_sweep_shares.csv", share_rows)
    write_csv(output_dir / "best_temperature.csv", best_rows)
    for metric in METRICS:
        plot_metric(metric_rows, best_rows, labels, metric, output_dir / f"temperature_sweep_{metric}.png")
        plot_bars(metric_rows, best_rows, labels, metric, output_dir / f"temperature_bars_{metric}.png")
    plot_best_table(best_rows, labels, "tv", output_dir / "best_temperature_tv.png")
    for category in CATEGORIES:
        plot_category_metrics(metric_rows, best_rows, labels, category,
                              output_dir / f"{category}_temperature_distance_comparison.png")
        plot_category_dots(metric_rows, best_rows, labels, category, output_dir / f"{category}_temperature_dots.png")


if __name__ == "__main__":
    main()
