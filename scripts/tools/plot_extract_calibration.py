"""Tool for creating brand-level LLM-versus-human calibration plots.

Each panel corresponds to an elicitation method.  Every point is one brand:
the horizontal coordinate is the LLM's aggregate simulated-choice probability
and the vertical coordinate is that brand's weighted human choice share.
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

# Support direct execution from the project root, like the other pipeline scripts.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.shared.common import PROJECT_ROOT, load_category, match_alias


EXTRACTS = {
    "direct_choice": ("v3o_raw_extract.csv", "probabilities_json"),
    "prob_elic": ("v3_raw_extract.csv", "probabilities_json"),
    "preference": ("v4b_standard_raw_extract.csv", "scores_json"),
}
DISTRIBUTIONS = {
    "direct_choice": "v3o_distribution.csv",
    "prob_elic": "v3_distribution.csv",
    "preference": "v4b_distribution.csv",
}
DISPLAY = {
    "direct_choice": ("direct choice", "#F2A04A"),
    "prob_elic": ("prob elic", "#2F7D5C"),
    "preference": ("preference", "#F04E50"),
}


def read_extract(path: Path, value_column: str, choices: list[str], aliases: dict[str, str]) -> list[tuple[float, dict[str, float]]]:
    """Read valid positive-weight response vectors, keyed by canonical brands."""
    out = []
    with path.open(encoding="utf-8", newline="") as handle:
        for line, row in enumerate(csv.DictReader(handle), start=2):
            try:
                weight = float(row.get("weight") or 1.0)
            except ValueError as error:
                raise ValueError(f"{path.name}, line {line}: invalid weight") from error
            if not math.isfinite(weight) or weight <= 0:
                continue
            try:
                payload = json.loads(row.get(value_column) or "{}")
            except json.JSONDecodeError as error:
                raise ValueError(f"{path.name}, line {line}: invalid {value_column}") from error
            # Extract files preserve the model's outer response object for some styles.
            if isinstance(payload, dict) and isinstance(payload.get("probabilities"), dict):
                payload = payload["probabilities"]
            if isinstance(payload, dict) and isinstance(payload.get("scores"), dict):
                payload = payload["scores"]
            if not isinstance(payload, dict):
                continue
            vector = dict.fromkeys(choices, 0.0)
            for raw_choice, raw_value in payload.items():
                choice = match_alias(str(raw_choice), aliases)
                if choice is None:
                    continue
                try:
                    value = float(raw_value)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(value):
                    vector[choice] += value
            out.append((weight, vector))
    if not out:
        raise ValueError(f"No valid positive-weight response rows in {path}")
    return out


def human_distribution(rows: list[tuple[float, dict[str, float]]], source: Path, choices: list[str], aliases: dict[str, str]) -> np.ndarray:
    """Use the human-choice and weight columns carried with every extract row."""
    counts = dict.fromkeys(choices, 0.0)
    with source.open(encoding="utf-8", newline="") as handle:
        for line, row in enumerate(csv.DictReader(handle), start=2):
            try:
                weight = float(row.get("weight") or 1.0)
            except ValueError as error:
                raise ValueError(f"{source.name}, line {line}: invalid weight") from error
            if not math.isfinite(weight) or weight <= 0:
                continue
            choice = match_alias(row.get("human_choice", ""), aliases)
            if choice is not None:
                counts[choice] += weight
    total = sum(counts.values())
    if total <= 0:
        raise ValueError("Human choices have no positive recognized weight")
    return np.asarray([counts[choice] / total for choice in choices], dtype=float)


def aggregate_probability(rows: list[tuple[float, dict[str, float]]], choices: list[str]) -> np.ndarray:
    """Aggregate weighted probability rows for a standalone stage-2 plot."""
    total = 0.0
    result = np.zeros(len(choices), dtype=float)
    for weight, vector in rows:
        values = np.asarray([vector[c] for c in choices], dtype=float)
        mass = float(values.sum())
        if mass > 0:
            result += weight * values / mass
            total += weight
    if total <= 0:
        raise ValueError("No in-list probability mass found")
    return result / total


def aggregate_scores(rows: list[tuple[float, dict[str, float]]], choices: list[str], temperature: float) -> np.ndarray:
    """Aggregate score rows and apply the configured softmax temperature."""
    if temperature <= 0:
        raise ValueError("--score-temperature must be positive")
    weights = np.asarray([weight for weight, _ in rows], dtype=float)
    mean_scores = sum(weight * np.asarray([vector[c] for c in choices], dtype=float) for weight, vector in rows) / float(weights.sum())
    logits = mean_scores / temperature
    exp_logits = np.exp(logits - float(logits.max()))
    return exp_logits / float(exp_logits.sum())


def read_saved_distribution(
    path: Path,
    choices: list[str],
    aliases: dict[str, str],
) -> tuple[np.ndarray, np.ndarray, float]:
    """Read the exact model and human distributions retained by the extractor."""
    model = dict.fromkeys(choices, 0.0)
    human_counts = dict.fromkeys(choices, 0.0)
    human_probabilities = dict.fromkeys(choices, 0.0)
    seen = set()
    with path.open(encoding="utf-8", newline="") as handle:
        for line, row in enumerate(csv.DictReader(handle), start=2):
            choice = match_alias(row.get("choice", ""), aliases)
            if choice is None:
                raise ValueError(f"{path.name}, line {line}: unrecognized choice {row.get('choice')!r}")
            if choice in seen:
                raise ValueError(f"{path.name}, line {line}: duplicate choice {choice!r}")
            seen.add(choice)
            try:
                model[choice] = float(row["model_prob"])
                human_counts[choice] = float(row.get("human_count") or 0.0)
                human_probabilities[choice] = float(row.get("human_prob") or 0.0)
            except (TypeError, ValueError) as error:
                raise ValueError(f"{path.name}, line {line}: invalid distribution value") from error
    missing = [choice for choice in choices if choice not in seen]
    if missing:
        raise ValueError(f"{path.name}: missing choices: {', '.join(missing)}")
    model_array = np.asarray([model[choice] for choice in choices], dtype=float)
    if not np.all(np.isfinite(model_array)) or np.any(model_array < 0) or float(model_array.sum()) <= 0:
        raise ValueError(f"{path.name}: invalid model distribution")
    model_array /= float(model_array.sum())
    count_array = np.asarray([human_counts[choice] for choice in choices], dtype=float)
    count_total = float(count_array.sum())
    if count_total > 0:
        human_array = count_array / count_total
    else:
        human_array = np.asarray([human_probabilities[choice] for choice in choices], dtype=float)
        if not np.all(np.isfinite(human_array)) or np.any(human_array < 0) or float(human_array.sum()) <= 0:
            raise ValueError(f"{path.name}: invalid human distribution")
        human_array /= float(human_array.sum())
        count_total = 1.0
    return model_array, human_array, count_total


def tv_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Compute total-variation distance for the calibration summary."""
    return float(0.5 * np.abs(a - b).sum())


def main() -> None:
    """Generate calibration CSVs and plots from extracts or saved distributions."""
    parser = argparse.ArgumentParser(description="Plot LLM and human aggregate brand probabilities from extracted CSVs.")
    parser.add_argument("extract_dir", type=Path, help="Directory containing the three *_raw_extract.csv files")
    parser.add_argument("--category", default="running_shoes", help="Category CSV stem in data/categories")
    parser.add_argument("--distribution-dir", type=Path, help="Directory containing standardized saved distribution CSVs")
    parser.add_argument("--output-dir", type=Path, help="Defaults to the extract directory")
    parser.add_argument("--score-temperature", type=float, default=1.0, help="Softmax temperature for preference scores (default: 1)")
    args = parser.parse_args()

    category = load_category(PROJECT_ROOT / "data/categories" / f"{args.category}.csv")
    choices, aliases = category.choices, category.aliases
    category_label = args.category.replace("_", " ").title()
    # Permit the natural ``outputs/...`` spelling whether this command is run
    # from the LightAssets folder or from its parent workspace.
    extract_dir = args.extract_dir.expanduser()
    if not extract_dir.is_dir():
        for base in (PROJECT_ROOT, PROJECT_ROOT.parent):
            candidate = base / extract_dir
            if candidate.is_dir():
                extract_dir = candidate
                break
    if not extract_dir.is_dir():
        raise FileNotFoundError(f"Extract directory not found: {args.extract_dir}")
    output_dir = args.output_dir or extract_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    method_data = {}
    human_data = {}
    distribution_dir = args.distribution_dir.expanduser().resolve() if args.distribution_dir else None
    if distribution_dir:
        if not distribution_dir.is_dir():
            raise FileNotFoundError(f"Distribution directory not found: {distribution_dir}")
        for method, filename in DISTRIBUTIONS.items():
            method_data[method], human_data[method], _ = read_saved_distribution(
                distribution_dir / filename, choices, aliases
            )
    else:
        human = None
        for method, (filename, column) in EXTRACTS.items():
            source = extract_dir / filename
            if not source.is_file():
                raise FileNotFoundError(f"Missing {source}")
            rows = read_extract(source, column, choices, aliases)
            if human is None:
                human = human_distribution(rows, source, choices, aliases)
            method_data[method] = (
                aggregate_scores(rows, choices, args.score_temperature)
                if method == "preference" else aggregate_probability(rows, choices)
            )
            human_data[method] = human

    point_csv = output_dir / "calibration_scatter_points.csv"
    summary_csv = output_dir / "calibration_scatter_summary.csv"
    point_rows, summary_rows = [], []
    for method, llm in method_data.items():
        human = human_data[method]
        for choice, x, y in zip(choices, llm, human):
            point_rows.append({"method": method, "brand": choice, "llm_simulated_choice_probability": f"{x:.10f}", "human_observed_choice_probability": f"{y:.10f}", "absolute_error": f"{abs(x-y):.10f}"})
        summary_rows.append({"method": method, "tv_distance_to_human": f"{tv_distance(llm, human):.10f}", "mean_absolute_brand_error": f"{np.mean(np.abs(llm-human)):.10f}", "pearson_brand_correlation": f"{np.corrcoef(llm, human)[0, 1]:.10f}"})
    for path, rows in ((point_csv, point_rows), (summary_csv, summary_rows)):
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    x_max = max(float(values.max()) for values in method_data.values())
    y_max = max(float(values.max()) for values in human_data.values())
    x_upper = max(0.05, math.ceil((x_max + max(0.02, 0.05 * x_max)) * 20) / 20)
    y_upper = max(0.05, math.ceil((y_max + max(0.02, 0.05 * y_max)) * 20) / 20)
    fig, axes = plt.subplots(3, 1, figsize=(8.2, 7.6), sharex=True, sharey=True)
    for ax, (method, llm) in zip(axes, method_data.items()):
        human = human_data[method]
        label, color = DISPLAY[method]
        # Area is proportional to simulated share, matching the emphasis in the reference figure.
        ax.scatter(llm, human, s=30 + 1300 * llm, color=color, alpha=0.85, edgecolor="white", linewidth=0.8)
        diagonal = min(x_upper, y_upper)
        ax.plot([0, diagonal], [0, diagonal], linestyle="--", color="#999999", linewidth=1.2, zorder=0)
        ax.text(0.98, 0.88, label, transform=ax.transAxes, ha="right", va="center", fontsize=12)
        ax.grid(alpha=0.12)
        ax.set_axisbelow(True)
    axes[-1].set_xlabel("LLM synthetic data: Simulated choice probability")
    axes[1].set_ylabel("Human data: Observed choice probability")
    axes[-1].set_xlim(0, x_upper)
    axes[-1].set_ylim(0, y_upper)
    fig.suptitle(f"{category_label}: LLM versus human calibration")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    figure_path = output_dir / "calibration_scatter.png"
    fig.savefig(figure_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(point_csv)
    print(summary_csv)
    print(figure_path)


if __name__ == "__main__":
    main()
