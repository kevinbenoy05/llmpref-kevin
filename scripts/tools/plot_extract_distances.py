"""Tool for creating TV, Jensen-Shannon, and Hellinger distance plots."""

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

from scripts.shared.math import hellinger_distance, js_distance, js_divergence, tv_distance
from scripts.shared.common import PROJECT_ROOT, load_category
from scripts.tools.plot_extract_calibration import (
    DISTRIBUTIONS,
    DISPLAY,
    EXTRACTS,
    aggregate_probability,
    aggregate_scores,
    human_distribution,
    read_extract,
    read_saved_distribution,
)


def resolve_directory(path: Path) -> Path:
    """Resolve the extract directory from either repository-relative spelling."""
    expanded = path.expanduser()
    candidates = [expanded] if expanded.is_absolute() else [expanded, PROJECT_ROOT / expanded, PROJECT_ROOT.parent / expanded]
    directory = next((candidate.resolve() for candidate in candidates if candidate.is_dir()), None)
    if directory is None:
        raise FileNotFoundError(f"Extract directory not found: {path}")
    return directory


def main() -> None:
    """Generate standalone stage-2 distance summaries and plots."""
    parser = argparse.ArgumentParser(description="Plot distances to the weighted human distribution from extracted CSVs.")
    parser.add_argument("extract_dir", type=Path, help="Directory containing the three *_raw_extract.csv files")
    parser.add_argument("--category", default="running_shoes", help="Category CSV stem in data/categories")
    parser.add_argument("--distribution-dir", type=Path, help="Directory containing standardized saved distribution CSVs")
    parser.add_argument("--output-dir", type=Path, help="Defaults to the extract directory")
    parser.add_argument("--score-temperature", type=float, default=1.0, help="Softmax temperature for preference scores (default: 1)")
    args = parser.parse_args()

    extract_dir = resolve_directory(args.extract_dir)
    output_dir = args.output_dir.expanduser().resolve() if args.output_dir else extract_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    category = load_category(PROJECT_ROOT / "data/categories" / f"{args.category}.csv")
    choices, aliases = category.choices, category.aliases
    category_label = args.category.replace("_", " ").title()
    distributions: dict[str, np.ndarray] = {}
    human_distributions: dict[str, np.ndarray] = {}
    distribution_dir = args.distribution_dir.expanduser().resolve() if args.distribution_dir else None
    if distribution_dir:
        if not distribution_dir.is_dir():
            raise FileNotFoundError(f"Distribution directory not found: {distribution_dir}")
        for method, filename in DISTRIBUTIONS.items():
            distributions[method], human_distributions[method], _ = read_saved_distribution(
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
            distributions[method] = (
                aggregate_scores(rows, choices, args.score_temperature)
                if method == "preference"
                else aggregate_probability(rows, choices)
            )
            human_distributions[method] = human

    summary_rows = []
    for method, distribution in distributions.items():
        human = human_distributions[method]
        summary_rows.append(
            {
                "method": method,
                "tv_vs_human": f"{tv_distance(distribution, human):.10f}",
                "js_vs_human": f"{js_distance(distribution, human, base=2.0):.10f}",
                "js_divergence_base2_vs_human": f"{js_divergence(distribution, human, base=2.0):.10f}",
                "js_divergence_nats_vs_human": f"{js_divergence(distribution, human):.10f}",
                "hellinger_vs_human": f"{hellinger_distance(distribution, human):.10f}",
            }
        )

    summary_path = output_dir / "tv_js_hellinger_vs_human.csv"
    with summary_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)

    metrics = (
        ("tv_vs_human", "TV"),
        ("js_vs_human", "JS"),
        ("hellinger_vs_human", "Hellinger"),
    )
    methods = list(distributions)
    colors = [DISPLAY[method][1] for method in methods]
    labels = [DISPLAY[method][0] for method in methods]
    x = np.arange(len(methods))
    figure, axes = plt.subplots(1, 3, figsize=(12.8, 4.2))
    for axis, (metric, title) in zip(axes, metrics):
        values = [float(row[metric]) for row in summary_rows]
        bars = axis.bar(x, values, color=colors, alpha=0.9)
        axis.set_xticks(x, labels, rotation=18, ha="right")
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)
        axis.bar_label(bars, labels=[f"{value:.3f}" for value in values], padding=3, fontsize=9)
        axis.set_ylim(0, max(values) * 1.18)
    figure.suptitle(f"{category_label}: distance to weighted human distribution")
    figure.tight_layout()
    figure_path = output_dir / "tv_js_hellinger_vs_human.png"
    figure.savefig(figure_path, dpi=300, bbox_inches="tight")
    plt.close(figure)

    print(summary_path)
    print(figure_path)


if __name__ == "__main__":
    main()
