"""Tool for running stage-2 metrics on saved runs or CSV extracts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.pipeline.context_types import AnalysisContext, MODES
from scripts.stages.s02_metrics.stage import run as run_metrics
from scripts.shared.common import PROJECT_ROOT, load_category
from scripts.tools.plot_extract_calibration import (
    EXTRACTS,
    aggregate_probability,
    aggregate_scores,
    human_distribution,
    read_extract,
)
from scripts.pipeline.context import load_context
from scripts.pipeline.manifest import checked_input_path


def extract_context(folder: Path, output_root: Path, score_temperature: float) -> AnalysisContext:
    """Build a stage-2 context from legacy extract files instead of a manifest."""
    category = load_category(PROJECT_ROOT / "data/categories/running_shoes.csv")
    choices, aliases = category.choices, category.aliases
    payloads = {}
    paths = {}
    human = None
    mode_to_method = {"v3o": "direct_choice", "v3": "prob_elic", "v4b": "preference"}
    for mode in MODES:
        filename, column = EXTRACTS[mode_to_method[mode]]
        source = folder / filename
        rows = read_extract(source, column, choices, aliases)
        if human is None:
            human = human_distribution(rows, source, choices, aliases)
        distribution = (
            aggregate_scores(rows, choices, score_temperature)
            if mode == "v4b"
            else aggregate_probability(rows, choices)
        )
        payloads[mode] = {
            "aggregate": {"probabilities": dict(zip(choices, distribution.tolist()))},
            "config": {"score_softmax_temperature": score_temperature},
        }
        paths[mode] = source
    assert human is not None
    return AnalysisContext(
        "running_shoes", "raw extracts", choices, [], human,
        payloads, paths, output_root, {},
    )


def main() -> None:
    """Run stage 2 over a saved manifest or legacy extract directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest", type=Path)
    source.add_argument("--extract-dir", type=Path)
    parser.add_argument("--model", help="Provider:model label in a multi-model manifest")
    parser.add_argument("--score-temperature", type=float, default=1.0)
    parser.add_argument("--output-root", required=True, type=Path)
    args = parser.parse_args()

    output_root = args.output_root.expanduser().resolve()
    if args.manifest:
        manifest_path = args.manifest.expanduser().resolve()
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        labels = list(manifest["models"])
        label = args.model or (labels[0] if len(labels) == 1 else None)
        if label not in manifest["models"]:
            parser.error(f"Select --model from: {', '.join(labels)}")
        for record in manifest["inputs"].values():
            checked_input_path(record, manifest_path.parent)
        context = load_context(manifest, label, manifest_path.parent)
        context.output_dir = output_root
    else:
        if args.model:
            parser.error("--model only applies to --manifest")
        folder = args.extract_dir.expanduser().resolve()
        if not folder.is_dir():
            parser.error(f"Extract folder not found: {folder}")
        context = extract_context(folder, output_root, args.score_temperature)

    run_metrics(context)


if __name__ == "__main__":
    main()
