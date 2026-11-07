"""Build experiment-level quality and cross-model reports after stage execution."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from scripts.pipeline.manifest import checked_model_path, checked_path
from scripts.pipeline.registry import STAGES


def comparison_reports(manifest: dict, root: Path) -> None:
    """Combine completed per-model summaries into experiment-level reports."""
    directory = root / "comparison"
    directory.mkdir(exist_ok=True)
    for step, stage_name in STAGES.items():
        rows = []
        for label, model in manifest["models"].items():
            stage = model["stages"].get(str(step), {})
            if stage.get("status") != "completed":
                continue
            path = checked_model_path(stage["artifacts"]["summary"], model, root)
            with path.open(newline="") as handle:
                rows.extend(
                    {
                        "provider": model["provider"],
                        "model": model["model"],
                        "experiment_id": manifest["experiment_id"],
                        **row,
                    }
                    for row in csv.DictReader(handle)
                )
        destination = directory / f"{step:02d}_{stage_name}.csv"
        if rows:
            with destination.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        elif destination.exists():
            destination.unlink()
    lines = [
        f"# Experiment {manifest['experiment_id']}",
        "",
        f"Category: {manifest['category']}. Protocol: demo. Status: {manifest['status']}.",
        "",
        "SMOKE CHECK ONLY: reduced analysis budgets."
        if manifest["quick_analysis"]
        else "Analysis budgets match the demo defaults.",
        "",
        "| Model | Run status | Completed analysis stages |",
        "|---|---|---|",
    ]
    for label, model in manifest["models"].items():
        completed = ", ".join(step for step, data in model["stages"].items() if data["status"] == "completed") or "none"
        lines.append(f"| {label} | {model['status']} | {completed} |")
    lines += [
        "",
        "Human reference uses every row of the recorded human CSV. Missing/invalid model responses are excluded; inspect quality.csv for coverage.",
        "",
        "Cross-model results: " + ", ".join(f"[{path.stem}]({path.name})" for path in sorted(directory.glob("0*.csv"))),
    ]
    (directory / "README.md").write_text("\n".join(lines) + "\n")
    quality = []
    for label, model in manifest["models"].items():
        for style, record in model["runs"].items():
            payload = json.loads(checked_path(record, root).read_text())
            if "aggregate" in payload:
                summary = payload["aggregate"]
                quality.append(
                    {
                        "provider": model["provider"],
                        "model": model["model"],
                        "style": style,
                        **{
                            key: summary.get(key, 0)
                            for key in (
                                "total_results",
                                "valid_results",
                                "included_results",
                                "query_errors",
                                "parse_errors",
                                "zero_weight_results",
                                "out_of_list_only_results",
                            )
                        },
                    }
                )
    if quality:
        with (directory / "quality.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(quality[0]))
            writer.writeheader()
            writer.writerows(quality)

