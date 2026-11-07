"""Execute selected analysis stages while owning status and dependency updates."""

from __future__ import annotations

from pathlib import Path
import sys

from scripts.shared.common import utc_timestamp, write_json
from scripts.pipeline.context import load_context
from scripts.pipeline.manifest import artifact, checked_input_path, checked_model_path
from scripts.pipeline.registry import STAGES, STAGE_SPECS
from scripts.pipeline.reporting import comparison_reports


def analyze_manifest(path: Path, manifest: dict, steps: list[int], labels: list[str] | None = None) -> bool:
    """Run selected local stages for each model and persist all status changes."""
    root = path.parent
    if manifest.get("schema_version") not in (1, 2):
        raise ValueError("Unsupported manifest schema")
    labels = labels or list(manifest["models"])
    if set(labels) - set(manifest["models"]):
        raise ValueError("--analysis-models includes a model absent from this manifest")
    for record in manifest["inputs"].values():
        checked_input_path(record, root)
    failures = []
    for label in labels:
        model = manifest["models"][label]
        try:
            context = load_context(manifest, label, root)
            for step in sorted(steps):
                if step == 5:
                    model["stages"].pop("6", None)
                model["stages"][str(step)] = {"status": "running", "started_at": utc_timestamp()}
                write_json(path, manifest)
                if step == 6:
                    fit = model["stages"].get("5", {})
                    if fit.get("status") != "completed":
                        raise ValueError("Step 6 requires a completed step 5 from this same model")
                    context.mapping_file = checked_model_path(fit["artifacts"]["mapping"], model, root)
                specification = STAGE_SPECS[step]
                print(f"[{label}] Stage {step}: {specification.name}", flush=True)
                outputs = specification.load_runner()(context)
                model["stages"][str(step)].update(
                    status="completed",
                    completed_at=utc_timestamp(),
                    artifacts={name: artifact(file, root) for name, file in outputs.items()},
                )
                write_json(path, manifest)
        except (ValueError, OSError, RuntimeError, KeyError) as error:
            failures.append(f"{label}: {error}")
            for stage in model["stages"].values():
                if stage["status"] == "running":
                    stage.update(status="failed", error=str(error))
            model["analysis_error"] = str(error)
            write_json(path, manifest)
            print(f"Analysis failed: {label}: {error}", file=sys.stderr)
        else:
            model.pop("analysis_error", None)
    manifest["status"] = (
        "analysis_failed"
        if failures
        else (
            "completed"
            if all(
                all(model["stages"].get(str(step), {}).get("status") == "completed" for step in STAGES)
                for model in manifest["models"].values()
            )
            else "partially_analyzed"
        )
    )
    write_json(path, manifest)
    comparison_reports(manifest, root)
    return not failures

