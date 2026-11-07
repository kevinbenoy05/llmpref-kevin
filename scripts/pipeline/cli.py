"""Provide the small public command-line entry point for the six-stage pipeline."""

from __future__ import annotations

import json
from pathlib import Path
import sys

from scripts.shared.common import write_json
from scripts.shared.config import load_environment
from scripts.pipeline.config import parser, resolve_configs
from scripts.pipeline.context import human_reference, load_context
from scripts.pipeline.manifest import artifact, checked_input_path, checked_model_path, checked_path, digest
from scripts.pipeline.orchestrator import analyze_manifest
from scripts.pipeline.registry import STAGES, preflight_analysis, validate_new_run_steps
from scripts.pipeline.reporting import comparison_reports
from scripts.pipeline.setup import DEFAULT_ANALYSIS, QUICK_ANALYSIS, new_experiment
from scripts.stages.s01_collect.stage import run_experiments


def main(argv=None) -> int:
    """Parse arguments and coordinate collection, analysis, and reporting."""
    args = parser().parse_args(argv)
    steps = args.steps if args.steps is not None else (list(STAGES) if args.manifest else list(range(1, 7)))
    if len(steps) != len(set(steps)):
        print("Error: --steps cannot contain duplicates", file=sys.stderr)
        return 2
    path = None
    manifest = None
    try:
        if args.manifest:
            if 1 in steps or args.dry_run or args.model_settings or args.models or args.model:
                raise ValueError("--manifest only runs local analyses; select models with --analysis-models")
            path = args.manifest.expanduser().resolve()
            manifest = json.loads(path.read_text())
            if args.quick_analysis and not manifest["quick_analysis"]:
                raise ValueError("Analysis budgets are fixed in the manifest; cannot change a research run to --quick-analysis")
            preflight_analysis(steps)
            return 0 if analyze_manifest(path, manifest, steps, args.analysis_models) else 1
        validate_new_run_steps(steps)
        if args.analysis_models:
            raise ValueError("--analysis-models is only used with --manifest")
        load_environment(args.env_file)
        configs = resolve_configs(args)
        if not args.dry_run:
            preflight_analysis(steps)
        path, manifest, configs = new_experiment(args, configs)
        print(f"Manifest: {path}", flush=True)
        manifest["status"] = "running"
        write_json(path, manifest)

        def save_model_report(label, report):
            """Checkpoint one completed model's stage-1 artifact records."""
            model = manifest["models"][label]
            model["runs"] = {
                style: artifact(file, path.parent)
                for style, file in report["paths"].items()
                if style != "aggregate"
            }
            if "aggregate" in report["paths"]:
                model["aggregate_csv"] = artifact(report["paths"]["aggregate"], path.parent)
            valid = all(aggregate["probabilities"] is not None for aggregate in report["aggregates"].values())
            model["status"] = "preview" if args.dry_run else ("completed" if valid else "failed")
            write_json(path, manifest)

        run_experiments(configs, args.max_workers, result_callback=save_model_report)
        all_valid = all(model["status"] in ("completed", "preview") for model in manifest["models"].values())
        manifest["status"] = "preview" if args.dry_run else ("runs_completed" if all_valid else "runs_failed")
        write_json(path, manifest)
        if args.dry_run:
            return 0
        analysis_steps = [step for step in steps if step in STAGES]
        if analysis_steps:
            return 0 if analyze_manifest(path, manifest, analysis_steps) else 1
        comparison_reports(manifest, path.parent)
        return 0 if all_valid else 1
    except (ValueError, OSError, ImportError, TypeError, KeyError) as error:
        if path and manifest:
            manifest.update(status="failed", error=str(error))
            write_json(path, manifest)
        print(f"Error: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        if path and manifest:
            manifest["status"] = "interrupted"
            write_json(path, manifest)
        print("Interrupted. Saved model checkpoints remain; no requests are automatically repeated.", file=sys.stderr)
        return 130


__all__ = [
    "DEFAULT_ANALYSIS",
    "QUICK_ANALYSIS",
    "STAGES",
    "analyze_manifest",
    "artifact",
    "checked_input_path",
    "checked_model_path",
    "checked_path",
    "comparison_reports",
    "digest",
    "human_reference",
    "load_context",
    "main",
    "new_experiment",
    "parser",
    "preflight_analysis",
    "resolve_configs",
]


if __name__ == "__main__":
    raise SystemExit(main())

