"""Tool for regenerating every graph associated with saved output folders."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ANALYSIS_STEPS_WITH_GRAPHS = (2, 3, 5, 6)
REQUIRED_PACKAGES = ("numpy", "matplotlib", "torch")
ARCHIVE_CATEGORY_NAMES = {
    "fastfood": "fast_food",
    "streaming": "streaming_services",
    "runningshoes": "running_shoes",
}
STANDARD_EXTRACT_NAMES = {
    "v3o": "v3o_raw_extract.csv",
    "v3": "v3_raw_extract.csv",
    "v4b": "v4b_standard_raw_extract.csv",
}
STANDARD_DISTRIBUTION_NAMES = {
    "v3o": "v3o_distribution.csv",
    "v3": "v3_distribution.csv",
    "v4b": "v4b_distribution.csv",
}


def digest(path: Path) -> str:
    """Return the checksum used to match relocated manifest inputs."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require_dependencies() -> None:
    """Check plotting dependencies before starting graph regeneration."""
    missing = [name for name in REQUIRED_PACKAGES if importlib.util.find_spec(name) is None]
    if missing:
        packages = ", ".join(missing)
        raise SystemExit(
            f"Missing Python packages: {packages}.\n"
            "Set up the project once with:\n"
            "  python3 -m venv .venv\n"
            "  .venv/bin/python -m pip install -r requirements.txt"
        )


def resolve_folder(value: str) -> Path:
    """Resolve one requested output folder from common working directories."""
    supplied = Path(value).expanduser()
    candidates = [supplied] if supplied.is_absolute() else [Path.cwd() / supplied, PROJECT_ROOT / supplied]
    folder = next((candidate.resolve() for candidate in candidates if candidate.is_dir()), None)
    if folder is None:
        raise ValueError(f"Output folder not found: {value}")
    return folder


def matching_local_input(record: dict) -> Path | None:
    """Find a moved manifest input by basename and its recorded SHA-256."""
    original = Path(record["source_path"])
    expected = record.get("sha256")
    if not expected:
        return None
    for search_root in (PROJECT_ROOT / "data", PROJECT_ROOT / "outputs"):
        if not search_root.is_dir():
            continue
        for candidate in sorted(search_root.rglob(original.name)):
            if candidate.is_file() and digest(candidate) == expected:
                return candidate.resolve()
    return None


def repair_manifest_inputs(manifest_path: Path, manifest: dict) -> dict:
    """Point missing manifest inputs at checksum-identical local copies."""
    changed = False
    for name, record in manifest.get("inputs", {}).items():
        source = record.get("source_path")
        if not source or Path(source).is_file():
            continue
        replacement = matching_local_input(record)
        if replacement is None:
            raise ValueError(
                f"Manifest input {name!r} is missing and no checksum-identical local file was found: {source}"
            )
        print(f"Repairing moved manifest input {name}: {replacement}", flush=True)
        record["source_path"] = str(replacement)
        changed = True
    if changed:
        temporary = manifest_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        temporary.replace(manifest_path)
    return manifest


def run_script(*arguments: str) -> None:
    """Run one graph-producing Python tool with the active interpreter."""
    command = [sys.executable, *arguments]
    print(f"\n$ {' '.join(command)}", flush=True)
    environment = os.environ.copy()
    matplotlib_cache = Path(environment.get("TMPDIR", "/tmp")) / "llmpref-matplotlib"
    matplotlib_cache.mkdir(parents=True, exist_ok=True)
    environment.setdefault("MPLCONFIGDIR", str(matplotlib_cache))
    subprocess.run(command, cwd=PROJECT_ROOT, check=True, env=environment)


def write_demo_distance_plot(summary_csv: Path, destination: Path, category_label: str = "Running Shoes") -> None:
    """Recreate the retained demo-style metric plot from an existing summary."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    with summary_csv.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Metric summary is empty: {summary_csv}")

    label_field = "mode" if "mode" in rows[0] else "method"
    label_aliases = {
        "direct_choice": "direct choice",
        "prob_elic": "prob elic",
        "preference": "preference",
        "v3o": "direct choice",
        "v3": "prob elic",
        "v4b": "preference",
    }
    labels = [label_aliases.get(row[label_field], row[label_field]) for row in rows]
    metrics = (("tv_vs_human", "TV"), ("js_vs_human", "JS"), ("hellinger_vs_human", "HELLINGER"))
    colors = ["#F58518", "#4C78A8", "#54A24B"]
    x = np.arange(len(rows))

    figure, axes = plt.subplots(1, 3, figsize=(12.8, 4.0))
    for axis, (field, title) in zip(axes, metrics):
        axis.bar(x, [float(row[field]) for row in rows], color=colors[: len(rows)], alpha=0.9)
        axis.set_xticks(x, labels)
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)
    figure.suptitle(f"{category_label}: distance to human distribution")
    figure.tight_layout()
    figure.savefig(destination, dpi=220)
    plt.close(figure)
    print(destination)


def regenerate_manifest_folder(folder: Path) -> None:
    """Regenerate graphs for a manifest-based six-stage experiment."""
    manifest_path = folder / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest = repair_manifest_inputs(manifest_path, manifest)

    run_script(
        "-m",
        "scripts.pipeline.cli",
        "--manifest",
        str(manifest_path),
        "--steps",
        *(str(step) for step in ANALYSIS_STEPS_WITH_GRAPHS),
    )

    # Reload because the pipeline refreshed stage metadata and artifact hashes.
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for label, model in manifest["models"].items():
        run_script("-m", "scripts.tools.plot_run_calibration", str(manifest_path), "--model", label)
        run_script("-m", "scripts.tools.plot_demo_aitchison", "--manifest", str(manifest_path), "--model", label)

        metrics_dir = folder / model["directory"] / "02_metrics"
        results_csv = metrics_dir / "tv_js_hellinger_vs_human_results.csv"
        demo_csv = metrics_dir / "tv_js_hellinger_vs_human_demo_script.csv"
        shutil.copyfile(results_csv, demo_csv)
        human_results = metrics_dir / "human_distribution_results.csv"
        if human_results.is_file():
            shutil.copyfile(human_results, metrics_dir / "human_distribution_demo_script.csv")
        write_demo_distance_plot(results_csv, metrics_dir / "tv_js_hellinger_vs_human_demo_script.png")


def regenerate_extract_folder(folder: Path) -> None:
    """Regenerate graphs for one legacy raw-extract output folder."""
    run_script("-m", "scripts.tools.plot_extract_calibration", str(folder))
    run_script("-m", "scripts.tools.plot_extract_distances", str(folder))
    run_script("-m", "scripts.tools.plot_demo_aitchison", "--extract-dir", str(folder))

    canonical_png = folder / "tv_js_hellinger_vs_human-kevin.png"
    demo_png = folder / "tv_js_hellinger_vs_human_demo_script-kevin.png"
    write_demo_distance_plot(folder / "tv_js_hellinger_vs_human.csv", demo_png)

    # Preserve the two historical filenames used by earlier notebooks.
    shutil.copyfile(canonical_png, folder / "distance_comparison.png")
    shutil.copyfile(demo_png, folder / "distance_comparison_yuxiang.png")


def archive_extracts(folder: Path) -> dict[str, dict[str, dict[str, Path]]]:
    """Resolve baseline raw extracts in a multi-category archive by category and mode."""
    summary = folder / "summary_metrics_and_output_stats.csv"
    with summary.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    resolved: dict[str, dict[str, dict[str, Path]]] = {}
    for row in rows:
        category = ARCHIVE_CATEGORY_NAMES.get(row.get("category", ""))
        mode = row.get("mode", "")
        if category is None or mode not in STANDARD_EXTRACT_NAMES:
            continue
        source = folder / "raw_extracts" / Path(row["raw_extract_csv"]).name
        if not source.is_file():
            raise ValueError(f"Missing raw extract listed in {summary.name}: {source}")
        distribution = folder / "distributions" / Path(row["distribution_csv"]).name
        if not distribution.is_file():
            raise ValueError(f"Missing distribution listed in {summary.name}: {distribution}")
        modes = resolved.setdefault(category, {})
        if mode in modes:
            raise ValueError(f"Duplicate baseline extract for {category} {mode}")
        modes[mode] = {"raw": source, "distribution": distribution}
    return resolved


def regenerate_archive_folder(folder: Path, selected_categories: list[str] | None) -> None:
    """Regenerate graphs across a multi-category archived study."""
    available = archive_extracts(folder)
    requested = selected_categories or sorted(available)
    unknown = [category for category in requested if category not in available]
    if unknown:
        raise ValueError(
            f"Categories not available in {folder.name}: {', '.join(unknown)}; "
            f"available: {', '.join(sorted(available))}"
        )

    for category in requested:
        missing = sorted(set(STANDARD_EXTRACT_NAMES) - set(available[category]))
        if missing:
            raise ValueError(f"{category} is missing required modes: {', '.join(missing)}")
        category_label = category.replace("_", " ").title()
        output_dir = folder / "graphs" / category
        output_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n--- {category_label} ---", flush=True)

        with tempfile.TemporaryDirectory(prefix=f"llmpref-{category}-") as temporary_name:
            temporary = Path(temporary_name)
            for mode, standard_name in STANDARD_EXTRACT_NAMES.items():
                shutil.copyfile(available[category][mode]["raw"], temporary / standard_name)
                shutil.copyfile(
                    available[category][mode]["distribution"],
                    temporary / STANDARD_DISTRIBUTION_NAMES[mode],
                )

            common = (
                str(temporary),
                "--category",
                category,
                "--distribution-dir",
                str(temporary),
                "--output-dir",
                str(output_dir),
            )
            run_script("-m", "scripts.tools.plot_extract_calibration", *common)
            run_script("-m", "scripts.tools.plot_extract_distances", *common)
            run_script(
                "-m",
                "scripts.tools.plot_demo_aitchison",
                "--extract-dir",
                str(temporary),
                "--category",
                category,
                "--distribution-dir",
                str(temporary),
                "--output-dir",
                str(output_dir),
            )

        canonical_png = output_dir / "tv_js_hellinger_vs_human.png"
        demo_png = output_dir / "tv_js_hellinger_vs_human_demo_script.png"
        write_demo_distance_plot(
            output_dir / "tv_js_hellinger_vs_human.csv",
            demo_png,
            category_label,
        )
        shutil.copyfile(canonical_png, output_dir / "distance_comparison.png")
        shutil.copyfile(demo_png, output_dir / "distance_comparison_yuxiang.png")


def is_extract_folder(folder: Path) -> bool:
    """Return whether a folder contains the expected raw extract files."""
    required = {"v3o_raw_extract.csv", "v3_raw_extract.csv", "v4b_standard_raw_extract.csv"}
    return all((folder / filename).is_file() for filename in required)


def is_multi_category_archive(folder: Path) -> bool:
    """Return whether a folder contains archived category/model results."""
    return (folder / "summary_metrics_and_output_stats.csv").is_file() and (folder / "raw_extracts").is_dir()


def main(argv: list[str] | None = None) -> int:
    """Route each requested output folder to its graph regeneration workflow."""
    matplotlib_cache = Path(os.getenv("TMPDIR", "/tmp")) / "llmpref-matplotlib"
    matplotlib_cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_cache))
    parser = argparse.ArgumentParser(
        description="Regenerate all graphs for saved manifest-run and raw-extract output folders."
    )
    parser.add_argument("folders", nargs="+", help="One or more output folders")
    parser.add_argument(
        "--categories",
        nargs="+",
        choices=sorted(set(ARCHIVE_CATEGORY_NAMES.values())),
        help="Categories to graph from a multi-category extract archive; default: all available",
    )
    args = parser.parse_args(argv)

    require_dependencies()
    try:
        folders = [resolve_folder(value) for value in args.folders]
        for folder in folders:
            print(f"\n=== Regenerating graphs in {folder} ===", flush=True)
            if (folder / "manifest.json").is_file():
                if args.categories:
                    raise ValueError("--categories only applies to a multi-category extract archive")
                regenerate_manifest_folder(folder)
            elif is_extract_folder(folder):
                if args.categories:
                    raise ValueError("--categories only applies to a multi-category extract archive")
                regenerate_extract_folder(folder)
            elif is_multi_category_archive(folder):
                regenerate_archive_folder(folder, args.categories)
            else:
                raise ValueError(
                    "Not a recognized output folder (expected manifest.json, the three standardized raw extracts, "
                    f"or a multi-category archive): {folder}"
                )
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    print("\nAll graphs regenerated successfully.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
