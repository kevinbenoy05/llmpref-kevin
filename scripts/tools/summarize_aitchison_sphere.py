"""Collect stage-4 enclosing-cap results from every saved run into one table.

For each model and category, stage 4 places the three elicitation formats'
preference directions on a 3D unit sphere and reports the smallest circle
holding them as a percent of the sphere's surface. This tool gathers those
rows from all run manifests under outputs/ into a single CSV.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.shared.common import PROJECT_ROOT

DEFAULT_OUTPUT = PROJECT_ROOT / "outputs" / "stage4-aitchson sphere"
STAGE4_COLUMNS = ["observed_c", "cap_radius_deg", "cap_area_pct", "null_mean_cap_area_pct", "p_left_tail_cap_area"]
FIELDS = ["run_group", "model", "category", "run_id", *STAGE4_COLUMNS, "source"]


def collect(outputs_root: Path) -> tuple[list[dict], list[str]]:
    """Return one row per model run with stage-4 cap results, plus skipped runs."""
    rows, skipped = [], []
    for manifest_path in sorted(outputs_root.glob("**/manifest.json")):
        root = manifest_path.parent
        manifest = json.loads(manifest_path.read_text())
        for label, model in manifest["models"].items():
            stage = model["stages"].get("4", {})
            if stage.get("status") != "completed":
                continue
            summary = root / stage["artifacts"]["summary"]["path"]
            with summary.open(encoding="utf-8") as handle:
                result = next(csv.DictReader(handle))
            if "cap_area_pct" not in result:
                skipped.append(str(root.relative_to(outputs_root)))
                continue
            rows.append({
                "run_group": str(root.parent.relative_to(outputs_root)),
                "model": label,
                "category": manifest["category"],
                "run_id": root.name,
                **{column: result[column] for column in STAGE4_COLUMNS},
                "source": str(summary.relative_to(outputs_root)),
            })
    rows.sort(key=lambda row: (row["run_group"], row["model"], row["category"]))
    return rows, skipped


def main() -> None:
    """Write the combined enclosing-cap table."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--outputs", type=Path, default=PROJECT_ROOT / "outputs", help="folder holding saved runs")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT, help="folder for the combined table")
    args = parser.parse_args()

    rows, skipped = collect(args.outputs)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "aitchison_sphere_summary.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} runs -> {path}")
    if skipped:
        print(f"Skipped {len(skipped)} runs whose stage 4 predates the cap columns (re-run stage 4 to include them):")
        for run in skipped:
            print(f"  {run}")


if __name__ == "__main__":
    main()
