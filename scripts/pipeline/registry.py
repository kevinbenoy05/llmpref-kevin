"""Declare stage names, module locations, and dependencies in one place."""

from __future__ import annotations

import importlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable


@dataclass(frozen=True)
class StageSpec:
    """Describe one pipeline stage and the stages that must precede it."""

    number: int
    name: str
    module: str
    depends_on: tuple[int, ...]

    def load_runner(self) -> Callable:
        """Import and return this stage's public ``run`` function."""
        return importlib.import_module(self.module).run


STAGE_SPECS = {
    1: StageSpec(1, "runs", "scripts.stages.s01_collect.stage", ()),
    2: StageSpec(2, "metrics", "scripts.stages.s02_metrics.stage", (1,)),
    3: StageSpec(3, "decomposition", "scripts.stages.s03_decomposition.stage", (1,)),
    4: StageSpec(4, "concentration", "scripts.stages.s04_concentration.stage", (1,)),
    5: StageSpec(5, "sinkhorn", "scripts.stages.s05_sinkhorn.stage", (1,)),
    6: StageSpec(6, "reachable", "scripts.stages.s06_reachable.stage", (1, 5)),
}

# Retain the historical mapping for comparison filenames and outside imports.
STAGES = {number: spec.name for number, spec in STAGE_SPECS.items() if number > 1}


def validate_new_run_steps(steps: list[int]) -> None:
    """Reject a new-run stage selection whose dependencies cannot be produced."""
    selected = set(steps)
    if 1 not in selected:
        raise ValueError("Use --manifest to run analysis without step 1")
    missing = {
        dependency
        for number in selected
        for dependency in STAGE_SPECS[number].depends_on
        if dependency not in selected and dependency != 1
    }
    if missing:
        missing_text = ", ".join(str(number) for number in sorted(missing))
        raise ValueError(f"A new run is missing required stage(s): {missing_text}")


def preflight_analysis(steps: list[int]) -> None:
    """Import selected analysis stages and configure headless plotting early."""
    selected = [number for number in steps if number in STAGES]
    if not selected:
        return
    os.environ.setdefault("MPLCONFIGDIR", str(Path(os.getenv("TMPDIR", "/tmp")) / "llmpref-matplotlib"))
    import matplotlib

    matplotlib.use("Agg")
    for number in selected:
        STAGE_SPECS[number].load_runner()

