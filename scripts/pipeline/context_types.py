"""Typed, validated inputs shared by analysis stages 2 through 6."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np

from scripts.shared.math import normalize

MODES = ('v3o', 'v3', 'v4b')
MODE_TO_STYLE = dict(zip(MODES, ('single_choice', 'probabilities', 'scores')))


def aggregate_distribution(payload, mode, choices, v4_softmax_temperature=1.0):
    """Read a stage-1 aggregate in the canonical choice order for later stages."""
    # The run's recorded aggregate is authoritative: no hidden re-aggregation or
    # dependence on another model's settings in downstream stages.
    probabilities = payload['aggregate']['probabilities']
    if probabilities is None:
        raise ValueError(f'No valid aggregate for {mode}')
    return normalize(np.array([probabilities.get(choice, 0.0) for choice in choices]))


@dataclass
class AnalysisContext:
    """Carry one model's validated data and output paths through analysis stages."""
    category: str
    label: str
    choices: list
    human_profiles: list
    human_distribution: np.ndarray
    payloads: dict
    paths: dict
    output_dir: Path
    settings: dict
    mapping_file: Path | None = None
