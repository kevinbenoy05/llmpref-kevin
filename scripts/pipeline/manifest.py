"""Create and validate manifest artifact records shared by every pipeline stage."""

from __future__ import annotations

import hashlib
from pathlib import Path


def digest(path: Path | str) -> str:
    """Return the SHA-256 checksum used to detect changed pipeline inputs."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def artifact(path: Path | str, root: Path) -> dict:
    """Describe an experiment-local file with a relative path and checksum."""
    return {"path": str(Path(path).resolve().relative_to(root.resolve())), "sha256": digest(path)}


def checked_path(record: dict, root: Path) -> Path:
    """Resolve and verify one experiment-local artifact record."""
    path = (root / record["path"]).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Manifest artifact must remain inside the experiment directory")
    if digest(path) != record["sha256"]:
        raise ValueError(f"Artifact changed since it was recorded: {path}")
    return path


def checked_model_path(record: dict, model: dict, root: Path) -> Path:
    """Verify that an artifact belongs to the model directory claiming it."""
    path = checked_path(record, root)
    directory = (root / model["directory"]).resolve()
    if not directory.is_relative_to(root.resolve()) or not path.is_relative_to(directory):
        raise ValueError("Artifact belongs to a different model directory")
    return path


def checked_input_path(record: dict, root: Path) -> Path:
    """Resolve a referenced input while supporting older copied snapshots."""
    if "source_path" not in record:
        return checked_path(record, root)
    path = Path(record["source_path"])
    if not path.is_absolute():
        raise ValueError("Referenced input must have an absolute source path")
    if digest(path) != record["sha256"]:
        raise ValueError(f"Input changed since it was recorded: {path}")
    return path

