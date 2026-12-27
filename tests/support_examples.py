"""Helpers for a test that changes a copy of an example project."""

from __future__ import annotations

from pathlib import Path


def drop_downstream(project_dir: Path) -> None:
    """Remove the `downstream:` block, the last one in the example's project file,
    for a test that renames or removes the models it names."""
    path = project_dir / "stel_project.yml"
    kept, found, _ = path.read_text(encoding="utf-8").partition("\ndownstream:")
    assert found, "the example no longer declares a downstream"
    path.write_text(kept + "\n", encoding="utf-8")
