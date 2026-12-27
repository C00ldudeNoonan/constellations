"""What a case gives an integration, and what the integration reports back.

An integration package supplies one function, `start(scenario) -> Session`, as
the pytest fixture `conformance_driver`. Everything else is in this package, so
a second integration runs the same cases unchanged (ADR-0096, decision 6).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class Scenario:
    """One stel project under one orchestrator, for the length of a case."""

    command: tuple[str, ...]
    """Starts stel. The integration appends stel's own arguments."""
    project_dir: Path
    manifest: Path
    """The `manifest.json` to load the asset graph from."""
    max_retries: int
    """How many more times a build may run when stel says `busy` or `retryable`."""
    stop_grace_seconds: float
    """How long to wait after each signal when a build is cancelled."""


@dataclass(frozen=True)
class Build:
    """One request to build every model, as a person or a schedule would make it."""

    approve_source_deletions: tuple[str, ...] = ()
    """`MODEL=TOKEN` values a person typed into this one run."""
    cancel_when: Path | None = None
    """Cancel the run once this file exists."""
    failing_refreshes: frozenset[str] = field(default_factory=frozenset)
    """Downstreams whose refresh fails after this build."""


@dataclass(frozen=True)
class Observed:
    """What the orchestrator did with one build."""

    state: str
    """`success`, `failed` or `cancelled`."""
    published: frozenset[str]
    """Models reported as changed."""
    refreshed: tuple[str, ...]
    """Downstreams whose refresh was started after this build, in order."""
    log: str
    """What the orchestrator shows a person about this build."""
    metadata: str
    """Everything the orchestrator stored as metadata, as text."""


class Session(Protocol):
    edges: frozenset[tuple[str, str]]
    """`(upstream, downstream)` model names in the orchestrator's asset graph."""

    def build(self, request: Build) -> Observed: ...


Driver = Callable[[Scenario], Session]
