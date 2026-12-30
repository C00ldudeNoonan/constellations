"""Document-source seam (issue #84).

Discovery, identity, and content access for source documents live behind
`DocumentSource`, keyed by the URI scheme of `SourceConfig.path` — the same
shape as the warehouse adapter seam. Local filesystem is the reference
implementation; GCS is the first remote one.

The contract that makes incremental processing work without downloading
anything: `discover()` must produce a stable `document_id` (from the
source-relative path) and a `content_hash` that changes when the object's
bytes change — from a *listing*, not from content. Backends still consume a
local `Path`, so `fetch()` materializes one document into a per-run scratch
directory only when the runner has decided it actually needs processing.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from ..config.source import SourceConfig


class SourceError(Exception):
    pass


class SourceRootProblem(StrEnum):
    """What is wrong with a source's root. Stable: orchestrators read these."""

    MISSING = "source_root_missing"
    NOT_A_FOLDER = "source_root_not_a_folder"
    UNREADABLE = "source_root_unreadable"


class SourceRootError(SourceError):
    """The folder, bucket prefix or Drive folder a source names is not usable.

    Never reported as an empty listing: a run removes the published documents
    a listing leaves out, so "not there" read as "empty" deleted everything
    built from the source (issue #1105).

    The message reaches a command's JSON result (ADR-0096): it names the source,
    its path and an error's type or status, never a provider's own text.
    """

    def __init__(self, message: str, *, problem: SourceRootProblem) -> None:
        super().__init__(message)
        self.problem = problem

    @property
    def code(self) -> str:
        return self.problem.value


@dataclass
class DocumentRef:
    source_name: str
    relative_path: str
    document_id: str
    content_hash: str
    path: Path | None = None  # set when the document is already a local file
    source_uri: str | None = None  # e.g. gs://bucket/name#generation
    source_metadata: dict[str, Any] | None = None


@dataclass(frozen=True)
class SourceScan:
    """Listing summary for freshness checks. It has no "missing" state: a root
    that is not there raises `SourceRootError`, as it does for a run."""

    file_count: int
    newest_epoch: float | None
    newest_name: str | None
    message: str = ""


class DocumentSource(ABC):
    @abstractmethod
    def discover(
        self,
        source: SourceConfig,
        project_dir: Path,
        *,
        source_filter: Sequence[str] = (),
    ) -> list[DocumentRef]:
        """Deterministically list matching documents with stable identity.

        `source_filter` is the run's `--source-filter` globs, passed as a
        **listing hint**: a backend may use it to narrow what it enumerates,
        and may equally ignore it. The authoritative filter is applied by the
        caller over the returned refs, so a backend that narrows incorrectly
        cannot silently drop documents from a run — it can only fail to make
        the listing cheaper (issue #348).

        Raises `SourceRootError` when the source's root is missing or cannot
        be read. An empty list means the root is there and nothing in it
        matches, which a run treats as every document having been removed.
        """

    @abstractmethod
    def check_root(self, source: SourceConfig, project_dir: Path) -> None:
        """Raise what `discover` would raise for an unusable root, without
        listing the documents. At most one remote request."""

    @abstractmethod
    def fetch(self, ref: DocumentRef, work_dir: Path) -> Path:
        """Make verified document bytes available under the per-run `work_dir`.

        Implementations snapshot or download the discovered object so extraction
        cannot follow a path/object change after discovery.
        """

    @abstractmethod
    def scan(self, source: SourceConfig, project_dir: Path) -> SourceScan:
        """Cheap listing summary for `source freshness`. Raises
        `SourceRootError` where `discover` would, never an empty summary."""

    def close(self) -> None:  # noqa: B027 - optional hook, default no-op by design
        """Release any client/connection the source holds. Default: no-op
        (local sources hold nothing); remote sources override to close clients."""
