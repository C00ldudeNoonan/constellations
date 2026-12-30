"""Opening the group's warehouse to read it, or to write under its claim, with no
error that could quote a share (issue #1068, issue #1127)."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

from ..adapters import AdapterError, create_adapter
from ..retrieval import RetrievalError
from .landing import LandingError

if TYPE_CHECKING:
    from ..adapters.base import WarehouseAdapter
    from ..config.profile import WarehouseConfig


class ShareWarehouseError(Exception):
    """The group's warehouse failed. Names the failure's class and nothing else."""


@contextmanager
def reading(warehouse: WarehouseConfig, project_dir: Path) -> Iterator[WarehouseAdapter | None]:
    """The warehouse, with nothing created in it. None if its file is not there
    yet, because opening DuckDB would make it."""
    local_path = warehouse.local_path()
    # Joined as the adapter joins it: an inline `duckdb:` path is relative.
    if local_path is not None and not (project_dir / local_path).exists():
        yield None
        return
    with (
        content_free_errors("read"),
        create_adapter(warehouse, project_dir=project_dir).preflight_reads() as adapter,
    ):
        yield adapter


@contextmanager
def writing(warehouse: WarehouseConfig, project_dir: Path) -> Iterator[WarehouseAdapter]:
    adapter = create_adapter(warehouse, project_dir=project_dir)
    with content_free_errors("write to"), adapter.writer_claim(), adapter:
        yield adapter


@contextmanager
def content_free_errors(doing: str) -> Iterator[None]:
    """A driver's own message can quote the row it failed on."""
    try:
        yield
    except (AdapterError, LandingError, RetrievalError, ShareWarehouseError):
        raise
    except Exception as error:
        raise ShareWarehouseError(
            f"could not {doing} the group's warehouse ({type(error).__name__})"
        ) from None
