"""Replace a text artifact in one step, so a reader sees the old file or the new one.

The text goes to a temporary file beside the target, which `os.replace` then
moves over it. The temporary file is opened with ordinary permissions, not
`mkstemp`'s owner-only ones: another user's MCP server may read the manifest.

On Windows the move fails while another process has the target open, because an
ordinary reader does not share delete access. Readers of these files close them
in milliseconds, so the move is retried for a short while. A file still held
after that is an error, never an in-place write: that would show the reader a
half-written document.
"""

from __future__ import annotations

import os
import re
import sys
import time
from collections.abc import Callable
from pathlib import Path
from uuid import uuid4

_ATTEMPTS = 40
_RETRY_SECONDS = 0.05

_TEMPORARY_NAME = re.compile(r"^\.(?P<target>.+)\.[0-9a-f]{32}\.tmp$")


class ArtifactWriteError(OSError):
    """An artifact could not be replaced. Names the file and the error's class only."""


def temporary_target(filename: str) -> str | None:
    """The artifact a leftover temporary file was for, or None if it is not one."""
    match = _TEMPORARY_NAME.fullmatch(filename)
    return match.group("target") if match else None


def replace_text(path: Path, text: str) -> None:
    """Write `text` to `path` as UTF-8, atomically. Creates the parent directory."""
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")

    def write() -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with temporary.open("x", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        _while_held(lambda: os.replace(temporary, path))

    try:
        write()
    except OSError as error:
        raise _failure(path, error) from error
    finally:
        # Gone already unless the write or the move failed or was interrupted.
        temporary.unlink(missing_ok=True)


def discard(path: Path) -> None:
    """Remove an artifact. Absent is fine."""
    try:
        _while_held(lambda: path.unlink(missing_ok=True))
    except OSError as error:
        raise _failure(path, error) from error


def _failure(path: Path, error: OSError) -> ArtifactWriteError:
    return ArtifactWriteError(f"Could not replace {path.name} [{type(error).__name__}]")


def _while_held(action: Callable[[], None]) -> None:
    """Run `action`, waiting out a Windows reader that has the file open."""
    for _ in range(_ATTEMPTS - 1):
        try:
            action()
            return
        except PermissionError:
            if sys.platform != "win32":
                raise
        time.sleep(_RETRY_SECONDS)
    action()
