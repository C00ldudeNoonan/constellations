"""Writing the files `stel share` keeps in a personal project's `.stel/`."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

PRIVATE_DIR = Path(".stel")


def write_private(path: Path, content: bytes) -> None:
    """Replace `path` in one step, readable by its owner only.

    The caller refuses links first, in its own words.
    """
    path.parent.mkdir(mode=0o700, exist_ok=True)
    ignore = path.parent / ".gitignore"
    if not ignore.exists(follow_symlinks=False):
        # What is kept here is private, and a personal project may be a git
        # repository.
        ignore.write_text("*\n", encoding="utf-8")
    # `mkstemp` creates the file with owner-only permissions.
    descriptor, name = tempfile.mkstemp(
        dir=path.parent, prefix=f"{path.stem}-", suffix=".tmp"
    )
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as output:
            output.write(content)
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
