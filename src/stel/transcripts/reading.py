"""Reading a transcript's lines, plain or zstd-compressed (issue #1045, ALE-1204).

Codex writes its rollouts as `rollout-*.jsonl.zst`. A compressed file is read
as a stream, never decompressed whole, under two caps: on the bytes it
decompresses to and on the length of any one line. A few kilobytes of zstd can
expand to gigabytes, so the size cap is enforced where the decompressed bytes
come out, and a file over it is refused once the cap is passed rather than
after it has been read (the principle of ALE-1065's parser bounds).

A refused or unreadable file raises `TranscriptReadError`, whose message names
the file and a fixed reason. Neither the file's content nor the decompressor's
own error text is in it.

Text decoding is the same for both forms: UTF-8 with universal newlines, as
`Path.open` gives a plain file, so a rollout converts to the same document
whether or not it was compressed.

Python 3.14 reads zstd with the standard library (`compression.zstd`). On
earlier interpreters the `zstd` extra installs its backport, imported only
when a compressed file is read.
"""
from __future__ import annotations

import importlib
import importlib.util
import io
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType
from typing import IO, TYPE_CHECKING

from ..optional_dependencies import import_optional_dependency

if TYPE_CHECKING:
    from _typeshed import WriteableBuffer

COMPRESSED_SUFFIX = ".zst"

# The largest real Codex rollout seen when this was written decompressed to
# 8.5 MB with its longest line under 1 MB (683 rollouts, 2026-12-23). The caps
# leave a wide margin above that and still bound what one file can cost.
_MiB = 1024 * 1024
_MAX_DECOMPRESSED_BYTES = 256 * _MiB
_MAX_LINE_CHARS = 16 * _MiB

_FEATURE = "Reading a compressed Codex rollout (.jsonl.zst)"
_BACKPORT = "backports.zstd"


class TranscriptReadError(ValueError):
    """A transcript file could not be read within its bounds.

    The message names the file and a fixed reason only: never a line of the
    file, and never the decompressor's message.
    """

    def __init__(self, source: Path, reason: str) -> None:
        super().__init__(f"Transcript {source} {reason}; skipped.")
        self.source = source
        self.reason = reason


def is_compressed(path: Path) -> bool:
    return path.suffix == COMPRESSED_SUFFIX


def zstd_available() -> bool:
    """Whether a compressed transcript can be read, without importing zstd."""
    if sys.version_info >= (3, 14):
        return True
    # find_spec of a dotted name imports its parent, and raises when that is
    # absent, so the namespace package is looked up first.
    if importlib.util.find_spec("backports") is None:
        return False
    return importlib.util.find_spec(_BACKPORT) is not None


def zstd_module() -> ModuleType:
    """The zstd module, or `OptionalDependencyError` naming the install."""
    if sys.version_info >= (3, 14):
        return importlib.import_module("compression.zstd")
    return import_optional_dependency(
        _BACKPORT, extra="zstd", feature=_FEATURE, distribution="backports-zstd"
    )


@contextmanager
def open_transcript(path: Path) -> Iterator[Iterator[str]]:
    """The file's text lines, decompressed and bounded when it is `.zst`.

    Iterating can raise `TranscriptReadError` for a compressed file; a plain
    file reads exactly as `Path.open` reads it.
    """
    if not is_compressed(path):
        with path.open(encoding="utf-8") as handle:
            yield handle
        return
    zstd = zstd_module()
    with (
        zstd.ZstdFile(path) as compressed,
        io.TextIOWrapper(
            io.BufferedReader(_Budgeted(compressed, path)), encoding="utf-8"
        ) as text,
    ):
        yield _bounded_lines(text, path, (zstd.ZstdError, EOFError))


def _bounded_lines(
    text: IO[str], source: Path, stream_errors: tuple[type[Exception], ...]
) -> Iterator[str]:
    while True:
        # readline stops at the limit, so an endless line costs at most the
        # cap before it is refused.
        try:
            line = text.readline(_MAX_LINE_CHARS + 1)
        except UnicodeDecodeError:
            raise TranscriptReadError(source, "is not UTF-8 text") from None
        except stream_errors:
            # EOFError is a truncated stream. The library's message is not
            # carried: a reason of stel's own is all that leaves here.
            raise TranscriptReadError(source, "is not a valid zstd stream") from None
        if not line:
            return
        if len(line) > _MAX_LINE_CHARS:
            raise TranscriptReadError(
                source, f"has a line longer than {_MAX_LINE_CHARS // _MiB} MiB"
            )
        yield line


class _Budgeted(io.RawIOBase):
    """The decompressed byte stream, refused once it passes the size cap.

    The count is taken where bytes leave the decompressor, below any buffering,
    so nothing reads more than one buffer past the cap.
    """

    def __init__(self, stream: IO[bytes], source: Path) -> None:
        super().__init__()
        self._stream = stream
        self._source = source
        self._count = 0

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: WriteableBuffer, /) -> int:
        view = memoryview(buffer).cast("B")
        data = self._stream.read(len(view))
        self._count += len(data)
        if self._count > _MAX_DECOMPRESSED_BYTES:
            raise TranscriptReadError(
                self._source,
                f"decompresses to more than {_MAX_DECOMPRESSED_BYTES // _MiB} MiB",
            )
        view[: len(data)] = data
        return len(data)
