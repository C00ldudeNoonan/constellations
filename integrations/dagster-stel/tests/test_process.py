"""Running a command and reading both of its streams."""

from __future__ import annotations

import sys

from dagster_stel import process

_BOTH = """\
import sys

for number in range(3):
    print(f"line {number}", file=sys.stderr, flush=True)
# More than a pipe holds: a reader that waits for the exit first never sees it.
sys.stdout.write("x" * 1_000_000)
sys.exit(7)
"""


def test_stdout_is_returned_whole_and_stderr_arrives_in_order() -> None:
    lines: list[str] = []

    done = process.run(
        [sys.executable, "-c", _BOTH], on_stderr_line=lines.append, stop_grace_seconds=1
    )

    assert done.exit_code == 7
    assert done.stdout == "x" * 1_000_000
    assert lines == ["line 0", "line 1", "line 2"]
