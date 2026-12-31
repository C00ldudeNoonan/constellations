"""One `stel run` in its own process, stopped at a named warehouse write.

`tests/test_motherduck_overlap.py` starts two of these against one MotherDuck
database. A second process is what a second operator or CI job is, and stopping
each at a chosen write is what makes an interleaving repeatable: left to race,
two runs would meet at a different point every time.

Run as a script: ``python support_overlapping_runs.py <project> <hold>...``,
where each hold is ``<adapter method>:<table>``. At the first call that matches,
the process writes ``<project>/held-<n>`` and waits for ``<project>/go-<n>``.
"""
from __future__ import annotations

import json
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

WRITES = (
    "materialize_full",
    "materialize_full_chunks",
    "materialize_incremental",
    "materialize_incremental_with_state",
    "replace_children",
    "delete_rows_and_state",
    "delete_guarded_extraction_rows",
    "write_sync_watermark",
)
HOLD_SECONDS = 240.0


def _target(first: Any) -> str:
    return first if isinstance(first, str) else str(first.model_name)


def _wait_for(path: Path) -> None:
    deadline = time.monotonic() + HOLD_SECONDS
    while not path.exists():
        if time.monotonic() > deadline:
            raise TimeoutError(f"nothing created {path.name}")
        time.sleep(0.05)


def _held(name: str, original: Callable[..., Any], project: Path, holds: list[str]) -> Any:
    def call(self: Any, *args: Any, **kwargs: Any) -> Any:
        write = f"{name}:{_target(args[0])}"
        with (project / "writes.log").open("a", encoding="utf-8") as log:
            log.write(write + "\n")
        if write in holds:
            position = holds.index(write)
            holds[position] = ""
            (project / f"held-{position}").touch()
            _wait_for(project / f"go-{position}")
        return original(self, *args, **kwargs)

    return call


def main(project: Path, holds: list[str], *, full_refresh: bool) -> None:
    from stel.adapters.duckdb import DuckDBAdapter
    from stel.runner import run_project

    for name in WRITES:
        setattr(DuckDBAdapter, name, _held(name, getattr(DuckDBAdapter, name), project, holds))
    try:
        results = run_project(project, full_refresh=full_refresh)
        outcome: dict[str, Any] = {
            "models": {r.model_name: r.status for r in results},
            "errors": [str(e) for r in results for e in r.errors],
        }
    except Exception as error:  # the refusal is what the parent process asserts on
        outcome = {"models": {}, "errors": [f"{type(error).__name__}: {error}"]}
    (project / "outcome.json").write_text(json.dumps(outcome), encoding="utf-8")


if __name__ == "__main__":
    arguments = sys.argv[2:]
    main(
        Path(sys.argv[1]),
        [a for a in arguments if a != "--full-refresh"],
        full_refresh="--full-refresh" in arguments,
    )
