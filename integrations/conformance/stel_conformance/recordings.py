"""The situations a case can put stel in, and what real stel printed in each.

`SEQUENCES` is the one list of them. stel's own test suite walks it with real
stel and keeps `recordings/*.json` equal to what it prints
(`tests/test_conformance_recordings.py` at the repository root), so the stub
cannot drift from stel. The cases marked **R** walk the same list with a real
stel in place of the stub.
"""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import project

_DIRECTORY = Path(__file__).resolve().parent / "recordings"
_HEX_32 = re.compile(r"\b[0-9a-f]{32}\b")
_HEX_64 = re.compile(r"\b[0-9a-f]{64}\b")
_TIMES = {"generated_at", "started_at", "completed_at"}
_DURATIONS = {"elapsed_seconds", "duration_seconds"}
APPROVAL = re.compile(r"--approve-source-deletions (\w+=[0-9a-f]{64})")


def _nothing(_root: Path) -> None:
    return None


@dataclass(frozen=True)
class Step:
    name: str
    arrange: Callable[[Path], None] = _nothing
    """Changes the project just before the build."""
    how: str = "plain"
    """`held`: another process holds the warehouse. `signalled`: stel is
    interrupted. `approved`: the build carries the approval the last one named.
    `revoke`: `stel revoke` runs in place of a build. `withdrawn`: the same, after
    the person who sent a share took it back."""


@dataclass(frozen=True)
class Sequence:
    steps: tuple[Step, ...]
    guard: bool = False
    failing_test: bool = False
    shares: bool = False
    """The project reads landed shares, and one has landed. Recorded only: landing
    one needs stel's `pii` extra, which a real stel under a case may not have."""


SEQUENCES: dict[str, Sequence] = {
    "chain": Sequence((Step("first"), Step("unchanged"))),
    "recovery": Sequence(
        (
            Step("totals_raises", lambda root: project.tell_totals(root, **{"raise": True})),
            Step("totals_recovers", project.tell_totals),
        )
    ),
    "tested": Sequence(
        (Step("test_fails"), Step("test_fixed", project.fix_test)), failing_test=True
    ),
    "guarded": Sequence(
        (
            Step("first"),
            Step("deletion_refused", project.delete_a_document),
            Step("deletion_approved", how="approved"),
            Step("approval_reused", how="approved"),
        ),
        guard=True,
    ),
    "broken": Sequence((Step("config_error", project.break_the_project),)),
    "revoked": Sequence(
        (Step("first"), Step("revoke", how="withdrawn"), Step("revoke_again", how="revoke")),
        shares=True,
    ),
    "held": Sequence((Step("busy", how="held"),)),
    "stopped": Sequence(
        (Step("interrupted", lambda root: project.tell_totals(root, signal=True), "signalled"),)
    ),
}


@dataclass(frozen=True)
class Recorded:
    exit_code: int
    payload: dict[str, Any]

    def changed(self) -> dict[str, Any]:
        """A copy of the payload, for a case that needs stel to say something else."""
        return copy.deepcopy(self.payload)


def path_of(sequence: str) -> Path:
    return _DIRECTORY / f"{sequence}.json"


def manifest_path(*, search: bool) -> Path:
    return _DIRECTORY / ("manifest_search.json" if search else "manifest.json")


def load(sequence: str) -> dict[str, Recorded]:
    steps = json.loads(path_of(sequence).read_text(encoding="utf-8"))["steps"]
    return {step["name"]: Recorded(step["exit_code"], step["payload"]) for step in steps}


def render(steps: list[dict[str, Any]], root: Path) -> str:
    """The file for one sequence: what stel printed, with what differs from one
    run or machine to the next replaced by fixed values."""
    names: dict[str, str] = {}
    cleaned = [
        {
            "name": step["name"],
            "exit_code": step["exit_code"],
            "payload": normalize(step["payload"], root, names),
        }
        for step in steps
    ]
    return json.dumps({"steps": cleaned}, indent=2, sort_keys=True) + "\n"


def normalize(value: Any, root: Path, names: dict[str, str]) -> Any:
    """`names` keeps one stand-in for each id across a sequence, so a
    `data_version` that stayed the same still reads as the same."""
    if isinstance(value, dict):
        return {key: _field(key, item, root, names) for key, item in value.items()}
    if isinstance(value, list):
        return [normalize(item, root, names) for item in value]
    if isinstance(value, str):
        return _text(value, root, names)
    return value


def _field(key: str, value: Any, root: Path, names: dict[str, str]) -> Any:
    if key in _TIMES and value is not None:
        return "2026-01-01T00:00:00+00:00"
    if key in _DURATIONS:
        return 0.0
    if key == "dbt_ml_version":
        return "0.0.0"
    return normalize(value, root, names)


def _text(value: str, root: Path, names: dict[str, str]) -> str:
    for spelling in {str(root), root.as_posix(), str(root).replace("\\", "\\\\")}:
        if spelling in value:
            # A path under the project: one spelling on every platform.
            value = value.replace(spelling, "/project").replace("\\", "/")
    value = _HEX_64.sub("a" * 64, value)
    return _HEX_32.sub(lambda match: _stand_in(match.group(), names), value)


def _stand_in(found: str, names: dict[str, str]) -> str:
    if found not in names:
        names[found] = f"{len(names) + 1:032x}"
    return names[found]


# What an integration may read from `manifest.json`. The recorded manifests hold
# nothing else, so an integration that reads more fails here first.
_MANIFEST_MODEL_FIELDS = ("name", "description", "tags", "tests")


def render_manifest(manifest: dict[str, Any]) -> str:
    kept = {
        "manifest_version": manifest["manifest_version"],
        "project": {"name": manifest["project"]["name"]},
        "models": [
            {name: model[name] for name in _MANIFEST_MODEL_FIELDS}
            for model in manifest["models"]
        ],
        "downstream": manifest["downstream"],
        "dag": manifest["dag"],
    }
    return json.dumps(kept, indent=2, sort_keys=True) + "\n"
