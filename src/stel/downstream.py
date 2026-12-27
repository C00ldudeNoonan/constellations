"""The project's `downstream:` block: checked at compile, reported by `build`.

stel says whether each one is ready and which version of each input it would be
reading. The orchestrator refreshes it when it is ready and those versions differ
from the ones it last delivered (ADR-0096). "Refresh what this run wrote" would
lose a change across a retry: the retry reports 0 rows for a model that published
before the first attempt failed.
"""

from __future__ import annotations

import logging
from collections.abc import Collection, Mapping, Sequence
from typing import Any

from .adapters import WarehouseAdapter
from .adapters.data_version import read_data_versions
from .config import ConfigError
from .config.downstream import DownstreamConfig
from .config.project import ProjectConfig
from .dag import parse_ref
from .execution.contracts import ModelRunResult

log = logging.getLogger(__name__)


def downstream_inputs(downstream: DownstreamConfig) -> list[str]:
    return [parse_ref(value) for value in downstream.depends_on]


def validate_downstream(
    project: ProjectConfig, *, source_names: Collection[str], model_names: Collection[str]
) -> None:
    """Refuse a declaration that could not be reported on, or that would share a
    name with a node of the graph an integration builds from the manifest."""

    def refuse(message: str, *path: str | int) -> ConfigError:
        return ConfigError(
            project.format_yaml_diagnostic(message, relative_path=("downstream", *path))
        )

    seen: set[str] = set()
    for index, downstream in enumerate(project.downstream):
        label = f"downstream '{downstream.name}'"
        if downstream.name in seen:
            raise refuse(f"{label} is declared twice", index, "name")
        seen.add(downstream.name)
        if downstream.name in source_names or downstream.name in model_names:
            raise refuse(f"{label} has the name of a source or model", index, "name")
        inputs = downstream_inputs(downstream)
        for position, name in enumerate(inputs):
            path = (index, "depends_on", position)
            if name in source_names:
                raise refuse(
                    f"{label} depends on source '{name}'; name the model that reads it, "
                    "because stel publishes models",
                    *path,
                )
            if name not in model_names:
                raise refuse(f"{label} depends on unknown model '{name}'", *path)
            if name in inputs[:position]:
                raise refuse(f"{label} names model '{name}' twice", *path)


def versions_before_run(
    adapter: WarehouseAdapter, project: ProjectConfig, selected: Collection[str]
) -> dict[str, str]:
    """The recorded versions, for the inputs this run will not report on itself.

    Read before the first model and not after the last, so that a run stopped
    half way can still be reported. The two agree: the run holds the warehouse,
    so nothing else moves a model it does not build."""
    if not _touched(project, selected):
        return {}
    try:
        return read_data_versions(adapter)
    except Exception as error:
        # The class only: a driver's message can quote SQL.
        log.warning(
            "could not read data versions [%s]; a downstream that also reads a model "
            "outside this build is reported as not ready",
            type(error).__name__,
        )
        return {}


def downstream_report(
    project: ProjectConfig,
    *,
    selected: Collection[str],
    results: Sequence[ModelRunResult],
    tested: Collection[str],
    failed_tests: Collection[str],
    versions_before: Mapping[str, str],
) -> list[dict[str, Any]]:
    """One entry for each downstream that reads a model this build selected.

    An input is good when it passed in this build, or was not part of it. A
    selected model without a passing row failed, was skipped or was never
    reached, and what it holds may be older than what it is built from."""
    rows = {result.model_name: result for result in results}
    passed = {
        name
        for name, row in rows.items()
        if not row.errors and name in tested and name not in failed_tests
    }
    versions = dict(versions_before)
    versions.update(
        (name, row.data_version) for name, row in rows.items() if row.data_version is not None
    )
    report: list[dict[str, Any]] = []
    for downstream in _touched(project, selected):
        inputs = {name: versions.get(name) for name in downstream_inputs(downstream)}
        ready = all(
            version is not None and (name in passed or name not in selected)
            for name, version in inputs.items()
        )
        report.append(
            {
                "name": downstream.name,
                "type": downstream.type,
                "ready": ready,
                "inputs": inputs,
            }
        )
    return report


def _touched(project: ProjectConfig, selected: Collection[str]) -> list[DownstreamConfig]:
    return [
        downstream
        for downstream in project.downstream
        if any(name in selected for name in downstream_inputs(downstream))
    ]
