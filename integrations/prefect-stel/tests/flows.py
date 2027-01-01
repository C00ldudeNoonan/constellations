"""The flow the driver runs, in a file of its own: a cancelled run is a real
deployment run, and Prefect imports its flow in another process."""

# No `from __future__ import annotations` here: when Prefect loads the file of a
# deployed flow, it cannot resolve the class of a parameter from a string, and
# the run fails before it starts. The Prefect page says so too.

import functools
from typing import Any

from prefect import flow
from prefect_stel import StelBuildConfig, StelProject, build_stel, revoke_stel
from stel_conformance.project import DOWNSTREAMS


def _refresh(name: str, failing: list[str]) -> None:
    if name in failing:
        raise RuntimeError(f"the refresh of {name} failed")


@flow
def build_shop(
    project: dict[str, Any],
    failing_refreshes: list[str],
    config: StelBuildConfig | None = None,
) -> None:
    build_stel(
        StelProject(**project),
        refresh={
            name: functools.partial(_refresh, name, failing_refreshes) for name in DOWNSTREAMS
        },
        config=config,
    )


@flow
def revoke_shop(project: dict[str, Any]) -> None:
    revoke_stel(
        StelProject(**project),
        refresh={name: functools.partial(_refresh, name, []) for name in DOWNSTREAMS},
    )
