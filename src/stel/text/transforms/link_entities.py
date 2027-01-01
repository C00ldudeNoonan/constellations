"""Link entity mentions to canonical IDs via an operator-owned alias table."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import polars as pl

from ...transforms import IncrementalContract, TransformContext
from ._linking import (
    declared_link_code_version_identity,
    declared_link_dependencies,
    declared_link_incremental_contract,
    run_links,
    validate_link_options,
)


def validate_options(options: Mapping[str, Any]) -> None:
    validate_link_options(options)


def declared_dependencies(options: Mapping[str, Any]) -> tuple[str, ...]:
    return declared_link_dependencies(options)


def code_version_identity(options: Mapping[str, Any], project_dir: Path) -> dict[str, str]:
    return declared_link_code_version_identity(options, project_dir)


def declared_incremental_contract(options: Mapping[str, Any]) -> IncrementalContract:
    return declared_link_incremental_contract(options)


def run(
    deps: dict[str, pl.DataFrame],
    ctx: TransformContext,
) -> pl.DataFrame:
    return run_links(deps, ctx)
