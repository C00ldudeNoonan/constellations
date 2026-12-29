"""A flow another team would own: what refreshes a downstream, as a deployment."""

from __future__ import annotations

from pathlib import Path

from prefect import flow


@flow
def refresh_board(allowed: str) -> None:
    if not Path(allowed).exists():
        raise RuntimeError("the dashboard is down")
