"""The one thing this package supplies to the shared conformance suite."""

from __future__ import annotations

import pytest

# Before the suite is imported, so that its assertions explain themselves.
pytest.register_assert_rewrite("stel_conformance.suite")

from driver import DagsterSession  # noqa: E402
from stel_conformance.contract import Driver  # noqa: E402


@pytest.fixture
def conformance_driver() -> Driver:
    return DagsterSession
