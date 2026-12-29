"""A fixture that outlives one test must not leave logging configured (issue #1128)."""
from __future__ import annotations

import logging

import pytest

from stel.logging_setup import configure_verbose_logging


@pytest.fixture(scope="module")
def built_with_verbose_output() -> None:
    """What a module-scoped `stel build -v` leaves behind."""
    configure_verbose_logging(1)


def test_a_module_fixture_cannot_hide_stel_records_from_caplog(
    built_with_verbose_output: None, caplog: pytest.LogCaptureFixture
) -> None:
    """Such a fixture runs before a test's own fixtures, so a per-test snapshot
    saved the changed logger and put it back after every later test. A build in
    `test_mcp_upstream_project.py` failed 14 tests in another file that way, and
    with them the 0.36.0 release."""
    logging.getLogger("stel.sharing.permitted").warning("seen")

    assert "seen" in caplog.text
