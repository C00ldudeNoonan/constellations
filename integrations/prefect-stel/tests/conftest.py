"""The one thing this package supplies to the shared conformance suite, and a
Prefect of its own to run it in: a temporary server on this machine, a
temporary home, and no telemetry.

The environment is set before Prefect is first imported, which is when it
reads it. Nothing here may reach the Prefect a developer really uses.
"""

from __future__ import annotations

import atexit
import os
import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest

# A developer's own server, key or profile, which a test must never write to.
for _name in [name for name in os.environ if name.startswith("PREFECT_")]:
    del os.environ[_name]
_HOME = Path(tempfile.mkdtemp(prefix="prefect-stel-tests-"))
atexit.register(shutil.rmtree, _HOME, ignore_errors=True)
os.environ.update(
    PREFECT_HOME=str(_HOME),
    PREFECT_PROFILES_PATH=str(_HOME / "profiles.toml"),
    # Named as well as the home: an older Prefect takes these three from the real
    # home directory whatever `PREFECT_HOME` says.
    PREFECT_LOGGING_CONFIG_PATH=str(_HOME / "logging.yml"),
    PREFECT_LOCAL_STORAGE_PATH=str(_HOME / "storage"),
    PREFECT_SERVER_MEMO_STORE_PATH=str(_HOME / "memo_store.toml"),
    DO_NOT_TRACK="1",
    PREFECT_SERVER_ANALYTICS_ENABLED="false",
    # The driver reads both back: do not make it wait for a batch to fill.
    PREFECT_LOGGING_TO_API_BATCH_INTERVAL="0.1",
    PREFECT_SERVER_SERVICES_EVENT_PERSISTER_FLUSH_INTERVAL="0.1",
)

# Before the suite is imported, so that its assertions explain themselves.
pytest.register_assert_rewrite("stel_conformance.suite")

from driver import PrefectSession, forget_everything  # noqa: E402
from prefect.settings import get_current_settings  # noqa: E402
from prefect.testing.utilities import prefect_test_harness  # noqa: E402
from stel_conformance.contract import Driver  # noqa: E402


@pytest.fixture(scope="session")
def prefect_home() -> Path:
    return _HOME


@pytest.fixture(scope="session", autouse=True)
def _prefect_server() -> Iterator[None]:
    # Before anything is started, and for every setting: one path that kept its
    # default would write into the Prefect of whoever runs the tests.
    real = str(Path.home() / ".prefect")
    settings = get_current_settings().to_environment_variables()
    astray = sorted(name for name, value in settings.items() if real in value)
    assert not astray, f"these settings still point at {real}: {', '.join(astray)}"
    with prefect_test_harness(server_startup_timeout=180):
        yield


@pytest.fixture(autouse=True)
def _nothing_remembered() -> None:
    """Every case is about the same project, and one server serves them all."""
    forget_everything()


@pytest.fixture
def conformance_driver() -> Driver:
    return PrefectSession
