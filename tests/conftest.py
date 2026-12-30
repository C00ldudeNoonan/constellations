from __future__ import annotations

import logging
import os
import subprocess
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest


@pytest.fixture
def example_project_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "examples" / "invoice_pipeline"


@pytest.fixture(autouse=True)
def _restore_stel_logging() -> Iterator[None]:
    """Undo whatever a test did to the `stel` logger (issue #518).

    `configure_verbose_logging` sets `propagate = False` so progress lines reach the
    operator rather than a parent handler, and it is process-global by nature:
    a CLI configures logging once for the run. A test that invokes the CLI with
    `-v` therefore leaves propagation off for every test that follows, and
    `caplog` listens on the *root* logger -- so any later assertion about a
    `stel` log record silently sees nothing.

    That was real: `tests/test_search.py::test_search_v_reports_timings_on_
    stderr_and_leaves_json_parseable` broke `tests/test_append_logs.py::
    test_a_failed_log_write_does_not_raise` whenever the two ran together. The
    full suite passed, because a third file happened to reconfigure logging in
    between, so **CI could not catch it** -- it only appeared when someone ran a
    subset, which is what you do while iterating.

    Restoring here rather than in each offending test, because the next such
    test would reintroduce it and the failure surfaces far from its cause.

    The state restored is the one from before any test ran, and it is restored
    before each test as well as after. pytest sets up module- and session-scoped
    fixtures before this one, so a snapshot taken here would save what such a
    fixture changed and keep it for the rest of the process (issue #1128).
    """
    _reset_stel_logging()
    try:
        yield
    finally:
        _reset_stel_logging()


# `logging_setup` remembers its own handlers as attributes on the logger so each
# configure call can replace rather than stack; restoring the handler list
# without them would leave the policy helper believing a channel is still
# installed (issue #590).
_STEL_CHANNEL_ATTRS = (
    "_stel_verbose_handler",
    "_stel_diagnostics_handler",
    "_stel_fallback_handler",
    "_stel_provider_diagnostics_handler",
)

# Read when pytest imports this file, which is before any fixture can run.
_STEL_LOGGER = logging.getLogger("stel")
_STEL_HANDLERS = tuple(_STEL_LOGGER.handlers)
_STEL_LEVEL, _STEL_PROPAGATE = _STEL_LOGGER.level, _STEL_LOGGER.propagate
_STEL_CHANNELS = {name: getattr(_STEL_LOGGER, name, None) for name in _STEL_CHANNEL_ATTRS}


def _reset_stel_logging() -> None:
    for handler in _STEL_LOGGER.handlers:
        if handler not in _STEL_HANDLERS:
            handler.close()
    _STEL_LOGGER.handlers[:] = _STEL_HANDLERS
    _STEL_LOGGER.setLevel(_STEL_LEVEL)
    _STEL_LOGGER.propagate = _STEL_PROPAGATE
    for name, handler in _STEL_CHANNELS.items():
        setattr(_STEL_LOGGER, name, handler)


@pytest.fixture(autouse=True)
def _restore_watch_run_project() -> Iterator[None]:
    """Undo a fake `run_project` that `cli_services.watch` kept.

    The CLI imports that module lazily, and it binds `run_project` by name. A
    test that patches `stel.runner.run_project` and is the first to invoke
    `stel run` therefore leaves the fake there after `monkeypatch` has undone
    its own patch, and every later `run --watch` test in the process calls it.
    Which tests failed depended on the order the workers ran the files in.

    Autouse fixtures are torn down after the ones a test asks for, so the
    runner holds the real function again by the time this reads it. Nothing is
    imported here: `stel.runner` takes seconds, and most runs do not need it.
    """
    yield
    watch = sys.modules.get("stel.cli_services.watch")
    if watch is not None:
        watch.__dict__["run_project"] = sys.modules["stel.runner"].__dict__["run_project"]


@pytest.fixture(autouse=True)
def _restore_adapter_registry() -> Iterator[None]:
    """Undo whatever a test did to the adapter registry (issue #518, #395).

    `_REGISTRY` is process-global and `register` is a plain assignment, so a
    test that registers a stub adapter leaves it there for every test that
    follows -- and one that registers a name an adapter already owns replaces
    the real adapter, which surfaces as an unrelated failure in some other
    file.

    Snapshotting here rather than in the test that happens to register one,
    because the next such test will not know to: a `finally` that deletes its
    own key restores nothing if the key was already taken.
    """
    from stel.adapters.registry import _REGISTRY

    snapshot = dict(_REGISTRY)
    try:
        yield
    finally:
        _REGISTRY.clear()
        _REGISTRY.update(snapshot)


@pytest.fixture(autouse=True)
def _restore_interactive_auth() -> Iterator[None]:
    """Undo `stel mcp serve` refusing browser sign-in for the process (ALE-992).

    `refuse_interactive_auth` is process-global by nature: a served process
    never opens a browser. A test that starts the server through the CLI would
    otherwise leave it refused for every later test that builds a Snowflake
    connection, and the failure would surface in an unrelated file.
    """
    from stel.interactive_auth import allow_interactive_auth

    allow_interactive_auth()
    try:
        yield
    finally:
        allow_interactive_auth()


@pytest.fixture(autouse=True)
def _restore_nlp_provider_registry() -> Iterator[None]:
    """Undo whatever a test did to the NLP provider registry (issue #222).

    The registry and its discovery state are module-level, and
    `register_nlp_provider` is a plain insert, so a test that registers a fake
    provider (or runs discovery against a fake distribution) would leave it
    registered for every file that follows. Restored here, not in the test that
    registers, because the next one will not know to.
    """
    from stel.text import nlp_registry

    registry = dict(nlp_registry._REGISTRY)
    distributions = dict(nlp_registry._PLUGIN_DISTRIBUTIONS)
    incompatible = dict(nlp_registry._INCOMPATIBLE_PLUGINS)
    complete = nlp_registry._DISCOVERY_COMPLETE
    try:
        yield
    finally:
        nlp_registry._REGISTRY.clear()
        nlp_registry._REGISTRY.update(registry)
        nlp_registry._PLUGIN_DISTRIBUTIONS.clear()
        nlp_registry._PLUGIN_DISTRIBUTIONS.update(distributions)
        nlp_registry._INCOMPATIBLE_PLUGINS.clear()
        nlp_registry._INCOMPATIBLE_PLUGINS.update(incompatible)
        nlp_registry._DISCOVERY_COMPLETE = complete


@pytest.fixture
def make_junction() -> Iterator[Callable[[Path, Path], None]]:
    """Create a Windows directory junction (no privilege needed); skip elsewhere.

    A junction is a reparse point that `is_symlink()` and `S_ISLNK` both report
    as False (issue #851). Each is removed with `os.rmdir`, which drops the link
    without touching its target, never `rmtree` through it.
    """
    made: list[Path] = []

    def make(link: Path, target: Path) -> None:
        if sys.platform != "win32":
            pytest.skip("directory junctions exist only on Windows")
        done = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link), str(target)],
            capture_output=True,
            check=False,
        )
        if done.returncode != 0:
            pytest.skip("could not create a directory junction")
        made.append(link)

    yield make
    for link in made:
        if link.exists(follow_symlinks=False):
            os.rmdir(link)


@pytest.fixture(scope="session")
def blank_pipeline(tmp_path_factory: pytest.TempPathFactory) -> str:
    """A spaCy pipeline with no model. Presidio still finds whatever it matches by
    pattern, which is every entity type a share always redacts."""
    import spacy

    path = tmp_path_factory.mktemp("spacy") / "blank_en"
    spacy.blank("en").to_disk(path)
    return str(path)


@pytest.fixture(params=["duckdb", "bigquery"])
def warehouse(request: pytest.FixtureRequest) -> Iterator[dict[str, Any] | None]:
    """Runs a test twice: on the DuckDB file of its own project (None), and on a
    BigQuery dataset that is dropped afterwards, if a project for it is set."""
    if request.param == "duckdb":
        yield None
        return
    project = os.environ.get("STEL_BQ_TEST_PROJECT")
    if not project:
        pytest.skip("set STEL_BQ_TEST_PROJECT to run BigQuery integration")
    from stel.adapters import create_adapter, parse_warehouse_config
    from stel.adapters.bigquery import BigQueryAdapter

    config = {
        "type": "bigquery",
        "project": project,
        "dataset": "stel_it_" + os.urandom(3).hex(),
    }
    yield config
    adapter = create_adapter(parse_warehouse_config(config))
    assert isinstance(adapter, BigQueryAdapter)
    adapter._reset_storage_for_test()
