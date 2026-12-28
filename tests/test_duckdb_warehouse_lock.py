"""A DuckDB warehouse file another process holds is refused, not crashed on (#996).

`stel mcp serve` keeps a DuckDB-native index's file open once it has answered a
search, and `stel run` then died on DuckDB's own exception: a traceback carrying
the file path and the holder's executable and pid. The holder here is a real
second process, because the lock is the operating system's and a double would
only prove what the double says.
"""

from __future__ import annotations

import json
import subprocess
import sys
import traceback
from collections.abc import Iterator
from pathlib import Path

import duckdb
import pytest
from click.testing import CliRunner

from stel.adapters import AdapterError
from stel.adapters.duckdb import DuckDBAdapter, DuckDBWarehouseConfig
from stel.cli import cli
from stel.duckdb_lock import names_a_held_lock
from stel.retrieval import RetrievalError
from stel.retrieval.base import StoreRole
from stel.retrieval.duckdb import DuckDBConfig, DuckDBStore
from stel.search import PhaseTimings, SearchError, SearchSession

pytestmark = pytest.mark.e2e

# Opens the file, says so, and keeps it until stdin closes. If the test process
# dies the pipe closes with it, so a holder cannot outlive the suite.
_HOLDER = """\
import sys

import duckdb

connection = duckdb.connect(sys.argv[1])
print("ready", flush=True)
sys.stdin.read()
"""


@pytest.fixture
def project(tmp_path: Path) -> Path:
    root = tmp_path / "proj"
    files = {
        "stel_project.yml": "name: held\nversion: '0.1.0'\nprofile: held\n",
        "profiles.yml": "held:\n  target: dev\n  outputs:\n    dev:\n      warehouse:\n"
        "        type: duckdb\n        path: ./target/db.duckdb\n        schema: main\n",
        "sources/src.yml": "version: 2\nsources:\n  - name: docs\n    path: data/docs\n"
        "    file_pattern: '*.json'\n",
        "models/m.yml": "version: 2\nmodels:\n  - name: notes\n    source: ref('docs')\n"
        "    materialization: incremental\n"
        "    extraction:\n      backend: json\n      options:\n        fields: [note_id]\n"
        "    tests:\n      - not_null: note_id\n",
        "data/docs/d0.json": json.dumps({"note_id": "n0"}),
    }
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    (root / "target").mkdir()
    return root


@pytest.fixture
def database(project: Path) -> Path:
    path = project / "target" / "db.duckdb"
    duckdb.connect(str(path)).close()
    return path


@pytest.fixture
def holder(database: Path) -> Iterator[subprocess.Popen[str]]:
    with subprocess.Popen(
        [sys.executable, "-c", _HOLDER, str(database)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    ) as process:
        try:
            assert process.stdout is not None
            assert process.stdout.readline().strip() == "ready"
            yield process
        finally:
            process.kill()
            process.wait(timeout=30)


def _native_fragments(database: Path, holder: subprocess.Popen[str]) -> tuple[str, ...]:
    """What DuckDB's message carries and stel's must not."""
    return ("IO Error", "IOException", f"PID {holder.pid}", str(database), database.name)


@pytest.mark.parametrize(
    "command",
    [
        ["run"],
        ["build"],
        ["test"],
        ["show", "notes"],
        ["plan"],
        ["adopt", "--select", "notes"],
        ["ls", "--orphans"],
        ["eval"],
    ],
    ids=lambda command: command[0],
)
def test_a_command_on_a_held_warehouse_says_what_to_do(
    project: Path, database: Path, holder: subprocess.Popen[str], command: list[str]
) -> None:
    result = CliRunner().invoke(cli, ["--project-dir", str(project), *command])

    # An uncaught error reaches the user as a traceback; click reports a
    # refusal by exiting.
    assert isinstance(result.exception, SystemExit), repr(result.exception)
    assert result.exit_code == 1, result.output
    assert "Error: " in result.output
    assert "already open in another process" in result.output
    assert "stel mcp serve" in result.output
    assert "run this command again" in result.output
    written = [
        path.read_text(encoding="utf-8")
        for path in (project / "target").rglob("*")
        if path.is_file() and path != database and path.name != "run_results.json"
    ]
    results = project / "target" / "run_results.json"
    if results.exists():
        # Its target block names the warehouse on purpose, on every run.
        payload = json.loads(results.read_text(encoding="utf-8"))
        del payload["metadata"]["target"]
        written.append(json.dumps(payload))
    for fragment in _native_fragments(database, holder):
        assert fragment not in result.output
        assert not any(fragment in text for text in written)


def test_the_run_succeeds_once_the_holder_stops(
    project: Path, holder: subprocess.Popen[str]
) -> None:
    """The refusal's advice is true, and the refused run left nothing behind."""
    arguments = ["--project-dir", str(project), "run"]
    assert CliRunner().invoke(cli, arguments).exit_code == 1

    holder.kill()
    holder.wait(timeout=30)

    result = CliRunner().invoke(cli, arguments)
    assert result.exit_code == 0, result.output


def test_no_native_text_survives_in_the_exception_chain(
    database: Path, holder: subprocess.Popen[str]
) -> None:
    """`raise ... from` hides the native error but `__context__` would keep it."""
    adapter = DuckDBAdapter(DuckDBWarehouseConfig(path=database))
    with pytest.raises(AdapterError, match="duckdb_warehouse_locked") as raised:
        adapter.__enter__()

    linked: list[BaseException | None] = [raised.value]
    while linked:
        error = linked.pop()
        if error is not None:
            assert isinstance(error, AdapterError)
            linked += [error.__cause__, error.__context__]
    rendered = "".join(traceback.format_exception(raised.value))
    assert str(database) not in rendered
    assert f"PID {holder.pid}" not in rendered


def test_a_file_that_is_not_a_database_is_not_called_locked(database: Path) -> None:
    """DuckDB raises the same exception type for both; telling an operator to
    stop a server that is not running would send them the wrong way."""
    database.write_bytes(b"not a database" * 1000)
    adapter = DuckDBAdapter(DuckDBWarehouseConfig(path=database))

    with pytest.raises(AdapterError, match="duckdb_connect_failed") as raised:
        adapter.__enter__()

    assert "another process" not in str(raised.value)
    assert str(database) not in "".join(traceback.format_exception(raised.value))


def _store(database: Path) -> DuckDBStore:
    return DuckDBStore(
        DuckDBConfig(path=str(database)),
        project_name="held",
        target_name="dev",
        alias="default",
        role=StoreRole.SERVE,
    )


def test_a_search_store_that_is_not_a_database_is_not_called_locked(database: Path) -> None:
    database.write_bytes(b"not a database" * 1000)

    with pytest.raises(RetrievalError, match="duckdb_connect_failed"):
        _store(database).__enter__()


def test_a_search_on_a_held_store_is_a_search_error(
    project: Path, database: Path, holder: subprocess.Popen[str]
) -> None:
    """`stel search` beside a server reached the terminal as a traceback, because
    the store is opened before the search's own error handling starts."""
    session = SearchSession(project, target=None, profiles_dir=None)
    with pytest.raises(SearchError, match="duckdb_database_locked"):
        session.store("default", lambda: _store(database), PhaseTimings())


def test_no_native_text_survives_in_a_held_store_search_chain(
    project: Path, database: Path, holder: subprocess.Popen[str]
) -> None:
    """The store and the search session carry the same guarantee as the adapter:
    nothing walking `__cause__` or `__context__` reaches DuckDB's message, which
    names the file and the holder's pid (#996)."""
    session = SearchSession(project, target=None, profiles_dir=None)
    with pytest.raises(SearchError, match="duckdb_database_locked") as raised:
        session.store("default", lambda: _store(database), PhaseTimings())

    linked: list[BaseException | None] = [raised.value]
    while linked:
        error = linked.pop()
        if error is not None:
            assert isinstance(error, SearchError | RetrievalError)
            linked += [error.__cause__, error.__context__]


@pytest.mark.parametrize(
    ("message", "held"),
    [
        (
            'IO Error: Could not set lock on file "{path}": Conflicting lock is held in '
            "/usr/bin/python3.12 (PID 29). See also https://duckdb.org/docs",
            True,
        ),
        ('IO Error: Could not set lock on file "{path}": No locks available', False),
        ('IO Error: Cannot open file "{path}": Permission denied', False),
    ],
)
def test_the_posix_lock_message_is_told_from_other_failures(message: str, held: bool) -> None:
    """DuckDB's POSIX wording, pinned where the suite may run on Windows. The path
    is the user's, so a directory named after the lock message proves nothing."""
    path = Path("/data/Conflicting lock is held in/db.duckdb")

    assert names_a_held_lock(message.format(path=path), path) is held
