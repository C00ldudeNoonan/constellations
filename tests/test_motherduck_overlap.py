"""Two overlapping `stel run` processes against one MotherDuck database (#920).

ADR-0074 makes one writer per `md:` database the operator's job, and nothing in
stel enforces it. The live tests record what an overlap does, so the
documentation states an outcome that was seen. They need `MOTHERDUCK_TOKEN`, and
they create and drop a schema of their own in `STEL_MOTHERDUCK_DATABASE`.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

from stel.adapters import create_adapter, parse_warehouse_config
from stel.cli import cli
from tests.support_word_tokens import word_tokens_project, write_doc

pytestmark = pytest.mark.e2e

live = pytest.mark.skipif(
    not os.environ.get("MOTHERDUCK_TOKEN"),
    reason="requires a live MotherDuck token in MOTHERDUCK_TOKEN",
)

SCRIPT = Path(__file__).with_name("support_overlapping_runs.py")
PUBLISH_PARENT = "materialize_incremental_with_state:documents"
PUBLISH_CHILD = "replace_children:word_tokens"
MARK_CHILD_SYNCED = "write_sync_watermark:word_tokens"


@dataclass
class Checkout:
    """One operator's copy of the project, and the run they have in progress."""

    path: Path
    process: subprocess.Popen[bytes] | None = None

    def start(self, hold: str | None = None) -> None:
        for name in ("held-0", "go-0", "outcome.json"):
            (self.path / name).unlink(missing_ok=True)
        with (self.path / "output.txt").open("wb") as output:
            self.process = subprocess.Popen(
                [sys.executable, str(SCRIPT), str(self.path), *([hold] if hold else [])],
                stdout=output,
                stderr=subprocess.STDOUT,
            )
        if hold is not None:
            self._wait_until_held(self.process)

    def _wait_until_held(self, process: subprocess.Popen[bytes]) -> None:
        deadline = time.monotonic() + 180
        while not (self.path / "held-0").exists():
            assert process.poll() is None, "the run ended before the write it was to stop at"
            assert time.monotonic() < deadline, "the run never reached the write"
            time.sleep(0.05)

    def release(self) -> None:
        (self.path / "go-0").touch()

    def finish(self) -> dict[str, Any]:
        assert self.process is not None
        self.process.wait(timeout=240)
        return json.loads((self.path / "outcome.json").read_text(encoding="utf-8"))

    def run(self) -> dict[str, Any]:
        self.start()
        return self.finish()

    def stop(self) -> None:
        if self.process is not None and self.process.poll() is None:
            self.process.kill()
            self.process.wait()


@dataclass
class Warehouse:
    first: Checkout
    second: Checkout
    config: dict[str, Any]

    def values(self, table: str, column: str) -> list[str]:
        with create_adapter(parse_warehouse_config(self.config)) as adapter:
            return sorted(adapter.read_table(table)[column].to_list())


@pytest.fixture
def warehouse(tmp_path: Path) -> Iterator[Warehouse]:
    schema = f"stel_overlap_{uuid.uuid4().hex[:8]}"
    config = {
        "type": "duckdb",
        "path": os.environ.get("STEL_MOTHERDUCK_DATABASE", "md:"),
        "token": "{{ env_var('MOTHERDUCK_TOKEN') }}",
        "schema": schema,
    }
    checkouts = []
    for name in ("first", "second"):
        (tmp_path / name).mkdir()
        project = word_tokens_project(tmp_path / name)
        profile = {"docs": {"target": "dev", "outputs": {"dev": {"warehouse": config}}}}
        (project / "profiles.yml").write_text(json.dumps(profile), encoding="utf-8")
        write_doc(project, "x.json", "before")
        checkouts.append(Checkout(project))
    try:
        assert checkouts[0].run()["errors"] == []
        yield Warehouse(checkouts[0], checkouts[1], config)
    finally:
        for checkout in checkouts:
            checkout.stop()
        with create_adapter(parse_warehouse_config(config)) as adapter:
            adapter.execute(f"DROP SCHEMA IF EXISTS {adapter.schema_ref} CASCADE")


@live
def test_an_overlap_can_leave_old_rows_that_later_runs_skip(warehouse: Warehouse) -> None:
    """The reason to serialize writers: this one does not repair itself.

    The first run publishes the child from text it read earlier, after the second
    run published newer rows. The second run then records the child as caught up
    with the newer parent, so every later run finds the parent unchanged and
    skips the child. A writer claim on MotherDuck would make this test fail: the
    second run would be refused, and the test should then say that.
    """
    write_doc(warehouse.first.path, "x.json", "old")
    write_doc(warehouse.second.path, "x.json", "new")

    warehouse.first.start(hold=PUBLISH_CHILD)
    warehouse.second.start(hold=MARK_CHILD_SYNCED)
    warehouse.first.release()
    assert warehouse.first.finish()["errors"] == []
    warehouse.second.release()
    assert warehouse.second.finish()["errors"] == []

    later = warehouse.second.run()
    assert later["errors"] == []
    assert later["models"]["word_tokens"] == "unchanged"
    assert warehouse.values("documents", "body") == ["new"]
    assert warehouse.values("word_tokens", "word") == ["old"]

    # The repair the reference gives.
    repair = ["run", "--select", "word_tokens", "--full-refresh"]
    repaired = CliRunner().invoke(cli, ["--project-dir", str(warehouse.second.path), *repair])
    assert repaired.exit_code == 0
    assert warehouse.values("word_tokens", "word") == ["new"]


@live
def test_an_older_run_that_publishes_last_is_repaired_by_the_next_run(
    warehouse: Warehouse,
) -> None:
    write_doc(warehouse.first.path, "x.json", "old")
    write_doc(warehouse.second.path, "x.json", "new")

    warehouse.first.start(hold=PUBLISH_PARENT)
    assert warehouse.second.run()["errors"] == []
    warehouse.first.release()
    assert warehouse.first.finish()["errors"] == []
    assert warehouse.values("documents", "body") == ["old"]

    assert warehouse.second.run()["errors"] == []
    assert warehouse.values("documents", "body") == ["new"]
    assert warehouse.values("word_tokens", "word") == ["new"]


def test_a_held_run_stops_before_the_write_and_then_finishes(tmp_path: Path) -> None:
    """The live tests never run in CI, so the harness they rest on is run here."""
    project = word_tokens_project(tmp_path)
    write_doc(project, "x.json", "one two")
    checkout = Checkout(project)
    try:
        checkout.start(hold=MARK_CHILD_SYNCED)
        writes = (project / "writes.log").read_text(encoding="utf-8").splitlines()
        assert writes[-1] == MARK_CHILD_SYNCED
        assert {PUBLISH_PARENT, PUBLISH_CHILD} <= set(writes)
        assert not (project / "outcome.json").exists()
        checkout.release()
        assert checkout.finish()["errors"] == []
    finally:
        checkout.stop()
