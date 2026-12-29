"""`stel revoke`: what a person took back is deleted everywhere, or the command
says it is not (issue #1127, ADR-0103).

A real group project from the template, with three things added that a group
could add: a summary built from every share, a promoted golden set, and a
dashboard that reads the summary.
"""
from __future__ import annotations

import json
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path
from typing import Any

import duckdb
import pytest
import yaml
from click.testing import CliRunner, Result

from stel.adapters.errors import WarehouseBusyError
from stel.cli import cli
from stel.cli_services import revoke as revoke_service
from stel.orphans import find_orphans
from stel.sharing import intake, redaction
from stel.sharing.landing import LANDING_RELATION
from stel.sharing.revocations import REVOCATION_RELATION
from tests.support_credentials import everything_printed
from tests.support_group_template import RETRIES, ROLLOUTS, World, offered_hash
from tests.support_share import START, install_clock

pytestmark = pytest.mark.e2e

# In the share's text and nowhere else.
SECRET_WORDS = ("Marisol", "Retry budgets", "exhaust the connection pool")

DIGEST = '''
import json
import polars as pl

def run(deps, ctx):
    rows = deps["document_registry"].sort("source_key")
    return pl.DataFrame(
        {
            "digest_id": ["weekly-digest-of-every-share"],
            "text": [" / ".join(rows["text"].to_list())],
            "document_ids": [rows["document_id"].to_list()],
            "cited": [json.dumps({"shares": rows["source_key"].to_list()})],
        },
        schema_overrides={"document_ids": pl.List(pl.String)},
    )
'''


class Group(World):
    def configure(self) -> None:
        (self.group / "transforms" / "digest.py").write_text(DIGEST, encoding="utf-8")
        self.write_digest()
        project = self.group / "stel_project.yml"
        project.write_text(
            project.read_text(encoding="utf-8")
            + "downstream:\n  - name: digest_page\n    type: dashboard\n"
            "    depends_on: [ref('digest')]\n",
            encoding="utf-8",
        )

    def write_digest(self, *, tests: list[Any] | None = None) -> None:
        model = {
            "name": "digest",
            "depends_on": ["ref('document_registry')"],
            "transform": {"type": "python", "module": "transforms.digest"},
            "materialization": "full",
            "tests": tests or [],
        }
        (self.group / "models" / "digest.yml").write_text(
            yaml.safe_dump({"version": 2, "models": [model]}), encoding="utf-8"
        )

    def revoke(self) -> tuple[int, dict[str, Any], Result]:
        result = CliRunner().invoke(
            cli, ["--project-dir", str(self.group), "revoke", "--target", "local", "--json"]
        )
        return result.exit_code, json.loads(result.stdout), result

    def tables(self) -> dict[str, str]:
        """Every table the warehouse has, as text."""
        with duckdb.connect(str(self.group / "target" / "group.duckdb")) as connection:
            names = connection.execute(
                "SELECT table_schema || '.' || table_name FROM information_schema.tables"
            ).fetchall()
            return {
                name: str(connection.execute(f"SELECT * FROM {name}").fetchall())
                for (name,) in names
            }

    def due(self) -> int:
        return len(
            self.rows(f"SELECT 1 FROM ours.{REVOCATION_RELATION} WHERE completed_at IS NULL")
        )

    def execute(self, sql: str) -> None:
        with duckdb.connect(str(self.group / "target" / "group.duckdb")) as connection:
            connection.execute(sql)

    def note_id(self, title: str) -> str:
        return self.rows(f"SELECT share_id FROM ours.stel_shares WHERE title = '{title}'")[0][0]


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, blank_pipeline: str) -> Group:
    monkeypatch.setattr(redaction, "SPACY_MODEL", blank_pipeline)
    clock = install_clock(monkeypatch)
    clock.now = START
    world = Group(tmp_path, clock)
    world.configure()
    world.share("retries", RETRIES)
    world.share("rollouts", ROLLOUTS)
    world.build()
    return world


def _assert_gone(world: Group) -> None:
    tables = world.tables()
    assert not [name for name, text in tables.items() if any(w in text for w in SECRET_WORDS)]
    assert world.titles("payments limit") == []
    # The other person's share is untouched, in the tables, the summary and the index.
    assert world.landed() == ["Rollout order"]
    assert "canary region" in tables["ours.digest"]
    assert world.titles("canary region") == ["Rollout order"]


def test_a_revoke_deletes_every_copy_and_a_second_one_has_nothing_to_do(world: Group) -> None:
    share_id = world.note_id("Retry budgets")
    [(context_id,)] = world.rows(
        "SELECT context_id FROM ours.document_chunks WHERE text LIKE '%Marisol%'"
    )
    # Work that rests on it, which a revoke does not undo.
    golden = world.group / "golden.yml"
    query = {
        "query_id": "q-retries", "query_text": "how many Marisol retries",
        "relevant_ids": [context_id], "promoted_by": "ben", "promoted_at": "2026-12-01",
        "evidence": {"sessions": ["another-session"]},
    }
    golden.write_text(
        yaml.safe_dump({"version": 1, "id_space": "context_id", "queries": [query]}),
        encoding="utf-8",
    )
    options = {"path": "golden.yml", "search_model": "shares_search"}
    model = {
        "name": "golden_queries",
        "depends_on": ["ref('document_chunks')"],
        "transform": {
            "type": "python", "module": "stel.promotion.golden_set", "options": options,
        },
        "materialization": "full",
    }
    (world.group / "models" / "golden.yml").write_text(
        yaml.safe_dump({"version": 2, "models": [model]}), encoding="utf-8"
    )
    # It says it used the revoked share.
    other = world.note_id("Rollout order")
    world.execute(
        f"UPDATE ours.stel_shares SET source_context_ids = ['{context_id}'] "
        f"WHERE share_id = '{other}'"
    )

    world.withdraw("retries")
    # Still found until the revoke, which the docs say.
    assert world.titles("payments limit") == ["Retry budgets"]
    code, payload, result = world.revoke()

    assert code == 0, everything_printed(result)
    _assert_gone(world)
    assert payload["metadata"]["schema_version"] == 1
    assert (payload["metadata"]["outcome"], payload["metadata"]["error"]) == ("success", None)
    [revocation] = payload["revocations"]
    assert (revocation["share_id"], revocation["status"]) == (share_id, "finished")
    assert revocation["left"] == {}
    assert set(revocation["found"]) == {
        "raw_shares", "document_registry", "passages", "document_chunks", "chunk_embeddings",
        "digest",
    }
    assert revocation["review"] == [
        {"type": "citing_share", "name": other, "query_id": None},
        {"type": "golden_query", "name": "golden_queries", "query_id": "q-retries"},
    ]
    [downstream] = payload["downstream"]
    assert (downstream["name"], downstream["ready"]) == ("digest_page", True)
    assert set(downstream["inputs"]) == {"digest"}

    # One notice, for the person, on this machine.
    [notice] = (world.group / ".stel" / "revocations").glob("*.txt")
    told = notice.read_text(encoding="utf-8")
    for line in ("Finished:", "digest_page", "q-retries", "stel cannot reach:", "time travel"):
        assert line in told
    # None of it repeats what was taken back.
    for text in (everything_printed(result), told):
        assert not [words for words in (*SECRET_WORDS, "retries.md") if words in text]
    assert "ana" not in json.dumps(payload["revocations"])

    # Case 21 of the integration contract: again, and there is nothing to refresh.
    code, payload, _ = world.revoke()
    assert code == 0
    assert payload["revocations"] == [] and payload["downstream"] == []


def test_it_builds_nothing_when_nothing_was_taken_back(
    world: Group, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("built with nothing due")

    monkeypatch.setattr(revoke_service, "build_project", fail)
    before = world.tables()
    code, payload, _ = world.revoke()
    assert (code, payload["metadata"]["counts"]["due"]) == (0, 0)
    assert world.tables() == before


def _crash(*_args: Any, **_kwargs: Any) -> Any:
    raise OSError("Marisol found that the disk is full")


@pytest.mark.parametrize(
    "where", ["build_project", "_look_for_what_is_left", "_write_notices"]
)
def test_an_interrupted_revoke_is_reported_and_finished_by_the_next(
    world: Group, monkeypatch: pytest.MonkeyPatch, where: str
) -> None:
    world.withdraw("retries")
    with monkeypatch.context() as patch:
        patch.setattr(revoke_service, where, _crash)
        code, payload, _ = world.revoke()
    assert code == 1
    assert payload["metadata"]["outcome"] == "failed"
    assert [item["status"] for item in payload["revocations"]] == ["unfinished"]
    assert world.due() == 1

    code, payload, result = world.revoke()
    assert code == 0, everything_printed(result)
    assert [item["status"] for item in payload["revocations"]] == ["finished"]
    # What the first run had traced is kept, though its rows may be gone.
    assert "document_chunks" in payload["revocations"][0]["found"]
    _assert_gone(world)


def test_an_intake_stopped_before_the_row_is_removed_loses_nothing(
    world: Group, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The tombstone comes first, so `stel revoke` can remove the row."""
    world.clock.now += timedelta(hours=1)
    file = world.root / "withdrawal.json"
    world.stel(
        "share", "withdraw", str(world.mine / "notes" / "retries.md"),
        "--output", str(file), project=world.mine,
    )
    args = ("intake", str(file), "--from", "ana", "--target", "local")
    accept = offered_hash(world.stel(*args, project=world.group).output)
    with monkeypatch.context() as patch:
        patch.setattr(intake, "remove", _crash)
        stopped = CliRunner().invoke(
            cli, ["--project-dir", str(world.group), *args, "--accept", accept]
        )
    assert stopped.exit_code == 1
    assert "Marisol" not in everything_printed(stopped)
    assert world.landed() == ["Retry budgets", "Rollout order"]
    assert world.due() == 1

    code, _, result = world.revoke()
    assert code == 0, everything_printed(result)
    _assert_gone(world)


def test_a_failed_build_is_never_a_finished_revoke(world: Group) -> None:
    world.withdraw("retries")
    world.write_digest(tests=[{"accepted_values": {"column": "digest_id", "values": ["other"]}}])
    code, payload, _ = world.revoke()
    assert code == 1
    assert payload["metadata"]["outcome"] == "failed"
    assert payload["revocations"][0]["status"] == "unfinished"
    [notice] = (world.group / ".stel" / "revocations").glob("*.txt")
    assert "NOT FINISHED" in notice.read_text(encoding="utf-8")
    assert world.due() == 1

    world.write_digest()
    assert world.revoke()[0] == 0
    assert "Finished:" in notice.read_text(encoding="utf-8")
    _assert_gone(world)


def test_a_withdrawal_follows_the_source_path_that_the_target_sets(world: Group) -> None:
    """A build in between removes the rows, so the ids must be recorded by then."""
    source = world.group / "sources" / "shares.yml"
    text = source.read_text(encoding="utf-8")
    source.write_text(text.replace("warehouse://stel_shares", "warehouse://other"), "utf-8")
    profiles = world.group / "profiles.yml"
    content = yaml.safe_load(profiles.read_text(encoding="utf-8"))
    [profile] = [value for value in content.values() if isinstance(value, dict)]
    profile["outputs"]["local"]["source_paths"] = {"shares": "warehouse://stel_shares"}
    profiles.write_text(yaml.safe_dump(content), encoding="utf-8")

    world.withdraw("retries")
    world.build()

    [(found,)] = world.rows(f"SELECT rows_found FROM ours.{REVOCATION_RELATION}")
    assert "document_chunks" in json.loads(found)
    assert world.revoke()[0] == 0
    _assert_gone(world)


def test_a_warehouse_held_by_another_process_is_busy(
    world: Group, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An orchestrator may retry this one, and only this one."""
    world.withdraw("retries")

    def held(*_args: Any, **_kwargs: Any) -> Any:
        raise WarehouseBusyError("held", code="duckdb_file_locked", action="wait")

    monkeypatch.setattr(revoke_service, "writing", held)
    code, payload, _ = world.revoke()
    assert (code, payload["metadata"]["outcome"]) == (1, "busy")
    assert payload["metadata"]["error"]["retryable"] is True
    assert world.due() == 1


def test_the_records_of_shares_are_not_offered_for_cleanup(world: Group) -> None:
    world.withdraw("retries")
    report = find_orphans(world.group, target=None, profiles_dir=None)
    listed = {table.name for table in report.tables}
    assert listed.isdisjoint({LANDING_RELATION, REVOCATION_RELATION})


def _leave_a_failure_table(world: Group, context_id: str) -> str:
    table = "stel_test_failures__document_chunks__old"
    world.execute(f"CREATE TABLE ours.{table} AS SELECT '{context_id}' AS context_id")
    return table


def _leave_a_listed_id(world: Group, context_id: str) -> str:
    """A summary that keeps its old text and names what it used."""
    document_id = world.rows(
        f"SELECT document_id FROM ours.document_chunks WHERE context_id = '{context_id}'"
    )[0][0]
    (world.group / "transforms" / "digest.py").write_text(
        "import json\nimport polars as pl\n\ndef run(deps, ctx):\n"
        f"    return pl.DataFrame({{'cited': [json.dumps({{'from': ['{document_id}']}})]}})\n",
        encoding="utf-8",
    )
    return "digest"


@pytest.mark.parametrize("leave", [_leave_a_failure_table, _leave_a_listed_id])
def test_a_copy_that_the_build_leaves_is_found_and_reported(
    world: Group, leave: Callable[[Group, str], str]
) -> None:
    [(context_id,)] = world.rows(
        "SELECT context_id FROM ours.document_chunks WHERE text LIKE '%Marisol%'"
    )
    world.withdraw("retries")
    relation = leave(world, context_id)

    code, payload, _ = world.revoke()

    assert code == 1
    error = payload["metadata"]["error"]
    assert (error["code"], error["retryable"]) == ("revocation_incomplete", False)
    assert relation in error["message"]
    assert payload["revocations"][0]["left"] == {relation: 1}
    assert world.due() == 1

    if relation == "digest":
        (world.group / "transforms" / "digest.py").write_text(DIGEST, encoding="utf-8")
    else:
        world.execute(f"DROP TABLE ours.{relation}")
    assert world.revoke()[0] == 0
    _assert_gone(world)


def test_an_entry_left_in_the_index_is_found(
    world: Group, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The build is made to clean the tables and skip the index."""
    world.withdraw("retries")

    def only_tables(*args: Any, **kwargs: Any) -> Any:
        kwargs["select"] = kwargs["select"].replace("shares_search", "")
        return build(*args, **kwargs)

    build = revoke_service.build_project
    with monkeypatch.context() as patch:
        patch.setattr(revoke_service, "build_project", only_tables)
        code, payload, _ = world.revoke()
    assert code == 1
    assert payload["revocations"][0]["left"] == {"shares_search": 1}
    assert world.revoke()[0] == 0
    _assert_gone(world)


def test_every_collection_of_a_lancedb_index_is_searched(
    world: Group, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The template keeps its index in the DuckDB file. This one is a store apart."""
    profiles = world.group / "profiles.yml"
    text = profiles.read_text(encoding="utf-8")
    old = "type: duckdb\n            path: ./target/group.duckdb"
    assert old in text
    text = text.replace(old, "type: lancedb\n            path: ./target/lance")
    profiles.write_text(text, encoding="utf-8")
    # Nothing looks in a store the profile no longer names, which the docs say.
    world.execute("DROP TABLE main.ours__local__group_shares")
    world.build()
    assert world.titles("payments limit") == ["Retry budgets"]
    test_an_entry_left_in_the_index_is_found(world, monkeypatch)


def test_a_row_whose_owner_does_not_match_is_left_alone(world: Group) -> None:
    """A tombstone that was edited to point at another person's share."""
    world.withdraw("retries")
    victim = world.note_id("Rollout order")
    world.execute(f"UPDATE ours.{REVOCATION_RELATION} SET share_id = '{victim}'")

    code, payload, _ = world.revoke()

    assert code == 1
    assert payload["metadata"]["error"]["code"] == "revocation_unverified"
    assert payload["revocations"][0]["status"] == "unverified"
    assert world.landed() == ["Rollout order"]
    assert world.titles("canary region") == ["Rollout order"]


def test_a_landed_row_of_another_owner_is_left_alone(world: Group) -> None:
    """The tombstone is right, and the row under its id says it is someone else's."""
    share_id = world.note_id("Retry budgets")
    world.execute(f"CREATE TABLE ours.kept AS SELECT * FROM ours.{LANDING_RELATION}")
    world.withdraw("retries")
    world.execute(
        f"INSERT INTO ours.{LANDING_RELATION} SELECT * REPLACE ('ben' AS owner_subject) "
        f"FROM ours.kept WHERE share_id = '{share_id}'"
    )

    code, payload, _ = world.revoke()

    assert (code, payload["metadata"]["error"]["code"]) == (1, "revocation_unverified")
    assert world.landed() == ["Retry budgets", "Rollout order"]


def test_it_needs_a_target_and_a_group_project(world: Group) -> None:
    for project, words in ((world.group, "explicit --target"), (world.mine, "personal project")):
        result = CliRunner().invoke(cli, ["--project-dir", str(project), "revoke", "--json"])
        assert result.exit_code != 0
        payload = json.loads(result.stdout)
        assert payload["metadata"]["outcome"] == "config_error"
        assert words in result.stderr
