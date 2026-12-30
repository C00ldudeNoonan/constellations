"""What a person took back is in no answer from the moment the withdrawal is
accepted, before any `stel revoke` (issue #1127, ADR-0106).

A real group project from the template, asked through every path that returns the
text of a share. It gains what a group could add: entity links and edges, a public
index of the notes, that index split into a search group, and an index over a
digest of every note, which names the notes and is built from all of them.
"""
from __future__ import annotations

import json
import os
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any, cast

import duckdb
import pyarrow as pa
import pytest
import yaml
from click.testing import CliRunner

from stel.adapters import create_adapter, parse_warehouse_config
from stel.adapters.base import OPERATOR_IDENTITY
from stel.adapters.bigquery import BigQueryAdapter
from stel.cli import cli
from stel.mcp_server.authorization import (
    ClaimAuthorizationProvider,
    Principal,
    StaticPrincipalResolver,
)
from stel.mcp_server.contracts import (
    GetContextLineageRequest,
    GetDocumentRequest,
    GetEntityNeighborsRequest,
    LineageReferenceType,
    ListContextModelsRequest,
    SearchContextRequest,
    SearchContextResponse,
)
from stel.mcp_server.repository import WarehouseContextRepository
from stel.mcp_server.service import ContextService
from stel.retrieval import RetrievalPredicate, RetrievalPredicateOperator
from stel.search import (
    SearchMode,
    SearchRequest,
    SearchSession,
    _search_group,
    _visible_rows,
    compiled_group_members,
    search,
)
from stel.sharing import hidden, redaction
from stel.sharing.hidden import MAX_AGE_SECONDS, UNREADABLE, Withdrawn
from stel.sharing.revocations import REVOCATION_RELATION
from stel.timing import PhaseTimings
from tests.support_credentials import everything_printed
from tests.support_group_context import FakeGroupContext, personal_service
from tests.support_group_template import RETRIES, ROLLOUTS, World
from tests.support_retrieval import materialize_upstream, sample_rows, write_project
from tests.support_share import START, install_clock

pytestmark = pytest.mark.e2e

SECRET = "Marisol"
KEPT = "canary region"

TRANSFORMS = {
    # One edition of a digest, under an id that changes with its text.
    "digest": '''
import hashlib
import polars as pl

EDITION = "first"

def run(deps, ctx):
    rows = deps["document_registry"].sort("source_key")
    text = f"{EDITION} edition: " + " / ".join(rows["text"].to_list())
    return pl.DataFrame(
        {
            "document_id": [hashlib.sha256(text.encode()).hexdigest()[:32]],
            "text": [text],
            "note_ids": [rows["document_id"].to_list()],
        },
        schema_overrides={"note_ids": pl.List(pl.String)},
    )
''',
    # Built from the digest alone. Nothing in the index over it names a note or the
    # digest, and its ids stay when the same edition is made again.
    "digest_parts": '''
import polars as pl

def run(deps, ctx):
    edition = "digest-of-the-notes-" + pl.col("text").str.split(" ").list.first()
    return deps["digest"].select(
        (edition + "-1").alias("chunk_id"), edition.alias("document_id"),
        pl.col("document_id").alias("digest_id"), "text",
    )
''',
    "open_notes": '''
import polars as pl

def run(deps, ctx):
    return deps["document_chunks"].select(
        "chunk_id", "document_id", "text", pl.lit(2026, dtype=pl.Int64).alias("year")
    )
''',
    "links": '''
from stel.agent_context import empty_agent_context_frame, project_entity_link
import polars as pl

def run(deps, ctx):
    rows = [
        project_entity_link(
            context_id=row["context_id"], entity_namespace="service", entity_name="payments",
            canonical_id="payments", relationship_type="mentions", link_method="test",
            recorded_from=row["recorded_from"],
        )
        for row in deps["document_chunks"].iter_rows(named=True)
    ]
    return pl.DataFrame(rows, schema=empty_agent_context_frame("context_entity_links").schema)
''',
    "edges": '''
from stel.agent_context import empty_agent_context_frame, project_context_entity_edge
import polars as pl

def run(deps, ctx):
    rows = [
        project_context_entity_edge(
            context_id=row["context_id"], relation_id="uses:" + row["chunk_id"],
            relation_type="uses", directed=True,
            subject_namespace="service", subject_name="payments",
            subject_canonical_id="payments",
            object_namespace="topic", object_name=row["title"],
            object_canonical_id=row["title"],
            recorded_from=row["recorded_from"],
        )
        for row in deps["document_chunks"].iter_rows(named=True)
    ]
    return pl.DataFrame(rows, schema=empty_agent_context_frame("context_entity_edges").schema)
''',
}


def _table(name: str, *upstream: str, grain: str | None = None) -> dict[str, Any]:
    model: dict[str, Any] = {
        "name": name,
        "depends_on": [f"ref('{item}')" for item in upstream],
        "transform": {"type": "python", "module": f"transforms.{name}"},
        "materialization": "full",
    }
    if grain is not None:
        model["agent_context"] = {"contract": "agent_context/v1", "grain": grain}
    return model


def _index(name: str, upstream: str, **search: Any) -> dict[str, Any]:
    return {
        "name": name,
        "depends_on": [f"ref('{upstream}')"],
        "materialization": "incremental",
        "search": {
            "access": "public", "store": "local", "collection": name,
            "id_field": "chunk_id", "chunk_id_field": "chunk_id",
            "document_id_field": "document_id",
            "text_fields": ["text"], "return_text_fields": ["text"],
            "full_text": {"fields": ["text"]},
            "query": {"modes": ["text"], "consistency": "strong"},
            **search,
        },
    }


MODELS = [
    _table("digest", "document_registry"),
    _table("digest_parts", "digest"),
    _table("open_notes", "document_chunks"),
    _table("links", "document_chunks", grain="context_entity_links"),
    _table("edges", "document_chunks", grain="context_entity_edges"),
    _index("digest_search", "digest_parts"),
    _index("open_search", "open_notes"),
    *(
        _index(
            f"notes_{name}", "open_notes",
            attributes=[
                {"name": "year", "data_type": "integer", "nullable": True, "filter_role": "user"}
            ],
            partition={"field": "year", "type": "integer", **bounds},
        )
        for name, bounds in (("dated", {}), ("undated", {"nulls": True}))
    ),
]


class Group(World):
    # Set where the tables are in BigQuery.
    warehouse: dict[str, Any] | None = None

    def rows(self, sql: str) -> list[tuple[Any, ...]]:
        if self.warehouse is None:
            return super().rows(sql)
        with create_adapter(parse_warehouse_config(self.warehouse)) as adapter:
            return adapter.query_df(self._there(sql)).rows()

    def _there(self, sql: str) -> str:
        assert self.warehouse is not None
        return sql.replace("ours.", f"{self.warehouse['dataset']}.")

    def configure(self) -> None:
        for name, source in TRANSFORMS.items():
            (self.group / "transforms" / f"{name}.py").write_text(source, encoding="utf-8")
        (self.group / "models" / "more.yml").write_text(
            yaml.safe_dump({"version": 2, "models": MODELS}), encoding="utf-8"
        )
        project = self.group / "stel_project.yml"
        project.write_text(
            project.read_text(encoding="utf-8")
            + "search_groups:\n  - name: notes\n    members: [notes_dated, notes_undated]\n",
            encoding="utf-8",
        )
        profiles = self.group / "profiles.yml"
        text = profiles.read_text(encoding="utf-8")
        assert "        default: local\n" in text
        profiles.write_text(
            text.replace(
                "        default: local\n",
                "        default: local\n        allow_public_indexes: true\n",
            ),
            encoding="utf-8",
        )

    def execute(self, sql: str) -> None:
        if self.warehouse is not None:
            with create_adapter(parse_warehouse_config(self.warehouse)) as adapter:
                adapter.execute(self._there(sql))
            return
        with duckdb.connect(str(self.group / "target" / "group.duckdb")) as connection:
            connection.execute(sql)

    def chunk(self, words: str) -> dict[str, str]:
        columns = ("document_id", "document_version_id", "context_id", "chunk_id")
        [row] = self.rows(
            f"SELECT {', '.join(columns)} FROM ours.document_chunks WHERE text LIKE '%{words}%'"
        )
        return dict(zip(columns, row, strict=True))

    @contextmanager
    def server(self) -> Iterator[ContextService]:
        service = ContextService.from_project(
            self.group,
            principal_resolver=StaticPrincipalResolver(
                Principal(subject_id="ben", access_groups=("team",))
            ),
            authorization=ClaimAuthorizationProvider(),
        )
        try:
            yield service
        finally:
            service.close()

    def cli_search(self, model: str, query: str, limit: int = 10) -> list[dict[str, Any]]:
        return json.loads(
            self.stel(
                "search", "--model", model, "--query", query, "--mode", "text",
                "--limit", str(limit), "--output", "json", project=self.group,
            ).output
        )


class Seconds:
    """The clock the list's age is measured on."""

    now = 0.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def seconds(monkeypatch: pytest.MonkeyPatch) -> Seconds:
    clock = Seconds()
    monkeypatch.setattr(hidden, "monotonic", clock)
    return clock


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


class _AskGroup(FakeGroupContext):
    """The group's own service, where a personal server has an HTTP client."""

    def __init__(self, service: ContextService) -> None:
        super().__init__("shares_search")
        self._service = service

    def search_context(
        self, request: SearchContextRequest, *, within_seconds: float
    ) -> SearchContextResponse:
        return self._service.search_context(request)


def _answers(
    world: Group, service: ContextService, words: str, ids: dict[str, str]
) -> dict[str, str]:
    """What each read path of the server says about one note, as JSON."""
    model = "shares_search"
    found: dict[str, Any] = {
        f"search {mode}": service.search_context(
            SearchContextRequest(model=model, query=words, mode=mode, detail="full")
        )
        for mode in ("text", "vector", "hybrid")
    }
    found["merged search"] = personal_service(_AskGroup(service)).search_context(
        SearchContextRequest(model="context_search", query=words, group_model=model)
    )
    found["document"] = service.get_document(
        GetDocumentRequest(
            model=model,
            document_id=ids["document_id"],
            document_version_id=ids["document_version_id"],
        )
    )
    for kind, key in (
        (LineageReferenceType.DOCUMENT, "document_id"),
        (LineageReferenceType.DOCUMENT_VERSION, "document_version_id"),
        (LineageReferenceType.CONTEXT, "context_id"),
        (LineageReferenceType.CHUNK, "chunk_id"),
    ):
        found[f"lineage {key}"] = service.get_context_lineage(
            GetContextLineageRequest(model=model, reference_type=kind, reference_id=ids[key])
        )
    [(entity,)] = world.rows("SELECT DISTINCT entity_id FROM ours.links")
    found["neighbors"] = service.get_entity_neighbors(
        GetEntityNeighborsRequest(model=model, entity_id=entity)
    )
    return {name: answer.model_dump_json() for name, answer in found.items()}


def _naming(answers: dict[str, str], ids: dict[str, str]) -> set[str]:
    return {name for name, text in answers.items() if ids["document_id"] in text}


def _group_search(world: Group, query: str, limit: int = 10) -> list[str]:
    session = SearchSession(world.group, target=None, profiles_dir=None)
    try:
        [group] = session.resolve(None).project_config.search_groups
        outcome = _search_group(
            session,
            SearchRequest(model="notes", query=query, mode=SearchMode.TEXT, limit=limit),
            compiled_group_members(session, group),
            max_fanout=4,
            policy_filters=(),
            timings=PhaseTimings(),
        )
    finally:
        session.close()
    return [str(result.text["text"]) for result in outcome.results]


def test_no_read_path_returns_what_was_taken_back(world: Group) -> None:
    taken, kept = world.chunk(SECRET), world.chunk(KEPT)
    with world.server() as service:
        before = _answers(world, service, SECRET, taken)
    # Each path really does return this note, or leaving it out would prove nothing.
    assert _naming(before, taken) == set(before)
    assert SECRET in world.cli_search("open_search", SECRET)[0]["text"]["text"]
    assert SECRET in world.cli_search("digest_search", "edition")[0]["text"]["text"]
    assert SECRET in _group_search(world, SECRET)[0]
    [(digest,)] = world.rows("SELECT document_id FROM ours.digest_parts")

    world.withdraw("retries")

    with world.server() as service:
        after = _answers(world, service, SECRET, taken)
        others = _answers(world, service, KEPT, kept)
        unknown = service.get_document(
            GetDocumentRequest(
                model="shares_search", document_id="0" * 32, document_version_id="0" * 32
            )
        )
        listed = service.list_context_models(ListContextModelsRequest())
    for text in after.values():
        assert not [secret for secret in (SECRET, "Retry budgets", *taken.values())
                    if secret in text]
    # It is refused in the words used for a document that never was.
    assert after["document"] == unknown.model_dump_json()
    # A neighbor of the same entity that somebody else shared is still there.
    assert "Rollout order" in after["neighbors"]
    assert _naming(others, kept) == set(others)
    assert listed.error is None and "shares_search" in {m.name for m in listed.models}

    assert world.cli_search("open_search", SECRET) == []
    assert _group_search(world, SECRET) == []
    [kept_hit] = world.cli_search("open_search", KEPT)
    assert (kept_hit["rank"], kept_hit["contributing_ranks"]) == (1, {"text:text": 1})
    assert len(_group_search(world, KEPT)) == 1

    # The digest was built from both notes. Nothing in the index over it names one,
    # and it is left out whole.
    assert world.cli_search("digest_search", "edition") == []
    session = SearchSession(world.group, target=None, profiles_dir=None)
    try:
        repository = WarehouseContextRepository(session)
        for relation in ("digest", "digest_parts"):
            assert repository.read_rows(
                relation, identity=OPERATOR_IDENTITY, predicates=(), max_rows=1
            ) == ()
        # A row that is left out does not count towards the limit either: the limit's
        # error would say that it is there.
        assert len(
            repository.read_rows(
                "document_chunks", identity=OPERATOR_IDENTITY, predicates=(), max_rows=1
            )
        ) == 1
    finally:
        session.close()

    # When the revoke has ended the digest is found again, made without the note.
    revoked = world.stel("revoke", "--target", "local", project=world.group)
    assert SECRET not in everything_printed(revoked)
    [again] = world.cli_search("digest_search", "edition")
    assert KEPT in again["text"]["text"] and SECRET not in again["text"]["text"]
    assert again["document_id"] == digest


@pytest.mark.parametrize("store", ["duckdb", "lancedb"])
def test_a_hidden_hit_does_not_shorten_the_answer(world: Group, store: str) -> None:
    """The withdrawn note is the best hit, and only one is asked for."""
    if store == "lancedb":
        profiles = world.group / "profiles.yml"
        text = profiles.read_text(encoding="utf-8")
        old = "type: duckdb\n            path: ./target/group.duckdb"
        assert old in text
        new = "type: lancedb\n            path: ./target/lance"
        profiles.write_text(text.replace(old, new), encoding="utf-8")
        world.build()
    query = "Marisol Marisol attempts region"
    assert SECRET in world.cli_search("open_search", query, limit=1)[0]["text"]["text"]
    assert SECRET in _group_search(world, query, limit=1)[0]
    world.withdraw("retries")
    # Whether or not the page had room for both, no rank shows that one was dropped.
    for candidates in (1, 50):
        request = SearchRequest(
            model="open_search", query=query, mode=SearchMode.TEXT, limit=1,
            candidate_limit=candidates,
        )
        [only] = search(world.group, request).results
        assert KEPT in only.text["text"]
        assert (only.rank, dict(only.contributing_ranks)) == (1, {"text:text": 1})
    [grouped] = _group_search(world, query, limit=1)
    assert KEPT in grouped


def test_an_evaluation_no_longer_finds_it(world: Group) -> None:
    """`stel eval` searches as a reader does, and its report has no text."""
    golden = (
        "import polars as pl\n\ndef run(deps, ctx):\n"
        f"    row = deps['open_notes'].filter(pl.col('text').str.contains({SECRET!r}))\n"
        "    return pl.DataFrame({'query_id': ['q-1'], 'query_text': ['three attempts'],\n"
        "        'relevant_ids': ['[\"' + row['chunk_id'][0] + '\"]']})\n"
    )
    (world.group / "transforms" / "golden.py").write_text(golden, encoding="utf-8")
    path = world.group / "models" / "more.yml"
    content = yaml.safe_load(path.read_text(encoding="utf-8"))
    for model in content["models"]:
        if model["name"] == "open_search":
            model["retrieval_tests"] = [
                {"name": "held_out", "golden_set": "ref('golden')", "at": [1]}
            ]
    content["models"].append(_table("golden", "open_notes"))
    path.write_text(yaml.safe_dump(content), encoding="utf-8")
    world.stel("run", "--select", "golden", project=world.group)

    def recall() -> float:
        world.stel("eval", "--select", "open_search", project=world.group)
        report = (world.group / "target" / "retrieval_eval.json").read_text(encoding="utf-8")
        assert SECRET not in report
        [result] = json.loads(report)["results"]
        return result["aggregate"]["recall"]["1"]

    assert recall() == 1.0
    world.withdraw("retries")
    assert recall() == 0.0


def test_a_server_that_is_already_running_hides_it_within_the_stated_time(
    world: Group, seconds: Seconds
) -> None:
    taken = world.chunk(SECRET)
    with world.server() as service:
        assert _naming(_answers(world, service, SECRET, taken), taken)
        world.withdraw("retries")
        seconds.now += MAX_AGE_SECONDS
        assert _naming(_answers(world, service, SECRET, taken), taken) == set()
        # And it needs no restart to see that the revoke has ended.
        world.stel("revoke", "--target", "local", project=world.group)
        seconds.now += MAX_AGE_SECONDS
        assert _naming(_answers(world, service, SECRET, taken), taken) == set()
        kept = world.chunk(KEPT)
        assert _naming(_answers(world, service, KEPT, kept), kept)


@pytest.mark.parametrize(
    "damage",
    [
        "ALTER TABLE ours.{0} DROP COLUMN mixed_ids",
        "ALTER TABLE ours.{0} ALTER COLUMN traced_ids TYPE VARCHAR USING 'x'",
    ],
)
def test_nothing_is_served_when_the_tombstones_cannot_be_read(
    world: Group, seconds: Seconds, damage: str
) -> None:
    kept = world.chunk(KEPT)
    world.withdraw("retries")
    with world.server() as service:
        assert _naming(_answers(world, service, KEPT, kept), kept)
        world.execute(damage.format(REVOCATION_RELATION))
        seconds.now += MAX_AGE_SECONDS
        answers = _answers(world, service, KEPT, kept)
        assert _naming(answers, kept) == set()
        merged = json.loads(answers.pop("merged search"))
        assert UNREADABLE in json.dumps(merged["scopes"])
        for text in answers.values():
            error = json.loads(text)["error"]
            assert (error["code"], error["message"]) == ("capability_unavailable", UNREADABLE)
            assert error["retryable"] is True
    result = CliRunner().invoke(
        cli,
        ["--project-dir", str(world.group), "search", "--model", "open_search",
         "--query", KEPT, "--mode", "text"],
    )
    assert result.exit_code == 1
    assert UNREADABLE in result.output and KEPT not in result.output
    # Nor does a build publish what it could not check.
    failed = CliRunner().invoke(
        cli, ["--project-dir", str(world.group), "run", "--select", "digest"]
    )
    assert failed.exit_code == 1
    assert "record of withdrawn shares" in everything_printed(failed)


def test_a_partial_build_before_the_revoke_brings_nothing_back(world: Group) -> None:
    """It makes the digest again from a registry that still holds the note, under an
    id no tombstone had, and publishes it to an index that names no note."""
    world.withdraw("retries")
    transform = world.group / "transforms" / "digest.py"
    transform.write_text(
        transform.read_text(encoding="utf-8").replace('"first"', '"second"'), encoding="utf-8"
    )
    [(before,)] = world.rows("SELECT document_id FROM ours.digest")
    world.stel("run", "--select", "digest digest_parts digest_search", project=world.group)
    [(after, text)] = world.rows("SELECT document_id, text FROM ours.digest")
    assert after != before and SECRET in text and text.startswith("second")

    assert world.cli_search("digest_search", "edition") == []

    world.stel("revoke", "--target", "local", project=world.group)
    [again] = world.cli_search("digest_search", "edition")
    assert SECRET not in again["text"]["text"]


def test_a_revoke_that_ends_in_the_middle_of_a_read_brings_nothing_back(
    world: Group, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It finishes the tombstones once the old rows are gone. A read that had opened
    the old rows first would then find an empty list, and return them."""
    world.withdraw("retries")
    opened = 0
    real = SearchSession.warehouse

    @contextmanager
    def warehouse(self: SearchSession, *args: Any, **kwargs: Any) -> Iterator[Any]:
        nonlocal opened
        opened += 1
        with real(self, *args, **kwargs) as adapter:
            if opened == 2:
                adapter.execute(f"UPDATE ours.{REVOCATION_RELATION} SET completed_at = now()")
            yield adapter

    monkeypatch.setattr(SearchSession, "warehouse", warehouse)
    for index, limit in (("open_search", 10), ("notes", 10)):
        world.execute(f"UPDATE ours.{REVOCATION_RELATION} SET completed_at = NULL")
        opened = 0
        if index == "notes":
            assert _group_search(world, SECRET, limit) == []
        else:
            assert world.cli_search(index, SECRET, limit) == []
        assert opened >= 2
    world.execute(f"UPDATE ours.{REVOCATION_RELATION} SET completed_at = NULL")
    opened = 0
    session = SearchSession(world.group, target=None, profiles_dir=None)
    try:
        rows = WarehouseContextRepository(session).read_rows(
            "document_chunks", identity=OPERATOR_IDENTITY, predicates=(), max_rows=10
        )
    finally:
        session.close()
    assert len(rows) == 1 and SECRET not in str(rows)


def test_a_tombstone_edited_to_name_another_share_does_not_hide_it(world: Group) -> None:
    """`stel revoke` leaves that share alone, and so does a search."""
    [(victim,)] = world.rows("SELECT share_id FROM ours.stel_shares WHERE title = 'Rollout order'")
    world.withdraw("retries")
    world.execute(f"UPDATE ours.{REVOCATION_RELATION} SET share_id = '{victim}'")
    assert world.titles(KEPT) == ["Rollout order"]
    assert world.titles("payments limit") == []


_BQ_PROJECT = os.environ.get("STEL_BQ_TEST_PROJECT")


@pytest.fixture(params=["duckdb", "bigquery"])
def warehouse(request: pytest.FixtureRequest) -> Iterator[dict[str, Any] | None]:
    if request.param == "duckdb":
        yield None
        return
    if not _BQ_PROJECT:
        pytest.skip("set STEL_BQ_TEST_PROJECT to run BigQuery integration")
    config = {
        "type": "bigquery",
        "project": _BQ_PROJECT,
        "dataset": "stel_it_" + os.urandom(3).hex(),
    }
    yield config
    adapter = create_adapter(parse_warehouse_config(config))
    assert isinstance(adapter, BigQueryAdapter)
    adapter._reset_storage_for_test()


def test_integration_a_withdrawal_on_each_warehouse(
    warehouse: dict[str, Any] | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    blank_pipeline: str,
    seconds: Seconds,
) -> None:
    """All of it in one project, with a LanceDB index: the running server, a partial
    build, the revoke, and tombstones that cannot be read. On DuckDB it proves the
    sequence, and on BigQuery the reads and writes of the tombstones."""
    monkeypatch.setattr(redaction, "SPACY_MODEL", blank_pipeline)
    clock = install_clock(monkeypatch)
    clock.now = START
    world = Group(tmp_path, clock)
    world.configure()
    world.warehouse = warehouse
    profiles = world.group / "profiles.yml"
    content = yaml.safe_load(profiles.read_text(encoding="utf-8"))
    local = content["ours"]["outputs"]["local"]
    local["retrieval"]["stores"]["local"] = {"type": "lancedb", "path": "./target/lance"}
    if warehouse is not None:
        local["warehouse"] = warehouse
    profiles.write_text(yaml.safe_dump(content), encoding="utf-8")
    world.share("retries", RETRIES)
    world.share("rollouts", ROLLOUTS)
    world.build()
    taken, kept = world.chunk(SECRET), world.chunk(KEPT)

    with world.server() as service:
        before = _answers(world, service, SECRET, taken)
        assert _naming(before, taken) == set(before)
        world.withdraw("retries")
        seconds.now += MAX_AGE_SECONDS
        assert _naming(_answers(world, service, SECRET, taken), taken) == set()
        others = _answers(world, service, KEPT, kept)
        assert _naming(others, kept) == set(others)

        transform = world.group / "transforms" / "digest.py"
        transform.write_text(
            transform.read_text(encoding="utf-8").replace('"first"', '"second"'),
            encoding="utf-8",
        )
        world.stel("run", "--select", "digest digest_parts digest_search", project=world.group)
        assert world.cli_search("digest_search", "edition") == []

        world.stel("revoke", "--target", "local", project=world.group)
        [again] = world.cli_search("digest_search", "edition")
        assert KEPT in again["text"]["text"] and SECRET not in again["text"]["text"]

        world.execute(f"ALTER TABLE ours.{REVOCATION_RELATION} DROP COLUMN mixed_ids")
        seconds.now += MAX_AGE_SECONDS
        refused = service.search_context(
            SearchContextRequest(model="shares_search", query=KEPT, mode="text")
        )
    assert refused.error is not None and refused.error.message == UNREADABLE
    assert refused.results == ()


def test_a_project_that_takes_no_shares_never_asks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*_args: Any) -> None:
        raise AssertionError("read the tombstones of a project that has none")

    monkeypatch.setattr(hidden, "read_withdrawn", fail)
    monkeypatch.setattr(hidden, "read_revocations", fail)
    write_project(tmp_path)
    materialize_upstream(tmp_path, sample_rows())
    CliRunner().invoke(
        cli,
        ["--project-dir", str(tmp_path), "run", "--select", "context_search"],
        catch_exceptions=False,
    )
    timings = PhaseTimings()
    outcome = search(
        tmp_path,
        SearchRequest(model="context_search", vector=(1.0, 0.0), mode=SearchMode.VECTOR),
        timings=timings,
    )
    assert outcome.results
    assert "withdrawn" not in timings.snapshot()


# --- what one row says, and how old the list may be ---------------------------


@pytest.mark.parametrize(
    ("row", "hides"),
    [
        ({"document_id": "taken"}, True),
        ({"note_ids": ["kept", "taken"]}, True),
        # Extraction stores a list as its JSON text.
        ({"cited": '{"from": [["taken"]]}'}, True),
        ({"text": "it was taken", "n": 3, "note_ids": None}, False),
        ({"text": "[not json"}, False),
        # Somebody else's work, which says that it used the note.
        ({"document_id": "kept", "source_context_ids": ["taken"]}, False),
        ({"cited": '{"source_context_ids": ["taken"]}'}, False),
    ],
)
def test_a_row_is_hidden_when_it_holds_an_id_anywhere_but_as_a_source(
    row: dict[str, Any], hides: bool
) -> None:
    assert Withdrawn(frozenset({"taken"})).hides(row) is hides


def test_the_age_of_the_list_counts_from_before_it_was_read(
    monkeypatch: pytest.MonkeyPatch, seconds: Seconds
) -> None:
    """Or a slow read would add to the time in which the text is still found."""
    reads: list[float] = []

    def slow(_adapter: Any) -> Withdrawn:
        reads.append(seconds.now)
        seconds.now += 3
        return Withdrawn(frozenset({str(len(reads))}))

    monkeypatch.setattr(hidden, "read_withdrawn", slow)
    kept = hidden.WithdrawnList(lambda: nullcontext(cast(Any, None)))
    assert kept.current().ids == {"1"}
    seconds.now = MAX_AGE_SECONDS - 0.01
    assert kept.current().ids == {"1"}
    seconds.now = MAX_AGE_SECONDS
    assert kept.current().ids == {"2"}


# --- asking again for what a hidden hit took the place of --------------------


class Collection:
    """Rows in rank order, and every page asked for."""

    def __init__(self, rows: list[dict[str, Any]], limit: int, *, obeys: bool = True) -> None:
        self.rows, self.limit, self.obeys = rows, limit, obeys
        self.asked: list[tuple[RetrievalPredicate, ...]] = []

    def fetch(self, predicates: Any) -> pa.Table:
        self.asked.append(tuple(predicates))
        rows = [
            row for row in self.rows
            if not self.obeys or all(row[p.field] not in p.value for p in predicates)
        ]
        return pa.Table.from_pylist(rows[: self.limit])

    def visible(self, *ids: str, document_id_field: str | None = "document_id") -> list[str]:
        rows = _visible_rows(
            self.fetch,
            predicates=(),
            limit=self.limit,
            id_field="chunk_id",
            document_id_field=document_id_field,
            withdrawn=Withdrawn(frozenset(ids)),
        )
        return [row.record_id for row in rows]


def _rows(*names: str) -> list[dict[str, Any]]:
    return [{"chunk_id": name, "document_id": name[0]} for name in names]


def test_a_page_is_asked_for_again_without_the_documents_that_were_hidden() -> None:
    collection = Collection(_rows("a1", "a2", "a3", "b1", "c1", "b2", "d1"), 2)
    assert collection.visible("a", "c") == ["b1", "b2"]
    assert collection.asked == [
        (),
        (RetrievalPredicate("document_id", RetrievalPredicateOperator.NOT_IN, ("a",)),),
        (RetrievalPredicate("document_id", RetrievalPredicateOperator.NOT_IN, ("a", "c")),),
    ]


def test_a_record_whose_document_is_not_the_reason_is_left_out_by_its_own_id() -> None:
    collection = Collection(_rows("a1", "a2", "a3"), 1)
    assert collection.visible("a1") == ["a2"]
    assert Collection(_rows("a1", "a2"), 1).visible("a1", document_id_field=None) == ["a2"]


def test_a_page_with_nothing_hidden_or_not_full_is_asked_for_once() -> None:
    for rows, ids, expected in (
        (_rows("a1", "b1"), ("z",), ["a1", "b1"]),
        (_rows("a1"), ("a",), []),
    ):
        collection = Collection(rows, 2)
        assert collection.visible(*ids) == expected
        assert len(collection.asked) == 1


def test_a_store_that_ignores_the_exclusion_ends_the_search_and_shows_nothing_more() -> None:
    collection = Collection(_rows("a1", "b1"), 2, obeys=False)
    assert collection.visible("a") == ["b1"]
    assert len(collection.asked) == 2
