"""Graph export as Graphiti records, and `stel graph-load` (ALE-603, ADR-0065).

The test that matters loads the export into a real Graphiti store. The file
target is Kuzu, an embedded graph database graphiti-core drives, so the load runs
with no server or credentials; a Neo4j load is credential-gated at the bottom.
The rest pin the rules around it: what fills Graphiti's temporal fields, that a
shard never carries document text, the optional extra, and the loader's
refusals.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import tomllib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import polars as pl
import pytest
from click.testing import CliRunner
from graphiti_core.driver.kuzu_driver import KuzuDriver
from pydantic import AliasChoices, AliasPath, BaseModel, ConfigDict, Field, create_model

from stel.cli import cli
from stel.graph_export import (
    EDGES_DIRNAME,
    GRAPH_MANIFEST_FILENAME,
    NODES_DIRNAME,
    GraphExportError,
    check_format,
    write_graph_export,
)
from stel.graph_graphiti import (
    _FIELDS,
    _OLDEST_GRAPHITI,
    _STAMPED,
    _SUPPORTED_GRAPHITI,
    GraphitiModelError,
    _models,
    check_models,
    group_id_for,
    to_model,
)
from stel.graph_load import (
    GraphLoadError,
    GraphLoadResult,
    _EmbeddingFreeDriver,
    load_graphiti_export,
    load_into_neo4j,
)
from tests.support_graph_export import context, documents
from tests.support_graph_export import export as _export
from tests.support_graph_export import links_frame as _links
from tests.support_graph_export import relations_frame as _relations
from tests.support_graph_export import snapshot as _snapshot

pytestmark = pytest.mark.filterwarnings(
    "ignore:The Kuzu backend is deprecated:DeprecationWarning"
)

_LOADED_AT = datetime(2030, 1, 1, tzinfo=UTC)
_FACT = (
    "MATCH (a:Entity)-[:RELATES_TO]->(x:RelatesToNode_)-[:RELATES_TO]->(b:Entity) "
    "RETURN a.name AS subject, x.name AS name, x.fact AS fact, x.valid_at AS valid_at, "
    "x.invalid_at AS invalid_at, x.expired_at AS expired_at, x.reference_time AS reference, "
    "b.name AS object ORDER BY x.fact"
)


def _two_documents(out: Path, **kwargs: Any) -> Any:
    """Two documents sharing entity B, one closed fact and one open one."""
    links = _links(
        [
            {"document_id": "d1", "mention_id": "m1", "canonical_id": "A"},
            {"document_id": "d1", "mention_id": "m2", "canonical_id": "B"},
            {"document_id": "d2", "mention_id": "m3", "canonical_id": "B"},
            {"document_id": "d2", "mention_id": "m4", "canonical_id": "C"},
        ]
    )
    relations = _relations(
        [
            {
                "relation_id": "r1", "document_id": "d1", "subject_mention_id": "m1",
                "object_mention_id": "m2", "directed": True, "relation_type": "depends_on",
                "confidence": 0.5,
            },
            {
                "relation_id": "r2", "document_id": "d2", "subject_mention_id": "m3",
                "object_mention_id": "m4", "directed": True, "relation_type": "depends_on",
            },
        ]
    ).with_columns(
        valid_from=pl.Series([datetime(2024, 1, 1), datetime(2025, 1, 1)]),
        valid_to=pl.Series([datetime(2025, 1, 1), None], dtype=pl.Datetime),
        observed_at=pl.Series([datetime(2024, 6, 1), datetime(2025, 6, 1)]),
        superseded_by=pl.Series(["r2", None], dtype=pl.String),
    )
    return _export(out, links, relations, graph_format="graphiti", **kwargs)


def _records(out: Path, kind: str) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for shard in sorted((out / kind).rglob("*.graphiti.jsonl"))
        for line in shard.read_text(encoding="utf-8").split("\n")
        if line
    ]


def _load(out: Path, db: Path) -> GraphLoadResult:
    async def run() -> GraphLoadResult:
        driver = KuzuDriver(db=str(db))
        try:
            return await load_graphiti_export(out, driver, loaded_at=_LOADED_AT)
        finally:
            await driver.close()

    return asyncio.run(run())


def _utc(value: datetime | None) -> datetime | None:
    # Kuzu hands a timestamp back without its zone; every value written is UTC.
    return value if value is None or value.tzinfo else value.replace(tzinfo=UTC)


def _query(db: Path, cypher: str) -> list[dict[str, Any]]:
    async def run() -> list[dict[str, Any]]:
        driver = KuzuDriver(db=str(db))
        try:
            rows, _, _ = await driver.execute_query(cypher)
            return [cast(dict[str, Any], row) for row in rows]
        finally:
            await driver.close()

    return asyncio.run(run())


def test_the_export_loads_into_a_graphiti_store_with_no_hand_transformation(
    tmp_path: Path,
) -> None:
    """Done-when of ALE-603: every record the export wrote is saved by
    graphiti-core itself, and the facts come back with their interval."""
    out, db = tmp_path / "g", tmp_path / "store.kuzu"
    _two_documents(out)

    result = _load(out, db)

    # B is in both documents: two shards save it, one node holds it.
    assert (result.documents, result.entities, result.episodes, result.edges) == (2, 4, 2, 2)
    names = _query(db, "MATCH (n:Entity) RETURN n.name AS name ORDER BY n.name")
    assert [row["name"] for row in names] == ["A", "B", "C"]
    episodes = _query(db, "MATCH (e:Episodic) RETURN e.name AS name ORDER BY e.name")
    assert [row["name"] for row in episodes] == ["d1", "d2"]
    mentions = _query(db, "MATCH (:Episodic)-[m:MENTIONS]->(:Entity) RETURN count(m) AS n")
    assert mentions[0]["n"] == 4
    facts = _query(db, _FACT)
    assert [(f["subject"], f["name"], f["object"]) for f in facts] == [
        ("A", "depends_on", "B"),
        ("B", "depends_on", "C"),
    ]
    assert [f["fact"] for f in facts] == ["A depends_on B", "B depends_on C"]


def test_loading_twice_leaves_one_copy(tmp_path: Path) -> None:
    out, db = tmp_path / "g", tmp_path / "store.kuzu"
    _two_documents(out)
    _load(out, db)

    _load(out, db)

    assert len(_query(db, "MATCH (n:Entity) RETURN n.uuid AS u")) == 3
    assert len(_query(db, _FACT)) == 2


@pytest.mark.parametrize("separator", ["\u0085", "\u2028", "\u2029"])
def test_a_line_separator_in_a_string_survives_the_round_trip(
    tmp_path: Path, separator: str
) -> None:
    """ALE-889: the writer leaves U+0085, U+2028 and U+2029 raw in a string
    (`ensure_ascii=False`) and the reader split on them with `splitlines()`, so
    a validated export raised `JSONDecodeError` on load."""
    out, db = tmp_path / "g", tmp_path / "store.kuzu"
    links = _links(
        [
            {"document_id": f"d{separator}1", "mention_id": "m1", "canonical_id": f"A{separator}a"},
            {"document_id": f"d{separator}1", "mention_id": "m2", "canonical_id": f"B{separator}b"},
        ]
    )
    relations = _relations(
        [
            {
                "relation_id": "r1", "document_id": f"d{separator}1",
                "subject_mention_id": "m1", "object_mention_id": "m2",
                "relation_type": f"rel{separator}x",
            }
        ]
    )
    _export(out, links, relations, graph_format="graphiti")

    assert any(
        separator in text
        for shard in (out / NODES_DIRNAME).rglob("*.graphiti.jsonl")
        for text in [shard.read_text(encoding="utf-8")]
    )
    result = _load(out, db)

    assert (result.entities, result.edges) == (2, 1)
    names = {row["n"] for row in _query(db, "MATCH (n:Entity) RETURN n.name AS n")}
    assert names == {f"A{separator}a", f"B{separator}b"}


def test_a_record_that_cannot_be_read_is_not_blamed_on_the_connection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ALE-889: a decode failure through `load_into_neo4j` was reported as "check
    the URI, the credentials and that the server is reachable"."""
    out = tmp_path / "g"
    _two_documents(out)

    class _Driver:
        def __init__(self, *, uri: str, user: str, password: str, database: str) -> None:
            pass

        async def build_indices_and_constraints(self) -> None:
            pass

        async def close(self) -> None:
            pass

    def broken(payload: bytes) -> Any:
        raise json.JSONDecodeError("Unterminated string", "{secret record text", 3)
        yield {}

    monkeypatch.setattr("graphiti_core.driver.neo4j_driver.Neo4jDriver", _Driver)
    monkeypatch.setattr("stel.graph_load.read_records", broken)

    with pytest.raises(GraphLoadError) as raised:
        load_into_neo4j(out, uri="bolt://x:7687", user="u", password="p", database=None)

    message = str(raised.value)
    assert "JSONDecodeError" in message and "0 complete document(s)" in message
    assert "reachable" not in message and "secret record text" not in message


def test_graphitis_temporal_fields_are_filled_as_documented(tmp_path: Path) -> None:
    """valid time comes from the file; transaction time is the load's. A closed
    fact is expired when loaded, an open one is not."""
    out, db = tmp_path / "g", tmp_path / "store.kuzu"
    _two_documents(out)
    _load(out, db)

    closed, open_fact = _query(db, _FACT)

    assert _utc(closed["valid_at"]) == datetime(2024, 1, 1, tzinfo=UTC)
    assert _utc(closed["invalid_at"]) == datetime(2025, 1, 1, tzinfo=UTC)
    assert _utc(closed["reference"]) == datetime(2024, 6, 1, tzinfo=UTC)
    assert _utc(closed["expired_at"]) == _LOADED_AT
    assert _utc(open_fact["valid_at"]) == datetime(2025, 1, 1, tzinfo=UTC)
    assert open_fact["invalid_at"] is None
    assert open_fact["expired_at"] is None
    episode = {r["name"]: r for r in _records(out, NODES_DIRNAME) if r["record"] == "episodic_node"}
    assert episode["d1"]["valid_at"] == "2024-06-01T00:00:00Z"


def test_an_episode_with_no_observed_time_is_stamped_by_the_loader(tmp_path: Path) -> None:
    """A relation model with no `observed_at` has no document time to carry: the
    file says null rather than inventing one, and the loader stamps the load."""
    out, db = tmp_path / "g", tmp_path / "store.kuzu"
    links = _links(
        [
            {"mention_id": "m1", "canonical_id": "A"},
            {"mention_id": "m2", "canonical_id": "B"},
        ]
    )
    relations = _relations(
        [{"relation_id": "r1", "subject_mention_id": "m1", "object_mention_id": "m2"}]
    )
    _export(out, links, relations, graph_format="graphiti")

    episode = next(r for r in _records(out, NODES_DIRNAME) if r["record"] == "episodic_node")
    assert episode["valid_at"] is None
    edge = _records(out, EDGES_DIRNAME)[0]
    assert (edge["valid_at"], edge["invalid_at"], edge["reference_time"]) == (None, None, None)
    _load(out, db)
    rows = _query(db, "MATCH (e:Episodic) RETURN e.valid_at AS v")
    assert _utc(rows[0]["v"]) == _LOADED_AT


def test_a_shard_carries_no_document_text_and_no_clock(tmp_path: Path) -> None:
    """The episode's content is the document id and the facts, and the file
    leaves out every field the loader owns, so two exports are byte-identical."""
    out = tmp_path / "g"
    _two_documents(out)
    first = _snapshot(out)

    for record in _records(out, NODES_DIRNAME):
        if record["record"] == "episodic_node":
            assert set(json.loads(record["content"])) == {"document_id", "facts"}
    for record in (*_records(out, NODES_DIRNAME), *_records(out, EDGES_DIRNAME)):
        assert "created_at" not in record and "expired_at" not in record
        assert not any(key.endswith("_embedding") for key in record)

    again = _two_documents(out)
    assert again.shards_written == 0
    assert _snapshot(out) == first


def test_identity_is_a_function_of_the_ids_and_the_group(tmp_path: Path) -> None:
    first, second = tmp_path / "a", tmp_path / "b"
    _two_documents(first)
    _two_documents(second)
    assert _snapshot(first) == _snapshot(second)
    entity_uuids = {
        r["uuid"] for r in _records(first, NODES_DIRNAME) if r["record"] == "entity_node"
    }
    assert len(entity_uuids) == 3

    other = tmp_path / "c"
    links = _links([{"mention_id": "m1", "canonical_id": "A"}])
    write_graph_export(
        documents(links, _relations([])), other, project="other project",
        linking_model="l", relation_model="r", context=context(), graph_format="graphiti",
    )
    (record,) = (r for r in _records(other, NODES_DIRNAME) if r["record"] == "entity_node")
    assert record["group_id"] == group_id_for("other project")
    assert record["uuid"] not in entity_uuids


def test_group_ids_use_only_what_graphiti_accepts() -> None:
    cleaned = group_id_for("my project/é")
    assert re.fullmatch(r"my_project___[0-9a-f]{8}", cleaned)
    assert group_id_for("clean-name_1") == "clean-name_1"
    assert group_id_for("") == "stel"


def test_two_project_names_that_clean_alike_keep_separate_groups() -> None:
    """`sales/eu` and `sales_eu` would otherwise share a group, hence uuids, and
    merge on load (review of PR #817)."""
    assert group_id_for("sales/eu") != group_id_for("sales_eu")
    assert group_id_for("sales/eu") == group_id_for("sales/eu")


class _FakeNeo4j:
    """The part of a graphiti-core driver a save touches, recording queries."""

    def __init__(self) -> None:
        from graphiti_core.driver.driver import GraphProvider

        self.provider = GraphProvider.NEO4J
        self.graph_operations_interface = None
        self.queries: list[str] = []

    async def build_indices_and_constraints(self) -> None:
        return None

    async def execute_query(self, query: str, **params: Any) -> Any:
        self.queries.append(query)
        return ([], None, None)


def test_a_neo4j_load_never_calls_the_vector_procedure_for_absent_embeddings(
    tmp_path: Path,
) -> None:
    """Neo4j rejects a null vector, and graphiti-core's save queries call the
    procedure unconditionally; the export carries no embeddings (review of
    PR #817). The unwrapped driver is the control: it does see the call."""
    out = tmp_path / "g"
    _two_documents(out)

    raw = _FakeNeo4j()
    asyncio.run(load_graphiti_export(out, raw, loaded_at=_LOADED_AT))
    assert any("VectorProperty" in q for q in raw.queries)

    wrapped = _FakeNeo4j()
    asyncio.run(load_graphiti_export(out, _EmbeddingFreeDriver(wrapped), loaded_at=_LOADED_AT))
    assert wrapped.queries
    assert not any("VectorProperty" in q for q in wrapped.queries)


# One optional field of each model, and where graphiti-core defines the model.
_DRIFT = [
    ("entity_node", "graphiti_core.nodes.EntityNode", "attributes"),
    ("episodic_node", "graphiti_core.nodes.EpisodicNode", "entity_edges"),
    ("mentions", "graphiti_core.edges.EpisodicEdge", "group_id"),
    ("entity_edge", "graphiti_core.edges.EntityEdge", "invalid_at"),
]


def _drifted(
    kind: str, change: dict[str, Any], *, without: str, config: ConfigDict | None = None
) -> type[BaseModel]:
    """The installed model as another release could define it: `without` gone and
    `change` added. Like graphiti-core's own, it ignores a field it lacks."""
    model = _models()[kind]
    fields: dict[str, Any] = {
        name: (info.annotation, info)
        for name, info in model.model_fields.items()
        if name != without
    }
    return create_model(model.__name__, __config__=config, **{**fields, **change})


class _Untouched:
    """A driver for a load that must be refused first."""

    def __getattr__(self, name: str) -> Any:
        raise AssertionError(f"the load reached the store: {name}")


@pytest.mark.parametrize("renamed", [False, True], ids=["removed", "renamed"])
@pytest.mark.parametrize(("kind", "path", "field"), _DRIFT)
def test_a_field_the_installed_model_lacks_is_refused_before_any_write(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    path: str,
    field: str,
    renamed: bool,
) -> None:
    """#1148: graphiti-core's models ignore an unknown field, so the value was
    dropped from the graph with no error, at export and at load alike."""
    earlier = tmp_path / "earlier"
    _two_documents(earlier)
    before = _snapshot(earlier)
    change: dict[str, Any] = {f"{field}_2": (Any, None)} if renamed else {}
    model = _drifted(kind, change, without=field)
    monkeypatch.setattr(path, model)
    monkeypatch.setattr(
        "stel.graph_graphiti.optional_dependency_version", lambda name: f"{name}-9.9"
    )

    # The records themselves still validate: validation alone does not see it.
    for record in (*_records(earlier, NODES_DIRNAME), *_records(earlier, EDGES_DIRNAME)):
        to_model(record, _LOADED_AT)

    named = rf"graphiti-core graphiti-core-9\.9 does not have {model.__name__}\.{field},"
    out = tmp_path / "g"
    with pytest.raises(GraphExportError, match=named):
        _two_documents(out)
    assert not out.exists()
    with pytest.raises(GraphExportError, match=named):
        _two_documents(earlier)
    assert _snapshot(earlier) == before

    with pytest.raises(GraphLoadError, match=named):
        asyncio.run(load_graphiti_export(earlier, _Untouched(), loaded_at=_LOADED_AT))


@pytest.mark.parametrize(("kind", "path"), [(kind, path) for kind, path, _ in _DRIFT])
def test_a_model_that_cannot_save_is_refused_by_the_load_and_not_the_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, path: str
) -> None:
    """#1148: graphiti-core 1.0 kept every field and removed `save`, so the load
    failed with an AttributeError that was blamed on the connection. The export
    writes files and never saves."""
    model = _drifted(kind, {}, without="")  # `create_model` copies fields, not methods
    assert not hasattr(model, "save")
    monkeypatch.setattr(path, model)
    out = tmp_path / "g"
    _two_documents(out)
    (out / GRAPH_MANIFEST_FILENAME).write_text("not JSON", encoding="utf-8")  # never read

    with pytest.raises(GraphLoadError) as raised:
        asyncio.run(load_graphiti_export(out, _Untouched(), loaded_at=_LOADED_AT))

    message = str(raised.value)
    assert f"does not have {model.__name__}.save(), which `stel graph-load` calls" in message
    assert f"pip install 'stel[graphiti]' 'graphiti-core=={_OLDEST_GRAPHITI}'" in message


def test_the_supported_range_in_the_errors_is_the_one_the_extras_install() -> None:
    root = Path(__file__).parents[1]
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    extras = project["project"]["optional-dependencies"]
    for extra in ("graphiti", "all"):
        assert [r for r in extras[extra] if r.startswith("graphiti-core")] == [
            _SUPPORTED_GRAPHITI
        ]


def test_both_commands_exit_2_naming_the_field_they_would_lose(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "g"
    _two_documents(out)
    model = _drifted("entity_edge", {}, without="invalid_at")
    monkeypatch.setattr("graphiti_core.edges.EntityEdge", model)
    monkeypatch.setenv("NEO4J_USER", "u")
    monkeypatch.setenv("NEO4J_PASSWORD", "p")

    export = [
        "--project-dir", str(tmp_path),  # holds no project: it is never read
        "graph-export", "--format", "graphiti",
        "--linking-model", "l", "--relation-model", "r",
        "--entity-name", "system", "-o", str(tmp_path / "out"),
    ]
    for args in (export, ["graph-load", str(out), "--neo4j-uri", "bolt://x:1"]):
        result = CliRunner().invoke(cli, args)
        assert result.exit_code == 2
        assert "EntityEdge.invalid_at" in result.output


@pytest.mark.parametrize(
    ("alias", "config", "accepted"),
    [
        ("invalid_at", {}, True),
        (AliasChoices("ended_at", "invalid_at"), {}, True),
        (AliasPath("invalid_at"), {}, True),
        (AliasPath("invalid_at", "start"), {}, False),
        ("invalidAt", {}, False),
        ("invalid_at", {"validate_by_alias": False, "validate_by_name": True}, False),
    ],
)
def test_a_renamed_field_is_known_by_the_aliases_pydantic_reads(
    monkeypatch: pytest.MonkeyPatch, alias: Any, config: ConfigDict, accepted: bool
) -> None:
    model = _drifted(
        "entity_edge",
        {"ended_at": (Any, Field(default=None, validation_alias=alias))},
        without="invalid_at",
        config=config,
    )
    # pydantic itself is the reference for what counts as known.
    record = {
        "uuid": "u", "group_id": "g", "source_node_uuid": "a", "target_node_uuid": "b",
        "created_at": _LOADED_AT, "name": "n", "fact": "f", "invalid_at": "kept",
    }
    assert (cast(Any, model.model_validate(record)).ended_at == "kept") is accepted
    monkeypatch.setattr("graphiti_core.edges.EntityEdge", model)

    if accepted:
        check_models()
        return
    with pytest.raises(GraphitiModelError, match=r"EntityEdge\.invalid_at"):
        check_models()


@pytest.mark.parametrize(
    ("config", "accepted"),
    [({}, False), ({"populate_by_name": True}, True), ({"validate_by_name": True}, True)],
)
def test_an_aliased_field_is_known_by_name_only_if_the_model_reads_the_name(
    monkeypatch: pytest.MonkeyPatch, config: ConfigDict, accepted: bool
) -> None:
    model = _drifted(
        "entity_edge",
        {"invalid_at": (Any, Field(default=None, alias="invalidAt"))},
        without="invalid_at",
        config=config,
    )
    monkeypatch.setattr("graphiti_core.edges.EntityEdge", model)

    if accepted:
        check_models()
        return
    with pytest.raises(GraphitiModelError, match=r"EntityEdge\.invalid_at"):
        check_models()


def test_the_checked_fields_are_the_fields_stel_writes(tmp_path: Path) -> None:
    """The check reads a fixed list, not the records, so the list has to be what
    the builders write and what the loader stamps. The installed models have
    every one."""
    out = tmp_path / "g"
    _two_documents(out)
    written: dict[str, set[str]] = {}
    stamped: dict[str, set[str]] = {}
    for record in (*_records(out, NODES_DIRNAME), *_records(out, EDGES_DIRNAME)):
        kind, fields = record["record"], record.keys() - {"record"}
        written.setdefault(kind, set()).update(fields)
        stamped.setdefault(kind, set()).update(
            to_model(record, _LOADED_AT).model_fields_set - fields
        )

    assert written == _FIELDS
    assert stamped == _STAMPED
    check_models()


def test_a_record_field_the_check_did_not_cover_is_refused(tmp_path: Path) -> None:
    """A builder that writes a new field without listing it, or a shard from
    another stel, would otherwise get past the check. The name stays out of the
    message: a shard supplied it."""
    out = tmp_path / "g"
    _two_documents(out)
    record = {**_records(out, EDGES_DIRNAME)[0], "secret_field": None}

    with pytest.raises(ValueError, match="does not write") as raised:
        to_model(record, _LOADED_AT)
    assert "secret_field" not in str(raised.value)


def test_without_the_graphiti_extra_the_export_names_the_install_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Before anything is written, and before a project is read."""
    monkeypatch.setitem(sys.modules, "graphiti_core", None)

    with pytest.raises(GraphExportError, match=r"pip install 'stel\[graphiti\]'"):
        check_format("graphiti")
    with pytest.raises(GraphExportError, match=r"pip install 'stel\[graphiti\]'"):
        _two_documents(tmp_path / "g")
    assert not (tmp_path / "g").exists()

    result = CliRunner().invoke(
        cli,
        [
            "--project-dir", str(tmp_path),  # holds no project: it is never read
            "graph-export", "--format", "graphiti",
            "--linking-model", "l", "--relation-model", "r",
            "--entity-name", "system", "-o", str(tmp_path / "out"),
        ],
    )
    assert result.exit_code == 2
    assert "pip install 'stel[graphiti]'" in result.output


def test_without_the_graphiti_extra_the_load_names_the_install_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "g"
    _two_documents(out)
    monkeypatch.setitem(sys.modules, "graphiti_core", None)
    monkeypatch.setenv("NEO4J_USER", "u")
    monkeypatch.setenv("NEO4J_PASSWORD", "p")

    result = CliRunner().invoke(cli, ["graph-load", str(out), "--neo4j-uri", "bolt://x:1"])

    assert result.exit_code == 2
    assert "pip install 'stel[graphiti]'" in result.output


def test_the_other_formats_never_need_graphiti(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "graphiti_core", None)
    check_format("jsonl")
    out = tmp_path / "g"
    _export(
        out,
        _links([{"mention_id": "m1", "canonical_id": "A"}]),
        _relations([]),
    )
    assert (out / GRAPH_MANIFEST_FILENAME).is_file()


def test_the_loader_refuses_an_export_of_another_format(tmp_path: Path) -> None:
    out = tmp_path / "g"
    _export(
        out, _links([{"mention_id": "m1", "canonical_id": "A"}]), _relations([]),
        graph_format="jsonl",
    )
    with pytest.raises(GraphLoadError, match="only `--format graphiti` loads"):
        _load(out, tmp_path / "store.kuzu")


def test_a_shard_changed_since_the_export_fails_before_it_is_loaded(tmp_path: Path) -> None:
    """Loading half an export, or an edited one, is worse than not loading."""
    out, db = tmp_path / "g", tmp_path / "store.kuzu"
    _two_documents(out)
    shard = sorted((out / EDGES_DIRNAME).rglob("*.graphiti.jsonl"))[-1]
    shard.write_bytes(shard.read_bytes().replace(b"depends_on", b"owns"))

    with pytest.raises(GraphLoadError, match="no longer matches the manifest"):
        _load(out, db)


def test_a_shard_the_manifest_names_but_the_directory_lost_fails_the_load(
    tmp_path: Path,
) -> None:
    out = tmp_path / "g"
    _two_documents(out)
    sorted((out / NODES_DIRNAME).rglob("*.graphiti.jsonl"))[0].unlink()

    with pytest.raises(GraphLoadError, match="named by the manifest but missing"):
        _load(out, tmp_path / "store.kuzu")


def test_a_file_the_manifest_does_not_name_is_not_loaded(tmp_path: Path) -> None:
    out, db = tmp_path / "g", tmp_path / "store.kuzu"
    _two_documents(out)
    stray = next((out / NODES_DIRNAME).iterdir()) / ("f" * 32 + ".graphiti.jsonl")
    stray.write_text(
        json.dumps({"record": "entity_node", "uuid": "stray", "name": "Z", "group_id": "p",
                    "labels": ["Entity"], "summary": "", "attributes": {}}) + "\n",
        encoding="utf-8",
    )

    _load(out, db)

    assert "Z" not in [r["name"] for r in _query(db, "MATCH (n:Entity) RETURN n.name AS name")]


def test_the_loader_does_not_follow_a_symlinked_shard_tree(tmp_path: Path) -> None:
    out = tmp_path / "g"
    _two_documents(out)
    elsewhere = tmp_path / "elsewhere"
    (out / EDGES_DIRNAME).rename(elsewhere)
    try:
        (out / EDGES_DIRNAME).symlink_to(elsewhere, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks need privileges on this platform")

    with pytest.raises(GraphLoadError, match="symlink"):
        _load(out, tmp_path / "store.kuzu")


def test_the_loader_refuses_a_manifest_shard_outside_the_shard_tree(tmp_path: Path) -> None:
    out = tmp_path / "g"
    _two_documents(out)
    manifest_path = out / GRAPH_MANIFEST_FILENAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    first = next(iter(manifest["documents"].values()))
    first["shard"] = "../../outside"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(GraphLoadError, match="malformed `documents` entry"):
        asyncio.run(load_graphiti_export(out, _FakeNeo4j(), loaded_at=_LOADED_AT))


def test_graph_load_needs_neo4j_credentials_in_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "g"
    _two_documents(out)
    monkeypatch.delenv("NEO4J_USER", raising=False)
    monkeypatch.delenv("NEO4J_PASSWORD", raising=False)

    result = CliRunner().invoke(cli, ["graph-load", str(out), "--neo4j-uri", "bolt://x:1"])

    assert result.exit_code == 2
    assert "NEO4J_USER and NEO4J_PASSWORD" in result.output


def test_a_failed_neo4j_connection_does_not_echo_the_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A driver's own error text can carry what it was given."""
    out = tmp_path / "g"
    _two_documents(out)

    class _Refusing:
        def __init__(self, *, uri: str, user: str, password: str, database: str) -> None:
            raise RuntimeError(f"cannot reach {uri} as {user} with {password}")

    monkeypatch.setattr("graphiti_core.driver.neo4j_driver.Neo4jDriver", _Refusing)

    with pytest.raises(GraphLoadError) as raised:
        load_into_neo4j(
            out, uri="bolt://db.internal:7687", user="someone", password="hunter2-secret",
            database=None,
        )

    message = str(raised.value)
    assert "RuntimeError" in message
    assert all(text not in message for text in ("hunter2-secret", "someone", "db.internal"))
    assert raised.value.__cause__ is None and raised.value.__suppress_context__


def test_an_attribute_error_inside_a_driver_is_still_the_stores_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only models that cannot save are refused up front; the same exception type
    from a driver at work is reported by type, as any other."""
    out = tmp_path / "g"
    _two_documents(out)

    class _Broken(_FakeNeo4j):
        def __init__(self, **connection: str) -> None:
            super().__init__()

        async def execute_query(self, query: str, **params: Any) -> Any:
            raise AttributeError("secret detail")

        async def close(self) -> None:
            return None

    monkeypatch.setattr("graphiti_core.driver.neo4j_driver.Neo4jDriver", _Broken)

    with pytest.raises(GraphLoadError) as raised:
        load_into_neo4j(out, uri="bolt://x:7687", user="u", password="p", database=None)

    message = str(raised.value)
    assert "the load into Neo4j failed (AttributeError); check the URI" in message
    assert "secret detail" not in message


_NEO4J = {
    name: os.environ.get(f"STEL_NEO4J_TEST_{name.upper()}") for name in ("uri", "user", "password")
}


@pytest.mark.skipif(
    not all(_NEO4J.values()),
    reason="set STEL_NEO4J_TEST_URI, STEL_NEO4J_TEST_USER and STEL_NEO4J_TEST_PASSWORD",
)
def test_live_neo4j_load(tmp_path: Path) -> None:
    """The same export against a live Neo4j-backed Graphiti store (docs/release.md)."""
    out = tmp_path / "g"
    _two_documents(out)

    first = load_into_neo4j(
        out, uri=str(_NEO4J["uri"]), user=str(_NEO4J["user"]),
        password=str(_NEO4J["password"]), database=None,
    )
    second = load_into_neo4j(
        out, uri=str(_NEO4J["uri"]), user=str(_NEO4J["user"]),
        password=str(_NEO4J["password"]), database=None,
    )

    assert first == second
    assert (first.documents, first.episodes, first.edges) == (2, 2, 2)
