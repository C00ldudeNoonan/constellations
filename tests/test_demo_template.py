"""`stel init --template demo`: a complete offline project in one command (ALE-46).

The template is the first thing a new user runs, so what its README promises
is pinned here: the numbers it prints, the search hits it describes, the
incremental rebuild it walks through, and that every `stel` command it shows
actually runs.
"""
from __future__ import annotations

import asyncio
import importlib.util
import json
import re
import shlex
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import duckdb
import polars as pl
import pytest
import rdflib
from click.testing import CliRunner
from graphiti_core.driver.kuzu_driver import KuzuDriver
from mcp import Client

import stel
from stel.checks import run_project_tests
from stel.cli import cli
from stel.concept_cloud import export_concept_cloud
from stel.config.vocabulary import Vocabulary
from stel.graph_load import load_graphiti_export
from stel.mcp_server.authorization import (
    ClaimAuthorizationProvider,
    Principal,
    StaticPrincipalResolver,
)
from stel.mcp_server.server import create_mcp_server
from stel.mcp_server.service import ContextService
from stel.runner import run_project
from stel.search import (
    SearchFilter,
    SearchFilterOperator,
    SearchMode,
    SearchRequest,
    search,
)
from stel.transforms import TransformContext
from tests.support_mcp_client import in_process

# Runs a whole project or opens a retrieval store, so it belongs to the
# `e2e` tier (issue #518). `test_test_tiers.py` fails if a file that
# does either is missing this.
pytestmark = pytest.mark.e2e

NAME = "acme"


def _scaffold(root: Path) -> Path:
    runner = CliRunner()
    with runner.isolated_filesystem(temp_dir=root) as cwd:
        result = runner.invoke(cli, ["init", NAME, "--template", "demo"])
        assert result.exit_code == 0, result.output
        return Path(cwd) / NAME


def _rows(project: Path, sql: str) -> list[tuple[Any, ...]]:
    con = duckdb.connect(str(project / "target" / "warehouse.duckdb"), read_only=True)
    try:
        return con.execute(sql).fetchall()
    finally:
        con.close()


@pytest.fixture(scope="module")
def first_run(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, list[str]]:
    """Scaffolded and run once; tests that change the project build their own."""
    project = _scaffold(tmp_path_factory.mktemp("demo"))
    failed = [r.model_name for r in run_project(project) if r.errors]
    return project, failed


@pytest.fixture
def built(first_run: tuple[Path, list[str]]) -> Path:
    return first_run[0]


def test_init_names_every_file_after_the_project(tmp_path: Path) -> None:
    project = _scaffold(tmp_path)
    leftovers = [
        path.name
        for path in project.rglob("*")
        if path.is_file() and "__PROJECT_NAME__" in path.read_text(encoding="utf-8")
    ]
    assert leftovers == []
    readme = (project / "README.md").read_text(encoding="utf-8")
    assert f"from {NAME}.system_health" in readme


def test_every_model_builds_and_every_test_passes(
    first_run: tuple[Path, list[str]],
) -> None:
    """The README says `stel build` runs 14 models and their tests."""
    built, failed_models = first_run
    assert failed_models == []
    models = {
        row[0]
        for row in _rows(
            built,
            "select table_name from information_schema.tables "
            f"where table_schema = '{NAME}' and table_name not like 'stel_%'",
        )
    }
    # Thirteen tables; the fourteenth model is the search index, which lives in
    # the same file under the retrieval store's own name.
    assert len(models) == 13, sorted(models)
    failed = [r for r in run_project_tests(built) if not r.passed]
    assert failed == [], [(r.test_name, r.message) for r in failed]


def test_system_health_finds_the_system_with_tickets_and_no_runbook(built: Path) -> None:
    rows = _rows(
        built,
        f"select system, postmortems, tickets, has_runbook from {NAME}.system_health",
    )
    by_system = {row[0]: row[1:] for row in rows}
    assert by_system["Webhook Dispatcher"] == (2, 3, True)
    assert by_system["Payments API"] == (1, 2, True)
    assert by_system["Auth Gateway"] == (0, 1, False)
    assert [s for s, (_, _, has_runbook) in by_system.items() if not has_runbook] == [
        "Auth Gateway"
    ]


def test_search_finds_the_root_cause_and_filters_to_tickets(built: Path) -> None:
    pool = search(
        built,
        SearchRequest(
            model="knowledge_search",
            query="connection pool exhausted",
            mode=SearchMode.TEXT,
            limit=3,
        ),
    ).results
    assert pool[0].metadata["title"] == "Postmortem: checkout outage, 2026-03-11"
    assert pool[0].metadata["section"] == "Root cause"
    assert pool[1].metadata["title"] == "Runbook: Payments API"

    tickets = search(
        built,
        SearchRequest(
            model="knowledge_search",
            query="webhooks late",
            mode=SearchMode.TEXT,
            limit=10,
            filters=(SearchFilter("kind", SearchFilterOperator.EQUAL, "ticket"),),
        ),
    ).results
    assert tickets
    assert {hit.metadata["kind"] for hit in tickets} == {"ticket"}
    assert tickets[0].metadata["title"] == "T-1188: Refund webhooks arriving hours late"


def test_provenance_names_the_scaffolded_project(built: Path) -> None:
    """agent_context/v1's `upstream_unique_id` is a real `model.<project>.<name>`,
    whatever the project was called at init (Codex review on #689)."""
    rows = _rows(
        built,
        f"select distinct upstream_unique_id from {NAME}.document_registry "
        f"union select distinct upstream_unique_id from {NAME}.document_chunks",
    )
    assert sorted(row[0] for row in rows) == [
        f"model.{NAME}.passages",
        f"model.{NAME}.raw_docs",
        f"model.{NAME}.raw_tickets",
    ]


@pytest.fixture(scope="module")
def customized(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The demo after a user swaps in their own files, two ways the sample data
    never exercises: a doc whose name is a ticket id, and a ticket file not
    named after its id (Codex review on #689)."""
    project = _scaffold(tmp_path_factory.mktemp("customized"))
    (project / "data" / "docs" / "T-1041.md").write_text(
        '---\ntitle: "Notes on T-1041"\nkind: runbook\nteam: support\n'
        'published_at: "2026-03-12"\n---\n\n# Notes on T-1041\n\nFollow-up notes.\n',
        encoding="utf-8",
    )
    tickets = project / "data" / "tickets"
    (tickets / "t-1042.json").rename(tickets / "case-42.json")
    run_project(project)
    return project


def test_a_doc_named_like_a_ticket_keeps_its_own_passages(customized: Path) -> None:
    rows = _rows(
        customized,
        f"select c.title, r.title from {NAME}.document_chunks c "
        f"join {NAME}.document_registry r using (document_id) "
        "where c.source_key = 'T-1041'",
    )
    titles = sorted({chunk_title for chunk_title, _ in rows})
    assert titles == ["Notes on T-1041", "T-1041: Checkout failing for our customers"]
    assert all(chunk_title == registry_title for chunk_title, registry_title in rows)


def test_a_citation_names_the_file_that_was_read(customized: Path) -> None:
    rows = _rows(
        customized,
        f"select source_uri from {NAME}.document_registry where source_key = 'T-1042'",
    )
    assert rows == [("data/tickets/case-42.json",)]


def test_changing_one_document_reprocesses_only_its_passages(tmp_path: Path) -> None:
    """The README's step 3, with the counts it prints."""
    project = _scaffold(tmp_path)
    run_project(project)
    doc = project / "data" / "docs" / "release-notes-2026-08.md"
    with doc.open("a", encoding="utf-8") as handle:
        handle.write("\n## Update\n\nThe Auth Gateway now has its own runbook.\n")

    results = {r.model_name: r for r in run_project(project)}

    assert (results["raw_docs"].documents_processed, results["raw_docs"].documents_skipped) == (
        1,
        7,
    )
    assert results["raw_tickets"].documents_processed == 0
    for name in ("chunk_embeddings", "knowledge_search"):
        result = results[name]
        assert (result.documents_processed, result.documents_skipped) == (2, 29), name


def test_star_map_names_and_colours_systems_from_the_vocabulary(built: Path) -> None:
    export = export_concept_cloud(
        built,
        linking_model="entity_links",
        relation_model="entity_relations",
        names_model="system_names",
        dimension_specs={"class": "system_names.class"},
    )
    concepts = {c.canonical_id: c for c in export.concepts}
    assert len(concepts) == 8
    # Named by the vocabulary, not by the most frequent mention ("webhooks").
    assert concepts["Webhook Dispatcher"].display == "Webhook Dispatcher"
    assert concepts["Webhook Dispatcher"].dimensions["class"] == "service"
    assert concepts["Postgres"].dimensions["class"] == "datastore"
    assert export.concept_edges


def test_graph_export_nodes_join_to_the_governed_context(
    built: Path, tmp_path: Path
) -> None:
    """ALE-423 / #762: the exported nodes are keyed by the same `entity_id` the
    agent-context link table carries, so a graph store joins to governed
    metrics without re-deriving identity, and every edge names its source."""
    out = tmp_path / "graph"
    result = CliRunner().invoke(
        cli,
        [
            "--project-dir", str(built),
            "graph-export",
            "--linking-model", "entity_links",
            "--relation-model", "entity_relations",
            "--entity-name", "system",
            "-o", str(out),
        ],
    )
    assert result.exit_code == 0, result.output
    manifest = json.loads((out / "graph_manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema"] == "stel.graph_export/v3"
    # A shard per document: a node appears once for each document that links it.
    shards = sorted((out / "nodes").rglob("*.jsonl"))
    assert len(shards) == len(manifest["documents"])
    nodes = [
        json.loads(line)
        for shard in shards
        for line in shard.read_text(encoding="utf-8").splitlines()
    ]
    edges = [
        json.loads(line)
        for shard in sorted((out / "edges").rglob("*.jsonl"))
        for line in shard.read_text(encoding="utf-8").splitlines()
    ]
    assert manifest["totals"]["node_rows"] == len(nodes)
    assert manifest["totals"]["edges"] == len(edges)
    governed = {
        row[0] for row in _rows(built, f"select entity_id from {NAME}.context_entity_links")
    }
    assert {node["entity_id"] for node in nodes} == governed
    distinct = {node["entity_id"]: node for node in nodes}
    assert len(distinct) == 8
    assert {node["canonical_id"]: node["class"] for node in distinct.values()}["Postgres"] == (
        "datastore"
    )

    assert edges
    for edge in edges:
        assert edge["subject_entity_id"] in distinct
        assert edge["object_entity_id"] in distinct
        assert edge["document_id"]
        assert edge["extractor_version"]

    # A second export of the unchanged warehouse rewrites no shard (ALE-601).
    before = {p: p.read_bytes() for p in sorted(out.rglob("*")) if p.is_file()}
    again = CliRunner().invoke(
        cli,
        [
            "--project-dir", str(built),
            "graph-export",
            "--linking-model", "entity_links",
            "--relation-model", "entity_relations",
            "--entity-name", "system",
            "-o", str(out),
        ],
    )
    assert again.exit_code == 0, again.output
    assert "0 shards written" in again.output
    assert before == {p: p.read_bytes() for p in sorted(out.rglob("*")) if p.is_file()}


@pytest.mark.parametrize(
    ("graph_format", "extension", "parser"),
    [("turtle", "ttl", "turtle"), ("jsonld", "jsonld", "json-ld")],
)
def test_graph_export_rdf_formats_are_the_same_graph_as_jsonl(
    built: Path, tmp_path: Path, graph_format: str, extension: str, parser: str
) -> None:
    """ALE-602: through the CLI against the demo warehouse, the RDF shards parse
    back with rdflib to the entities and relations the JSON Lines export has."""
    exports = {}
    for name in ("jsonl", graph_format):
        out = tmp_path / name
        result = CliRunner().invoke(
            cli,
            [
                "--project-dir", str(built),
                "graph-export",
                "--format", name,
                "--linking-model", "entity_links",
                "--relation-model", "entity_relations",
                "--entity-name", "system",
                "-o", str(out),
            ],
        )
        assert result.exit_code == 0, result.output
        exports[name] = out

    def rdf_subjects(kind: str, rdf_type: str) -> set[str]:
        graph = rdflib.Graph()
        for shard in sorted((exports[graph_format] / kind).rglob(f"*.{extension}")):
            graph.parse(data=shard.read_bytes(), format=parser)
        return {str(s) for s in graph.subjects(rdflib.RDF.type, rdflib.URIRef(rdf_type))}

    def jsonl_ids(kind: str, column: str) -> set[str]:
        return {
            json.loads(line)[column]
            for shard in (exports["jsonl"] / kind).rglob("*.jsonl")
            for line in shard.read_text(encoding="utf-8").splitlines()
        }

    entities = rdf_subjects("nodes", "urn:stel:graph:Entity")
    assert entities == {"urn:stel:entity:" + i for i in jsonl_ids("nodes", "entity_id")}
    assert len(entities) == 8
    relations = rdf_subjects("edges", "urn:stel:graph:Relation")
    assert relations == {"urn:stel:relation:" + i for i in jsonl_ids("edges", "relation_id")}
    assert relations


@pytest.mark.filterwarnings("ignore:The Kuzu backend is deprecated:DeprecationWarning")
def test_graph_export_graphiti_format_loads_into_a_graphiti_store(
    built: Path, tmp_path: Path
) -> None:
    """ALE-603: the demo project's export, through the CLI, is saved by
    graphiti-core into an embedded Graphiti store and holds the same entities and
    facts the JSON Lines export has."""
    exports = {}
    for name in ("jsonl", "graphiti"):
        out = tmp_path / name
        result = CliRunner().invoke(
            cli,
            [
                "--project-dir", str(built),
                "graph-export",
                "--format", name,
                "--linking-model", "entity_links",
                "--relation-model", "entity_relations",
                "--entity-name", "system",
                "-o", str(out),
            ],
        )
        assert result.exit_code == 0, result.output
        exports[name] = out
    edges = [
        json.loads(line)
        for shard in (exports["jsonl"] / "edges").rglob("*.jsonl")
        for line in shard.read_text(encoding="utf-8").splitlines()
    ]

    async def load() -> list[dict[str, Any]]:
        driver = KuzuDriver(db=str(tmp_path / "store.kuzu"))
        try:
            result = await load_graphiti_export(exports["graphiti"], driver)
            assert result.edges == len(edges)
            rows, _, _ = await driver.execute_query(
                "MATCH (n:Entity) RETURN n.name AS name"
            )
            return [cast(dict[str, Any], row) for row in rows]
        finally:
            await driver.close()

    entities = asyncio.run(load())

    assert len(entities) == 8
    assert "Postgres" in {row["name"] for row in entities}
    assert edges


def test_the_longest_declared_name_claims_an_overlapping_span(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Template code a user extends with their own vocabulary: when one term's
    name contains another's, the longer one wins the span, whatever order
    the terms are declared in."""
    path = Path(stel.__file__).parent / "templates" / "demo" / "transforms" / "entity_mentions.py"
    spec = importlib.util.spec_from_file_location("demo_entity_mentions", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Executing the shipped file would otherwise cache bytecode inside the
    # package's template directory, which a later `stel init` reads.
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    spec.loader.exec_module(module)
    vocabulary = Vocabulary.model_validate(
        {"terms": [{"label": "Search"}, {"label": "Search Service"}]}
    )
    ctx = SimpleNamespace(options={"vocabulary": "v"}, vocabularies={"v": vocabulary})
    chunks = pl.DataFrame({"context_id": ["c1"], "text": ["The Search Service is slow."]})

    mentions = module.run({"document_chunks": chunks}, cast(TransformContext, ctx))

    assert mentions["entity_text"].to_list() == ["Search Service"]


def _call(project: Path, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
    async def go() -> dict[str, Any]:
        service = ContextService.from_project(
            project,
            principal_resolver=StaticPrincipalResolver(
                Principal(subject_id="me", tenant_id="acme")
            ),
            authorization=ClaimAuthorizationProvider(),
        )
        app = create_mcp_server(service)
        async with Client(
            in_process(app), raise_exceptions=True
        ) as session:
            result = await session.call_tool(tool, arguments)
            assert result.structured_content is not None
            return result.structured_content

    return asyncio.run(go())


def test_an_agent_can_scope_a_search_to_a_declared_class(built: Path) -> None:
    """The README's step 6: `entity_scope` over the declared vocabulary, with
    a citation back to the section each passage came from."""
    found = _call(
        built,
        "search_context",
        {
            "model": "knowledge_search",
            "query": "slow",
            "mode": "text",
            "limit": 5,
            "entity_scope": {"class": "datastore"},
        },
    )
    assert found["results"]
    datastores = {"Postgres", "Kafka", "Redis", "PgBouncer"}
    for hit in found["results"]:
        linked = {entity["entity_key"][1] for entity in hit["entities"]}
        assert linked & datastores, hit["citation"]
        assert hit["citation"]["source_uri"].startswith("data/")


def test_the_tool_description_says_what_a_result_costs(built: Path) -> None:
    """An agent picks a level by the figures in `search_context`'s description, so
    they are held to what a real corpus costs (issue #1154)."""

    def found(**arguments: Any) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for query in (
            "connection pool exhausted", "webhooks late", "slow", "outage root cause",
            "payments api", "error rate alert",
        ):  # fmt: skip
            body = _call(
                built,
                "search_context",
                {"model": "knowledge_search", "query": query, "mode": "text"} | arguments,
            )
            assert body["error"] is None
            rows += body["results"]
        return rows

    def mean(rows: list[dict[str, Any]]) -> float:
        texts = [json.dumps(r, ensure_ascii=False, separators=(",", ":")) for r in rows]
        return sum(map(len, texts)) / len(texts)

    whole = found()
    titles = found(detail="titles")
    bare = mean(found(snippet_chars=0, max_entities=0))
    entities = sum(len(row["entities"]) for row in whole) / len(whole)

    assert all(row["title"] for row in titles)
    assert mean(titles) == pytest.approx(400, rel=0.15)
    assert bare == pytest.approx(850, rel=0.15)
    assert (mean(whole) - mean(found(max_entities=0))) / entities == pytest.approx(
        200, rel=0.15
    )
    assert mean(found(detail="full")) - mean(whole) == pytest.approx(900, rel=0.15)


def test_an_agent_can_walk_two_hops_of_cited_relations(built: Path) -> None:
    """The README's step 6: `get_entity_neighbors` from a declared term, every
    edge typed and cited back to the passage that asserts it (ALE-424)."""
    found = _call(
        built,
        "get_entity_neighbors",
        {"model": "knowledge_search", "term": "Payments API", "hops": 2, "limit": 50},
    )
    assert found["error"] is None
    edges = found["edges"]
    assert {edge["hop"] for edge in edges} == {1, 2}
    assert {edge["relation_type"] for edge in edges} == {"co_occurs_with"}
    assert [entity["entity_key"][1] for entity in found["start"]] == ["Payments API"]
    reached = {
        edge["target"]["entity_id"] for edge in edges if edge["hop"] == 1
    } | {edge["source"]["entity_id"] for edge in edges if edge["hop"] == 1}
    for edge in edges:
        assert edge["citation"]["source_uri"].startswith("data/")
        assert edge["context_id"] and edge["document_version_id"]
        if edge["hop"] == 2:
            # A second hop is reached *through* a first-hop entity.
            assert edge["source"]["entity_id"] in reached
    assert found["truncated"] is False


def _readme_commands(readme: str) -> list[list[str]]:
    """Every `stel` command in the README's bash blocks, continuation lines
    joined. Commands that serve until interrupted are left out."""
    commands: list[list[str]] = []
    for block in re.findall(r"```bash\n(.*?)```", readme, flags=re.DOTALL):
        for line in block.replace("\\\n", " ").splitlines():
            argv = shlex.split(line)
            if not argv or argv[0] != "stel":
                continue
            if "serve" in argv or "--serve" in argv:
                continue
            commands.append(argv[1:])
    return commands


def test_every_stel_command_in_the_readme_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _scaffold(tmp_path)
    # The README is read from inside the project, so its relative paths are.
    monkeypatch.chdir(project)
    readme = (project / "README.md").read_text(encoding="utf-8")
    commands = _readme_commands(readme)
    assert ["build"] in commands
    assert any(argv[0] == "concept-cloud" for argv in commands)

    runner = CliRunner()
    for argv in commands:
        result = runner.invoke(cli, ["--project-dir", str(project), *argv])
        assert result.exit_code == 0, (argv, result.output)
