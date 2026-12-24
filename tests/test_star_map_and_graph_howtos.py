"""The star map and graph export how-tos run as written (ALE-1211, #1058).

`docs/export-a-star-map.md` and `docs/load-a-graph-into-neo4j.md` scaffold the
demo project and export from it, so their commands are followed here the way
the tutorials' are. The files each page says a command writes are checked, and
so are the counts it quotes. No Neo4j runs: the load is held to the export
instead, by joining the shards the way the page does and checking that every
column its Cypher reads is in every row.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from tests.support_tutorials import TUTORIALS, Followed, follow

# Runs a whole project through the CLI, so it belongs to the `e2e` tier
# (issue #518).
pytestmark = pytest.mark.e2e

DOCS = TUTORIALS.parent
STAR_MAP = DOCS / "export-a-star-map.md"
NEO4J = DOCS / "load-a-graph-into-neo4j.md"

# The page's join step: every matching file under a folder, end to end.
_JOIN = re.compile(r"^find (\S+) -name '([^']+)' -exec cat \{\} \+ > (\S+)$", re.MULTILINE)
_LOAD = re.compile(r"apoc\.load\.json\('file:///graph/([^']+)'\)(.*?);", re.DOTALL)


def _bundle(project: Path) -> dict[str, Any]:
    maps = project / "target" / "star_map"
    assert (maps / "concept_cloud.html").is_file()
    return json.loads((maps / "concept_cloud.json").read_text(encoding="utf-8"))


def _joined(followed: Followed) -> dict[str, list[dict[str, Any]]]:
    """The files the page's `find` commands write, by name."""
    commands = "\n".join(block.body for block in followed.blocks if block.lang == "bash")
    return {
        Path(out).name: [
            json.loads(line)
            for shard in sorted((followed.project / folder).rglob(pattern))
            for line in shard.read_text(encoding="utf-8").splitlines()
        ]
        for folder, pattern, out in _JOIN.findall(commands)
    }


def test_the_star_map_howto_writes_the_map_it_says(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    followed = follow(STAR_MAP, workdir=tmp_path, project=None, monkeypatch=monkeypatch)
    first, named = (step for step in followed.steps if step.argv[0] == "concept-cloud")

    # "The last line names the file it wrote."
    quoted = next(block.body for block in followed.blocks if block.lang == "text")
    summary = quoted.split(" to ")[0]
    assert summary in first.output
    assert summary in named.output

    # "choose `class` ... to separate services from datastores"
    bundle = _bundle(followed.project)
    assert {concept["dimensions"]["class"] for concept in bundle["concepts"]} == {
        "service",
        "datastore",
    }
    # Two mentions named together are joined by a line.
    assert bundle["concept_edges"]


def test_the_neo4j_howto_loads_the_files_the_export_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    followed = follow(NEO4J, workdir=tmp_path, project=None, monkeypatch=monkeypatch)
    (export,) = (step for step in followed.steps if step.argv[0] == "graph-export")

    quoted = next(block.body for block in followed.blocks if block.lang == "text")
    counts, shards = quoted.strip().split(" to target/graph: ")
    assert counts in export.output
    assert shards in export.output

    joined = _joined(followed)
    assert sorted(joined) == ["edges.jsonl", "nodes.jsonl"]
    nodes, edges = joined["nodes.jsonl"], joined["edges.jsonl"]
    # "the demo's 47 node rows become 8 nodes" and "six relationships, all
    # `CO_OCCURS_WITH`".
    ids = {node["entity_id"] for node in nodes}
    assert (len(nodes), len(ids), len(edges)) == (47, 8, 6)
    assert {edge["relation_type"].upper() for edge in edges} == {"CO_OCCURS_WITH"}
    assert all({edge["subject_entity_id"], edge["object_entity_id"]} <= ids for edge in edges)

    # Each load reads one of the joined files, and only columns its rows have.
    cypher = "\n".join(block.body for block in followed.blocks if block.lang == "cypher")
    loads = _LOAD.findall(cypher)
    assert [name for name, _ in loads] == ["nodes.jsonl", "edges.jsonl"]
    for name, statement in loads:
        columns = set(re.findall(r"\bvalue\.(\w+)", statement))
        assert columns
        for row in joined[name]:
            assert columns <= row.keys(), name
