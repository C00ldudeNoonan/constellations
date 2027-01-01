"""The ordinary-word guard through `stel run` and `stel plan` (issue #1158)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from click.testing import CliRunner

from stel.adapters import create_adapter, parse_warehouse_config
from stel.adapters.duckdb import DuckDBAdapter
from stel.cli import cli
from stel.runner import run_project

pytestmark = pytest.mark.e2e

_PROJECT = """\
name: guard_demo
version: "0.1.0"
profile: guard_demo
extraction:
  default_backend: json
vocabularies:
  ticker:
    terms:
      - label: "LOW"
        aliases: ["Lowe's"]
      - label: "NOW"
        aliases: ["ServiceNow"]
"""
_PROFILES = """\
guard_demo:
  target: dev
  outputs:
    dev:
      warehouse: {type: duckdb, path: ./target/stel.duckdb, schema: main}
"""
_JSON_MODEL = """\
version: 2
models:
  - name: {name}
    source: ref('{name}_files')
    extraction:
      backend: json
      options: {{fields: [{names}]}}
    materialization: incremental
    fields:
{fields}
"""
_LINKS = """\
version: 2
models:
  - name: links
    depends_on: [{depends_on}]
    transform:
      type: python
      module: stel.text.transforms.link_entities
      options:
        mentions: mentions
        aliases: {aliases}
        document_id_field: doc
{options}
    materialization: incremental
"""
_GUARD = """\
        ordinary_word_guard: require_context
        context_markers:
          prefixes: ["$"]
          documents: articles
          documents_id_field: doc
          documents_text_field: body
"""
_NAMES = re.compile(r"\b(Lowe's|ServiceNow|LOW|NOW)\b", re.IGNORECASE)


def _write_json_model(project: Path, name: str, columns: dict[str, str]) -> None:
    fields = "\n".join(
        f"      - {{name: {column}, data_type: {kind}}}" for column, kind in columns.items()
    )
    (project / "models" / f"{name}.yml").write_text(
        _JSON_MODEL.format(name=name, names=", ".join(columns), fields=fields),
        encoding="utf-8",
    )


def _write_links(project: Path, *, aliases: str, options: str, documents: bool) -> None:
    models = ["mentions"]
    if not aliases.startswith("vocab."):
        models.append(aliases)
    if documents:
        models.append("articles")
    (project / "models" / "links.yml").write_text(
        _LINKS.format(
            depends_on=", ".join(f"ref('{name}')" for name in models),
            aliases=aliases,
            options=options,
        ),
        encoding="utf-8",
    )


def _write_article(project: Path, doc: str, body: str) -> None:
    (project / "articles" / f"{doc}.json").write_text(
        json.dumps({"doc": doc, "body": body}), encoding="utf-8"
    )
    for hit in _NAMES.finditer(body):
        row = {
            "entity_id": f"{doc}-{hit.start()}",
            "doc": doc,
            "entity_text": hit.group(),
            "label": "ORG",
            "start": hit.start(),
            "end": hit.end(),
        }
        (project / "mentions" / f"{doc}-{hit.start()}.json").write_text(
            json.dumps(row), encoding="utf-8"
        )


@pytest.fixture
def project(tmp_path: Path) -> Path:
    for folder in ("models", "sources", "articles", "mentions", "names"):
        (tmp_path / folder).mkdir()
    (tmp_path / "stel_project.yml").write_text(_PROJECT, encoding="utf-8")
    (tmp_path / "profiles.yml").write_text(_PROFILES, encoding="utf-8")
    sources = "\n".join(
        f"  - {{name: {name}_files, path: {name}, file_pattern: '*.json'}}"
        for name in ("articles", "mentions", "names")
    )
    (tmp_path / "sources" / "files.yml").write_text(
        f"version: 2\nsources:\n{sources}\n", encoding="utf-8"
    )
    _write_json_model(tmp_path, "articles", {"doc": "string", "body": "string"})
    _write_json_model(
        tmp_path,
        "mentions",
        {
            "entity_id": "string",
            "doc": "string",
            "entity_text": "string",
            "label": "string",
            "start": "integer",
            "end": "integer",
        },
    )
    _write_article(tmp_path, "head", "52-WEEK LOW REACHED")
    _write_article(tmp_path, "earn", "Lowe's beat; LOW rose")
    _write_article(tmp_path, "deal", "Buying $LOW now")
    return tmp_path


def _links(project: Path) -> dict[str, dict[str, Any]]:
    config = parse_warehouse_config(
        {"type": "duckdb", "path": str(project / "target" / "stel.duckdb"), "schema": "main"}
    )
    with create_adapter(config, project_dir=project) as adapter:
        frame: pl.DataFrame = adapter.read_table("links")
    return {row["mention_id"]: row for row in frame.iter_rows(named=True)}


def _plan(project: Path, *args: str) -> str:
    result = CliRunner().invoke(cli, ["--project-dir", str(project), "plan", *args])
    assert result.exit_code == 0, result.output
    return result.output


def test_turning_the_guard_on_relinks_and_records_what_it_held(project: Path) -> None:
    _write_links(project, aliases="vocab.ticker", options="", documents=False)
    run_project(project)
    before = _links(project)
    assert {row["status"] for row in before.values()} == {"matched"}
    assert "status_reason" not in before["head-8"]

    _write_links(project, aliases="vocab.ticker", options=_GUARD, documents=True)
    run_project(project, full_refresh=True)
    after = _links(project)

    held = {key for key, row in after.items() if row["status_reason"] is not None}
    assert held == {"head-8", "deal-12"}
    assert after["head-8"]["status"] == "ambiguous"
    assert after["head-8"]["canonical_id"] is None
    assert after["head-8"]["held_canonical_id"] == "LOW"
    assert after["deal-8"]["canonical_id"] == "LOW"
    assert after["earn-13"]["canonical_id"] == "LOW"


def test_an_edited_text_relinks_only_its_own_document(project: Path) -> None:
    _write_links(project, aliases="vocab.ticker", options=_GUARD, documents=True)
    run_project(project)
    assert _links(project)["deal-8"]["status"] == "matched"

    # The mention row is unchanged; only the text beside it lost the marker.
    (project / "articles" / "deal.json").write_text(
        json.dumps({"doc": "deal", "body": "Buying  LOW now"}), encoding="utf-8"
    )
    results = run_project(project)

    assert _links(project)["deal-8"]["status_reason"] == "ordinary_word_without_context"
    links = next(result for result in results if result.model_name == "links")
    assert (links.documents_processed, links.documents_skipped) == (1, 2)


def test_a_plan_counts_a_vocabularys_flagged_aliases(project: Path) -> None:
    _write_links(project, aliases="vocab.ticker", options=_GUARD, documents=True)

    assert (
        "ordinary-word guard (require_context): 2 of 4 aliases in vocab.ticker "
        "flagged: LOW, NOW" in _plan(project)
    )
    models = {m["name"]: m for m in json.loads(_plan(project, "--json"))["models"]}
    assert models["links"]["alias_guard"]["flagged"] == 2
    assert models["articles"]["alias_guard"] is None


def test_a_plan_says_it_cannot_count_a_table_and_asks_the_warehouse_nothing_more(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_json_model(
        project,
        "names",
        {"alias": "string", "entity_namespace": "string", "canonical_id": "string"},
    )
    (project / "names" / "low.json").write_text(
        json.dumps({"alias": "LOW", "entity_namespace": "ticker", "canonical_id": "LOW"}),
        encoding="utf-8",
    )
    statements: list[str] = []
    for method in ("execute", "query_df", "read_table"):
        original = getattr(DuckDBAdapter, method)

        def recorded(
            self: DuckDBAdapter, sql: str, *args: Any, _original: Any = original, **kwargs: Any
        ) -> Any:
            statements.append(sql)
            return _original(self, sql, *args, **kwargs)

        monkeypatch.setattr(DuckDBAdapter, method, recorded)

    _write_links(project, aliases="names", options="", documents=False)
    run_project(project)
    statements.clear()
    assert "ordinary-word guard" not in _plan(project)
    without = list(statements)
    _write_links(
        project, aliases="names", options="        ordinary_word_guard: warn\n", documents=False
    )
    statements.clear()
    output = _plan(project)
    assert "ordinary-word guard (warn): aliases in names not counted" in output

    # A moved code_version is looked up once whatever moved it, so compare
    # which tables were read, and not how often.
    assert without
    assert not [sql for sql in statements if '"names"' in sql or sql == "names"]
