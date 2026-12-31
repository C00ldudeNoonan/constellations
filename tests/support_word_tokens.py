"""A two-model project: JSON documents, and one child row for each word."""
from __future__ import annotations

import json
from pathlib import Path

TRANSFORM_SOURCE = '''
from __future__ import annotations

import polars as pl

from stel.hashing import canonical_fingerprint
from stel.transforms import IncrementalContract, TransformContext

_SCHEMA = {
    "word_id": pl.String(),
    "document_id": pl.String(),
    "position": pl.Int64(),
    "word": pl.String(),
}


def declared_incremental_contract(options):
    return IncrementalContract(
        parent_key="document_id",
        child_key="word_id",
        parent_source_key="document_id",
    )


def run(deps: dict[str, pl.DataFrame], ctx: TransformContext) -> pl.DataFrame:
    frame = next(iter(deps.values()))
    rows = []
    for record in frame.iter_rows(named=True):
        document_id = str(record["document_id"])
        words = str(record.get("body") or "").split()
        for position, word in enumerate(words):
            rows.append(
                {
                    "word_id": canonical_fingerprint(
                        {"document_id": document_id, "position": position, "word": word},
                        domain="test.word",
                    ),
                    "document_id": document_id,
                    "position": position,
                    "word": word,
                }
            )
    return pl.DataFrame(rows, schema=_SCHEMA)
'''


def word_tokens_project(tmp_path: Path) -> Path:
    project = tmp_path / "proj"
    project.mkdir()
    (project / "stel_project.yml").write_text(
        "name: docs\nversion: '0.1.0'\nprofile: docs\n"
    )
    (project / "profiles.yml").write_text(
        "docs:\n  target: dev\n  outputs:\n    dev:\n      warehouse:\n"
        "        type: duckdb\n        path: ./target/db.duckdb\n        schema: docs\n"
    )
    (project / "sources").mkdir()
    (project / "sources" / "src.yml").write_text(
        "version: 2\nsources:\n  - name: raw_docs\n    path: data/docs\n"
        "    file_pattern: '*.json'\n"
    )
    (project / "models").mkdir()
    (project / "models" / "documents.yml").write_text(
        "version: 2\nmodels:\n  - name: documents\n"
        "    source: ref('raw_docs')\n    extraction:\n      backend: json\n"
        "      options:\n        fields: [body]\n"
        "    materialization: incremental\n"
    )
    (project / "models" / "word_tokens.yml").write_text(
        "version: 2\nmodels:\n  - name: word_tokens\n"
        "    depends_on: [ref('documents')]\n"
        "    transform:\n      type: python\n      module: transforms.word_tokens\n"
        "    materialization: incremental\n"
    )
    (project / "transforms").mkdir()
    (project / "transforms" / "word_tokens.py").write_text(TRANSFORM_SOURCE)
    (project / "data" / "docs").mkdir(parents=True)
    return project


def write_doc(project: Path, name: str, body: str) -> None:
    (project / "data" / "docs" / name).write_text(json.dumps({"body": body}))
