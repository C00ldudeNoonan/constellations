"""Wrap each passage in an agent_context/v1 chunk row.

`project_document_chunk_row` copies the parent share's provenance and policy
onto the passage and computes its stable ids, so a search hit can be cited
back to the exact version of the share, and the section, it came from. The
access groups come with it, and the index filters every search on them.
"""
from __future__ import annotations

from typing import Any

import polars as pl

from stel.agent_context import empty_agent_context_frame, project_document_chunk_row
from stel.transforms import IncrementalContract, ReferenceDep

_EXTRA_FIELDS: dict[str, pl.DataType] = {
    "title": pl.String(),
    "section": pl.String(),
    "source_key": pl.String(),
}


def _schema() -> dict[str, pl.DataType]:
    return {
        **dict(empty_agent_context_frame("document_chunks").schema),
        **_EXTRA_FIELDS,
    }


def declared_incremental_contract(options: dict[str, Any]) -> IncrementalContract:
    """Shares are the parents and the registry a keyed reference, so a changed
    share re-projects its own passages and nobody else's."""
    return IncrementalContract(
        parent_key="document_id",
        child_key="chunk_id",
        parent_source="passages",
        parent_source_key="document_id",
        reference_deps=(ReferenceDep("document_registry", join_key="document_id"),),
    )


def run(deps: dict[str, pl.DataFrame]) -> pl.DataFrame:
    registry = {
        str(row["document_id"]): row for row in deps["document_registry"].iter_rows(named=True)
    }
    rows: list[dict[str, Any]] = []
    for chunk in deps["passages"].iter_rows(named=True):
        parent = registry[str(chunk["document_id"])]
        section = chunk.get("section")
        row = project_document_chunk_row(
            parent,
            chunk_index=int(chunk["chunk_index"]),
            text=str(chunk["text"]),
            upstream_unique_id="model.__PROJECT_NAME__.passages",
            invocation_id="group-v1",
            chunker_identity=f"{chunk['chunk_strategy']}:600:0:v1",
            citation_section_path=[str(section)] if section else None,
            parser_identity=parent["parser_identity"],
            transform_identity="group-chunks:v1",
            schema_fingerprint="group-chunks-v1",
        )
        row.update(
            title=str(parent["title"]),
            section=str(section) if section else None,
            source_key=str(chunk["source_key"]),
        )
        rows.append(row)
    return pl.DataFrame(rows, schema=_schema())
