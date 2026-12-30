"""Which shared sessions used which records, for `get_entity_neighbors`.

A reader is told of an edge only if they may read both the share and the record.
Anything else you add here is served under the same check, so do not put a name
or an id in an edge that its readers may not know.
"""
from __future__ import annotations

import polars as pl

from stel.agent_context import empty_agent_context_frame
from stel.sharing.session_map import session_edge_rows


def run(deps: dict[str, pl.DataFrame]) -> pl.DataFrame:
    rows = session_edge_rows(
        deps["raw_shares"].iter_rows(named=True),
        # Only what `sharing.yml` allows today is in here.
        published=deps["document_registry"].iter_rows(named=True),
        passages=deps["document_chunks"].iter_rows(named=True),
    )
    return pl.DataFrame(rows, schema=empty_agent_context_frame("context_entity_edges").schema)
