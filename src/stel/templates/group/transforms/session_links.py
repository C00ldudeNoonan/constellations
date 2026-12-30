"""Name the shared session on each of its passages, so that a search hit carries
the `entity_id` a walk of `session_map` starts from."""
from __future__ import annotations

import polars as pl

from stel.agent_context import empty_agent_context_frame
from stel.sharing.session_map import session_link_rows


def run(deps: dict[str, pl.DataFrame]) -> pl.DataFrame:
    rows = session_link_rows(
        deps["raw_shares"].iter_rows(named=True),
        # Only what `sharing.yml` allows today is in here.
        published=deps["document_registry"].iter_rows(named=True),
        passages=deps["document_chunks"].iter_rows(named=True),
    )
    return pl.DataFrame(rows, schema=empty_agent_context_frame("context_entity_links").schema)
