"""Wrap every share the policy allows in an agent_context/v1 registry row.

`permitted_shares` decides which landed shares those are, against `sharing.yml`
as it is now. This is the only place that marks a row's access as resolved, so
nothing reaches the index without passing that check.
"""
from __future__ import annotations

from typing import Any

import polars as pl

from stel.agent_context import empty_agent_context_frame, project_document_registry_row
from stel.sharing.permitted import permitted_shares
from stel.transforms import TransformContext

# Columns added on top of the contract. `text` is what `passages` chunks.
# `owner_subject` is who shared it. It is not in the search index.
_EXTRA_FIELDS: dict[str, pl.DataType] = {
    "title": pl.String(),
    "text": pl.String(),
    "owner_subject": pl.String(),
}


def _schema() -> dict[str, pl.DataType]:
    return {
        **dict(empty_agent_context_frame("document_registry").schema),
        **_EXTRA_FIELDS,
    }


def run(deps: dict[str, pl.DataFrame], ctx: TransformContext) -> pl.DataFrame:
    landed = deps["raw_shares"].iter_rows(named=True)
    rows: list[dict[str, Any]] = []
    for share in permitted_shares(landed, project_dir=ctx.project_dir):
        row = project_document_registry_row(
            text=share.body,
            source_system="stel-share",
            source_key=share.share_id,
            # A newer copy of a share always has a later time.
            source_version=share.prepared_at.isoformat(),
            upstream_unique_id="model.__PROJECT_NAME__.raw_shares",
            invocation_id="group-v1",
            recorded_from=share.accepted_at,
            ingested_at=share.accepted_at,
            materialized_at=share.accepted_at,
            valid_from=share.prepared_at,
            source_updated_at=share.prepared_at,
            source_observed_at=share.accepted_at,
            # Never public. A reader needs one of these groups.
            is_public=False,
            access_groups=share.access_groups,
            authorization_resolved=True,
            classification="shared",
            policy_ref=share.policy_ref,
            policy_version=share.policy_version,
            parser_identity="stel-share:v1",
            transform_identity="group-registry:v1",
            schema_fingerprint="group-registry-v1",
        )
        row.update(title=share.title, text=share.body, owner_subject=share.owner_subject)
        rows.append(row)
    return pl.DataFrame(rows, schema=_schema())
