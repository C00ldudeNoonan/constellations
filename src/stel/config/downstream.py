from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .identifiers import validate_node_name


class DownstreamConfig(BaseModel):
    """Something outside stel that reads this project's output (ADR-0096).

    stel never builds or refreshes it. A dbt project is one entry, because dbt
    knows which of its own models read which source."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    type: Literal["dbt", "dashboard", "other"]
    # `ref('model')`, as on a model. Resolved in `stel.downstream`.
    depends_on: tuple[str, ...] = Field(min_length=1)

    @field_validator("name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        return validate_node_name(value, kind="downstream")
