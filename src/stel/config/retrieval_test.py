"""The `retrieval_tests:` block a `search:` model or a search group declares.

Its own module because both `model.py` and `search_partition.py` need it, and
`model.py` already imports the latter.
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

_RETRIEVAL_THRESHOLD_KEY = re.compile(
    r"^(recall|precision|hit_rate|mrr|ndcg)_at_(\d+)$"
)


class RetrievalThresholdConfig(BaseModel):
    """Minimum acceptable value for one `<metric>_at_<k>` aggregate (issue #137).

    `severity: error` fails `stel eval` (exit 1); `severity: warn` reports
    below-threshold without failing, mirroring schema-test severity."""

    model_config = ConfigDict(extra="forbid")

    min: float = Field(ge=0.0, le=1.0)
    severity: Literal["error", "warn"] = "error"


class RetrievalTestConfig(BaseModel):
    """A golden-set retrieval evaluation attached to a `search:` model
    (issue #137) or a `search_groups:` entry (ADR-0089). `golden_set` is a
    `ref('model')` expression naming an ordinary stel model whose materialized
    rows carry the golden-query contract (query_id, query_text/query_vector,
    relevant_ids, ...) — see docs/architecture/semantic-retrieval.md."""

    model_config = ConfigDict(extra="forbid")

    name: str
    golden_set: str
    mode: Literal["vector", "text", "hybrid"] | None = None
    at: tuple[int, ...] = (10,)
    thresholds: dict[str, RetrievalThresholdConfig] = Field(default_factory=dict)
    # What the golden set's ids name. `record` scores the index's own record
    # ids; `document` collapses hits to their `document_id_field` in rank
    # order and scores those, so one golden set can judge variants whose
    # record ids differ -- two chunk sizes of the same corpus (issue #532).
    granularity: Literal["record", "document"] = "record"

    @model_validator(mode="after")
    def _validate_contract(self) -> RetrievalTestConfig:
        if not self.golden_set.strip():
            raise ValueError("retrieval_tests.golden_set must not be empty")
        if not self.at:
            raise ValueError("retrieval_tests.at must not be empty")
        if any(isinstance(k, bool) or k <= 0 for k in self.at):
            raise ValueError("retrieval_tests.at must contain positive integers")
        # `search.SEARCH_LIMIT_CEILING`, restated here because `search`
        # imports this module. A cutoff no request can fill would otherwise
        # score ranks the index was never asked for as misses.
        if any(k > 1000 for k in self.at):
            raise ValueError(
                "retrieval_tests.at cutoffs must be at most 1000, the most records "
                "one search request can return"
            )
        if len(self.at) != len(set(self.at)):
            raise ValueError("retrieval_tests.at must not contain duplicate cutoffs")
        for key in self.thresholds:
            match = _RETRIEVAL_THRESHOLD_KEY.match(key)
            if not match:
                raise ValueError(
                    f"Unknown retrieval threshold '{key}'; expected "
                    "'<metric>_at_<k>' where metric is one of recall, "
                    "precision, hit_rate, mrr, ndcg"
                )
            cutoff = int(match.group(2))
            if cutoff not in self.at:
                raise ValueError(
                    f"Threshold '{key}' references cutoff {cutoff}, which is "
                    f"not declared in `at`: {list(self.at)}"
                )
        return self
