"""What `stel plan` prints under ``--json`` and writes to `target/plan.json`.

The plan, and `refusals`: what a run of the same selection would refuse. Each is
described by the exception that run would raise, through the same classification
as its own result, so the plan and the run cannot disagree on a code or on what
may be quoted (issue #1139). Here and not in `plan.py`, because the reprocess and
cost guards read a plan and import that module.

Imported lazily by the command that uses it, like the rest of `cli_services`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ..command_result import refusal_verdict
from ..config import ConfigError
from ..cost_guard import CostProjection, cost_refused
from ..execution.contracts import RunError
from ..plan import ProjectPlan, empty_plan
from ..reprocess_guard import Refusal, reprocess_refused


def plan_payload(
    plan: ProjectPlan, *, reprocess: Sequence[Refusal], cost: CostProjection | None
) -> dict[str, Any]:
    """`cost` is None when the target sets no threshold, or has nothing to price by."""
    refusals = [
        _entry(refusal.error, source=refusal.source, models=refusal.models)
        for refusal in plan.source_refusals
    ]
    if reprocess:
        refusals.append(
            _entry(
                reprocess_refused(reprocess),
                source=None,
                models=[refusal.plan.name for refusal in reprocess],
            )
        )
    if cost is not None and cost.exceeds_threshold:
        refusals.append(
            _entry(
                cost_refused(cost, declined=False),
                source=None,
                models=[model.name for model in cost.priced],
            )
        )
    return {**plan.to_dict(), "refusals": refusals}


def empty_plan_payload() -> dict[str, Any]:
    """The payload of a command that ended before it had a plan. `refusals` is
    null, because an empty list says that a run would start."""
    return {**empty_plan().to_dict(), "refusals": None}


def _entry(
    error: RunError | ConfigError, *, source: str | None, models: Sequence[str]
) -> dict[str, Any]:
    verdict = refusal_verdict(error).as_metadata()
    return {
        "source": source,
        "models": list(models),
        "outcome": verdict["outcome"],
        **verdict["error"],
    }
