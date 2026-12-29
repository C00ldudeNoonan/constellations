"""The orchestrator integrations read stel's contract with the same code (#1126).

Each is a distribution of its own and neither depends on the other (ADR-0096,
decision 3), so what they share is copied. A fix made in one copy only would
leave the other client reading the contract differently.
"""

from __future__ import annotations

from pathlib import Path

import pytest

_INTEGRATIONS = Path(__file__).resolve().parent.parent / "integrations"


@pytest.mark.parametrize("module", ["manifest.py", "process.py", "result.py"])
def test_both_integrations_read_the_contract_with_the_same_code(module: str) -> None:
    dagster, prefect = (
        (_INTEGRATIONS / f"{name}-stel" / "src" / f"{name}_stel" / module).read_text(
            encoding="utf-8"
        )
        for name in ("dagster", "prefect")
    )

    assert dagster == prefect, f"make the same change to {module} in both integrations"
