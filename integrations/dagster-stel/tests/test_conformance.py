"""dagster-stel against the shared conformance suite (ADR-0096, decision 6).

The cases live in `integrations/conformance`; `conftest.py` here is the one
function this package supplies. Nothing in this file is specific to Dagster.
"""

from stel_conformance.suite import *  # noqa: F403
