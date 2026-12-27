"""The findings file of a session share (issue #1115, ADR-0093)."""
from __future__ import annotations

import pytest

from stel.sharing.findings import Finding, FindingsError, check_exchanges, parse_findings

_FILE = """# Why the nightly build stalled

## The lock is held for the whole run, not per model
Exchanges: 4, 7

What we saw, what fixed it, and what we ruled out.

### A detail
Still the same finding.

## A second finding

Exchanges: 7
```
## not a heading, this is code
```
"""


def test_each_section_is_a_finding_with_its_exchanges() -> None:
    assert parse_findings(_FILE) == (
        Finding(line=3, exchanges=(4, 7)),
        Finding(line=11, exchanges=(7,)),
    )


@pytest.mark.parametrize(
    ("body", "line"),
    [
        pytest.param("# T\n\n## One\n\nJust prose.\n", 3, id="prose-first"),
        pytest.param("# T\n\n## One\nExchanges: 1\n\n## Two\n", 6, id="an-empty-last-section"),
        pytest.param("# T\n\n## One\n## Two\nExchanges: 1\n", 3, id="straight-to-the-next"),
        pytest.param("# T\n\n## One\nExchanges:\n", 3, id="no-number"),
        pytest.param("# T\n\n## One\nExchanges: four\n", 3, id="not-a-number"),
        pytest.param("# T\n\n## One\nexchanges: 4\n", 3, id="another-spelling"),
        pytest.param("# T\n\n## One\nExchanges: 4 and 7\n", 3, id="not-a-list"),
        pytest.param("# T\n\n## One\nExchanges: 1, -2\n", 3, id="a-negative"),
        pytest.param("# T\n\n## One\n```\nExchanges: 1\n```\n", 3, id="inside-a-code-block"),
        pytest.param("# T\n\n## One\nExchanges: 12345678\n", 3, id="too-long-to-be-one"),
    ],
)
def test_a_finding_that_names_no_exchange_is_refused(body: str, line: int) -> None:
    with pytest.raises(FindingsError, match=f"line {line} does not say which exchanges"):
        parse_findings(body)


@pytest.mark.parametrize(
    "body",
    [
        pytest.param("# T\n\nAn opening paragraph.\n\n## One\nExchanges: 1\n", id="prose"),
        pytest.param("# T\n```\ncode\n```\n## One\nExchanges: 1\n", id="a-code-block"),
    ],
)
def test_text_above_the_first_finding_is_refused(body: str) -> None:
    """It would be shared under no exchange at all."""
    with pytest.raises(FindingsError, match="above the first `## ` section"):
        parse_findings(body)


@pytest.mark.parametrize("body", ["# Only a title\n", "", "# T\n\n### Too deep\nExchanges: 1\n"])
def test_a_file_with_no_finding_is_refused(body: str) -> None:
    with pytest.raises(FindingsError):
        parse_findings(body)


def test_an_exchange_the_transcript_does_not_have_is_refused() -> None:
    findings = parse_findings(_FILE)
    check_exchanges(findings, range(8))
    with pytest.raises(FindingsError, match="line 3 names exchange 7, which") as refused:
        check_exchanges(findings, range(7))
    assert "It has 7, numbered from 0" in str(refused.value)


def test_a_refusal_never_quotes_the_file() -> None:
    with pytest.raises(FindingsError) as refused:
        parse_findings("# T\n\n## One\nsk-live-0123456789 is the key\n")
    assert "sk-live" not in str(refused.value)
