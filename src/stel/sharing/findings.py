"""A session's findings file (issue #1115, ADR-0093).

Findings are a Markdown note the person owns: one title, then one `## `
section per finding, each opening with the exchanges it rests on:

    # Why the nightly build stalled

    ## The lock is held for the whole run, not per model
    Exchanges: 4, 7

    What we saw, what fixed it, and what we ruled out.

Only the shape is checked here, and that each exchange exists in the landed
transcript. Whether a finding is true is the person's to say. No model is
called, so what the dry run shows is the file.
"""
from __future__ import annotations

import re
from collections.abc import Collection
from dataclasses import dataclass

_SECTION = re.compile(r"^## (?!#)")
_TITLE = re.compile(r"^# (?!#)")
_FENCE = re.compile(r"^\s{0,3}(```|~~~)")
_EXCHANGES = re.compile(r"^Exchanges:[ \t]*(\d+(?:[ \t]*,[ \t]*\d+)*)[ \t]*$")
_MAX_ORDINAL_DIGITS = 6


class FindingsError(Exception):
    """A findings file that cannot be shared. The message gives line numbers
    and never a line of the file."""


@dataclass(frozen=True)
class Finding:
    # The line of its `## ` heading in the body, counted from 1.
    line: int
    exchanges: tuple[int, ...]


def parse_findings(body: str) -> tuple[Finding, ...]:
    """The findings of a note's body, in order."""
    findings: list[Finding] = []
    # The line of the open section's heading, while its `Exchanges:` is awaited.
    awaiting: int | None = None
    fence: str | None = None
    seen_section = False
    for number, line in enumerate(body.split("\n"), start=1):
        fenced = _FENCE.match(line)
        if fence is not None:
            # Inside a code block nothing is a heading.
            if fenced is not None and fenced.group(1) == fence:
                fence = None
            _refuse_unplaced(awaiting, seen_section, number, line)
            continue
        if _SECTION.match(line):
            if awaiting is not None:
                raise FindingsError(_no_exchange(awaiting))
            awaiting, seen_section = number, True
            continue
        if not line.strip():
            continue
        if awaiting is not None:
            findings.append(Finding(line=awaiting, exchanges=_exchanges(line, awaiting)))
            awaiting = None
        elif not seen_section and not _TITLE.match(line):
            _refuse_unplaced(awaiting, seen_section, number, line)
        if fenced is not None:
            fence = fenced.group(1)
    if awaiting is not None:
        raise FindingsError(_no_exchange(awaiting))
    if not findings:
        raise FindingsError(
            "the file has no `## ` section. Each finding is one, and opens with a line "
            "like `Exchanges: 4, 7`"
        )
    return tuple(findings)


def check_exchanges(findings: tuple[Finding, ...], ordinals: Collection[int]) -> None:
    """Refuse a finding that names an exchange the landed transcript lacks."""
    for finding in findings:
        missing = sorted(set(finding.exchanges) - set(ordinals))
        if missing:
            raise FindingsError(
                f"the finding on line {finding.line} names exchange "
                f"{', '.join(str(ordinal) for ordinal in missing)}, which the landed "
                f"transcript does not have. It has {len(ordinals)}, numbered from "
                f"{min(ordinals, default=0)} as its `## [n]` headings show"
            )


def _exchanges(line: str, heading_line: int) -> tuple[int, ...]:
    match = _EXCHANGES.match(line.strip())
    if match is None:
        raise FindingsError(_no_exchange(heading_line))
    numbers = [number.strip() for number in match.group(1).split(",")]
    if any(len(number) > _MAX_ORDINAL_DIGITS for number in numbers):
        raise FindingsError(_no_exchange(heading_line))
    return tuple(dict.fromkeys(int(number) for number in numbers))


def _refuse_unplaced(awaiting: int | None, seen_section: bool, number: int, line: str) -> None:
    if not line.strip():
        return
    if awaiting is not None:
        raise FindingsError(_no_exchange(awaiting))
    if not seen_section:
        raise FindingsError(
            f"line {number} is above the first `## ` section, so it belongs to no finding "
            "and names no exchange. Move it into one"
        )


def _no_exchange(heading_line: int) -> str:
    return (
        f"the finding on line {heading_line} does not say which exchanges it rests on. "
        "Its first line has to be like `Exchanges: 4, 7`"
    )
