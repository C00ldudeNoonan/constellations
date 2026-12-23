"""The first-pipeline tutorial runs, step by step, as written (ALE-1157, #993).

`docs/tutorials/first-pipeline.md` is the first thing a newcomer follows, so
every step it shows is executed here in order: each code block titled with a
path is written to that path, and each `stel` command in a bash block is run.
A bash block followed by an ``Error:`` text block is the step the tutorial says
will fail, and it must fail with that message. The claims the prose makes
about what each step prints are pinned against the real output.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from tests.support_tutorials import TUTORIALS, follow, summary_row

# Runs a whole project through the CLI, so it belongs to the `e2e` tier
# (issue #518).
pytestmark = pytest.mark.e2e


def test_every_step_of_the_tutorial_runs_and_prints_what_it_says(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    steps = follow(
        TUTORIALS / "first-pipeline.md", workdir=tmp_path, project=None, monkeypatch=monkeypatch
    ).steps
    runs = [step for step in steps if step.argv[0] == "run"]
    assert [step.argv for step in runs] == [["run"], ["run"], ["run", "--full-refresh"], ["run"]]

    # "The summary at the end says it processed 2 documents."
    first = summary_row(runs[0].output, "raw_documents")
    assert first[:5] == ["raw_documents", "extraction", "incremental", "2", "0"]

    # "Both models run, and `docs_by_owner` has one row per team."
    show = next(s for s in steps if s.argv == ["show", "docs_by_owner"])
    assert "people-team" in show.output
    assert "platform" in show.output

    # "All four pass."
    test = next(s for s in steps if s.argv[0] == "test")
    assert "4 passed, 0 failed" in test.output

    # "This time the summary for `raw_documents` reads processed 1, skipped 1."
    last = summary_row(runs[-1].output, "raw_documents")
    assert last[3:5] == ["1", "1"]

