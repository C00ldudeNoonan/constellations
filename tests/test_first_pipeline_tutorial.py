"""The first-pipeline tutorial runs, step by step, as written (ALE-1157, #993).

`docs/tutorials/first-pipeline.md` is the first thing a newcomer follows, so
every step it shows is executed here in order: each code block titled with a
path is written to that path, and each `stel` command in a bash block is run.
A bash block followed by an ``Error:`` text block is the step the tutorial says
will fail, and it must fail with that message. The claims the prose makes
about what each step prints are pinned against the real output.
"""
from __future__ import annotations

import re
import shlex
from dataclasses import dataclass
from pathlib import Path

import pytest
from click.testing import CliRunner

from stel.cli import cli

# Runs a whole project through the CLI, so it belongs to the `e2e` tier
# (issue #518).
pytestmark = pytest.mark.e2e

TUTORIAL = Path(__file__).resolve().parents[1] / "docs" / "tutorials" / "first-pipeline.md"

_BLOCK = re.compile(r"^```(\w+)([^\n]*)\n(.*?)^```$", re.DOTALL | re.MULTILINE)
_TITLE = re.compile(r'title="([^"]+)"')


@dataclass(frozen=True)
class Block:
    lang: str
    title: str | None
    body: str


@dataclass(frozen=True)
class Step:
    argv: list[str]
    output: str


def _blocks(text: str) -> list[Block]:
    blocks = []
    for lang, info, body in _BLOCK.findall(text):
        title = _TITLE.search(info)
        blocks.append(Block(lang, title.group(1) if title else None, body))
    return blocks


def _stel_commands(block: Block) -> list[list[str]]:
    """The `stel` commands in a bash block; `cd` and the install are the
    reader's shell, which the test stands in for."""
    commands = []
    for line in block.body.splitlines():
        argv = shlex.split(line)
        if argv and argv[0] == "stel":
            commands.append(argv[1:])
    return commands


def _expected_error(block: Block) -> str:
    """The message an ``Error:`` block promises, without its elision."""
    first = block.body.splitlines()[0]
    return first.split(", ...")[0]


def _follow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[Step]:
    blocks = _blocks(TUTORIAL.read_text(encoding="utf-8"))
    runner = CliRunner()
    project: Path | None = None
    steps: list[Step] = []
    monkeypatch.chdir(tmp_path)
    for index, block in enumerate(blocks):
        if block.title is not None:
            assert project is not None, f"{block.title} is written before `stel init`"
            target = project / block.title
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(block.body, encoding="utf-8")
            continue
        if block.lang != "bash":
            continue
        following = blocks[index + 1] if index + 1 < len(blocks) else None
        fails = following is not None and following.body.startswith("Error:")
        commands = _stel_commands(block)
        for position, argv in enumerate(commands):
            if argv[0] == "init":
                result = runner.invoke(cli, argv)
                assert result.exit_code == 0, (argv, result.output)
                project = tmp_path / argv[1]
                monkeypatch.chdir(project)
                steps.append(Step(argv, result.output))
                continue
            assert project is not None, f"`stel {' '.join(argv)}` runs before `stel init`"
            result = runner.invoke(cli, ["--project-dir", str(project), *argv])
            if fails and position == len(commands) - 1:
                assert following is not None
                assert result.exit_code != 0, (argv, result.output)
                assert _expected_error(following) in result.output
            else:
                assert result.exit_code == 0, (argv, result.output)
            steps.append(Step(argv, result.output))
    return steps


def _summary_row(output: str, model: str) -> list[str]:
    """The run summary's row for one model, split into columns."""
    for line in output.splitlines():
        columns = line.split()
        if columns and columns[0] == model:
            return columns
    raise AssertionError(f"no summary row for {model} in:\n{output}")


def test_every_step_of_the_tutorial_runs_and_prints_what_it_says(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    steps = _follow(tmp_path, monkeypatch)
    runs = [step for step in steps if step.argv[0] == "run"]
    assert [step.argv for step in runs] == [["run"], ["run"], ["run", "--full-refresh"], ["run"]]

    # "The summary at the end says it processed 2 documents."
    first = _summary_row(runs[0].output, "raw_documents")
    assert first[:5] == ["raw_documents", "extraction", "incremental", "2", "0"]

    # "Both models run, and `docs_by_owner` has one row per team."
    show = next(s for s in steps if s.argv == ["show", "docs_by_owner"])
    assert "people-team" in show.output
    assert "platform" in show.output

    # "All four pass."
    test = next(s for s in steps if s.argv[0] == "test")
    assert "4 passed, 0 failed" in test.output

    # "This time the summary for `raw_documents` reads processed 1, skipped 1."
    last = _summary_row(runs[-1].output, "raw_documents")
    assert last[3:5] == ["1", "1"]

