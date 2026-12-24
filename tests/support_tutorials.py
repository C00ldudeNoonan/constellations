"""Follow a tutorial in `docs/tutorials/` step by step, as a reader would.

Each code block titled with a path is written to that path under the project,
and each `stel` command in a bash block is run through the CLI. A bash block
followed by an ``Error:`` text block is the step the tutorial says will fail:
its last command must fail with that message. Anything else in a bash block
(`cd`, the install) is the reader's shell, which the test stands in for.

Shared by the tutorial tests, which do not import each other
(`test_test_tiers.py`): a later tutorial starts from the project an earlier
one leaves behind.
"""
from __future__ import annotations

import re
import shlex
from dataclasses import dataclass
from pathlib import Path

import pytest
from click.testing import CliRunner

from stel.cli import cli

TUTORIALS = Path(__file__).resolve().parents[1] / "docs" / "tutorials"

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


@dataclass(frozen=True)
class Followed:
    project: Path
    steps: list[Step]
    blocks: list[Block]


def blocks(tutorial: Path) -> list[Block]:
    found = []
    for lang, info, body in _BLOCK.findall(tutorial.read_text(encoding="utf-8")):
        title = _TITLE.search(info)
        found.append(Block(lang, title.group(1) if title else None, body))
    return found


def _stel_commands(block: Block) -> list[list[str]]:
    commands = []
    # A trailing backslash continues the command, as the shell reads it.
    for line in block.body.replace("\\\n", " ").splitlines():
        argv = shlex.split(line)
        if argv and argv[0] == "stel":
            commands.append(argv[1:])
    return commands


def _expected_error(block: Block) -> str:
    """The message an ``Error:`` block promises, without its elision."""
    first = block.body.splitlines()[0]
    return first.split(", ...")[0]


def follow(
    tutorial: Path,
    *,
    workdir: Path,
    project: Path | None,
    monkeypatch: pytest.MonkeyPatch,
) -> Followed:
    """Run every step of `tutorial`. `project` is the project an earlier
    tutorial left behind, or None when this one starts with `stel init`."""
    found = blocks(tutorial)
    runner = CliRunner()
    steps: list[Step] = []
    monkeypatch.chdir(project if project is not None else workdir)
    for index, block in enumerate(found):
        if block.title is not None:
            assert project is not None, f"{block.title} is written before `stel init`"
            target = project / block.title
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(block.body, encoding="utf-8")
            continue
        if block.lang != "bash":
            continue
        following = found[index + 1] if index + 1 < len(found) else None
        fails = following is not None and following.body.startswith("Error:")
        commands = _stel_commands(block)
        for position, argv in enumerate(commands):
            if argv[0] == "init":
                result = runner.invoke(cli, argv)
                assert result.exit_code == 0, (argv, result.output)
                project = workdir / argv[1]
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
    assert project is not None, f"{tutorial.name} never names a project"
    return Followed(project, steps, found)


def summary_row(output: str, model: str) -> list[str]:
    """The run summary's row for one model, split into columns."""
    for line in output.splitlines():
        columns = line.split()
        if columns and columns[0] == model:
            return columns
    raise AssertionError(f"no summary row for {model} in:\n{output}")
