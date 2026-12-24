"""The how-to "Watch a project in stel ui" matches the CLI and the UI (ALE-1210, #1059).

`docs/stel-ui.md` starts servers that run until Ctrl-C, so its commands are
parsed by the real CLI rather than executed: a renamed command, a removed flag
or a missing argument fails here. What the commands do is pinned by
`test_ui.py`, `test_ui_previews.py`, `test_ui_sentences.py` and
`test_ui_sessions.py`.
"""
from __future__ import annotations

import re
import shlex
from pathlib import Path

import click
import pytest
import yaml
from click.testing import CliRunner

from stel.cli import cli
from tests.support_tutorials import blocks

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs" / "stel-ui.md"
NAV_TEMPLATE = ROOT / "src" / "stel" / "templates" / "ui" / "base.html"

_FENCED = re.compile(r"^```.*?^```$", re.DOTALL | re.MULTILINE)
_CODE_SPAN = re.compile(r"`(stel [^`]+)`")
_ASSIGNMENT = re.compile(r"[A-Z][A-Z0-9_]*=.*")


def _commands() -> list[str]:
    """Every `stel` command on the page, in a bash block or in the prose."""
    lines = [line for b in blocks(PAGE) if b.lang == "bash" for line in b.body.splitlines()]
    prose = _FENCED.sub("", PAGE.read_text(encoding="utf-8"))
    return list(dict.fromkeys([*filter(None, lines), *_CODE_SPAN.findall(prose)]))


@pytest.mark.parametrize("command", _commands())
def test_the_cli_accepts_every_command_on_the_page(
    command: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    argv = shlex.split(command)
    while _ASSIGNMENT.fullmatch(argv[0]):
        argv.pop(0)
    assert argv.pop(0) == "stel"
    reached: list[str | None] = []
    # The CLI parses and dispatches for real; only a command's body is skipped.
    monkeypatch.setattr(click.Command, "invoke", lambda self, ctx: reached.append(self.name))
    result = CliRunner().invoke(cli, argv)
    assert result.exit_code == 0, result.output
    assert reached[-1] in argv


def test_the_page_shows_each_way_to_start_the_ui() -> None:
    """Guards the extraction above: a page it finds nothing on would pass."""
    commands = _commands()
    assert {"stel ui", "stel ui --port 8080", "stel ui --previews"} <= set(commands)
    assert "STEL_MCP_PRINCIPAL_ID=me stel ui --sentences" in commands
    assert {"stel transcripts sync --out landing", "stel ui --sessions landing"} <= set(commands)


def test_the_page_describes_every_page_in_the_ui_menu() -> None:
    menu = re.findall(r'<a href="([^"]+)">([^<]+)</a>', NAV_TEMPLATE.read_text(encoding="utf-8"))
    assert menu
    text = PAGE.read_text(encoding="utf-8")
    for path, label in menu:
        shown = "/" if path == "/index.html" else path
        assert f"| **{label}** (`{shown}`) |" in text


def test_the_page_is_in_the_nav_and_the_reference_links_to_it_and_back() -> None:
    nav = yaml.safe_load((ROOT / "mkdocs.yml").read_text(encoding="utf-8"))["nav"]
    how_to = next(entry["How-to guides"] for entry in nav if "How-to guides" in entry)
    assert {"Watch a project in stel ui": "stel-ui.md"} in how_to
    assert "(stel-ui.md)" in (ROOT / "docs" / "reference.md").read_text(encoding="utf-8")
    assert "(reference.md#artifacts)" in PAGE.read_text(encoding="utf-8")
