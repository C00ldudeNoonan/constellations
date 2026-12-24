"""A personal project to run `stel share` in, for the tests of both halves of
it: `test_share.py` and `test_share_org_policy.py`."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
import yaml
from click.testing import CliRunner, Result

import stel.cli as cli_module
from stel.cli import cli
from stel.sharing.submission import ShareSubmission

START = datetime(2026, 12, 24, 9, 0, tzinfo=UTC)
AFTER_HOLD = START + timedelta(hours=24)
SOURCE_ID = "0123456789abcdef0123456789abcdef"
NOTE = """\
---
owner: private-frontmatter
---
# Retry budgets

Ask ops@example.com before raising the limit.
"""


def save_blank_pipeline(root: Path) -> str:
    """A spaCy pipeline with no model in it, for `redaction.SPACY_MODEL`."""
    import spacy

    path = root / "blank_en"
    spacy.blank("en").to_disk(path)
    return str(path)


class Clock:
    now = START


class _Datetime(datetime):
    clock: Clock

    @classmethod
    def now(cls, tz: Any = None) -> datetime:
        return cls.clock.now


def install_clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    """Make `stel share` read the time from the clock this returns."""
    clock = Clock()
    _Datetime.clock = clock
    monkeypatch.setattr(cli_module, "datetime", _Datetime)
    return clock


def allow(**settings: Any) -> dict[str, Any]:
    return {
        "id": "notes", "direction": "out", "action": "allow",
        "match": {"kind": ["document"]}, "access_groups": ["eng", "platform"], **settings,
    }


def write_policy(path: Path, *rules: dict[str, Any]) -> None:
    path.write_text(
        yaml.safe_dump({"version": "sharing_policy/v1", "rules": list(rules)}), encoding="utf-8"
    )


class Project:
    def __init__(self, root: Path) -> None:
        self.dir = root / "mine"
        self.note = self.dir / "notes" / "secret-folder" / "retries.md"
        self.org = root / "group" / "sharing.yml"
        self.out = root / "handover.json"
        self.note.parent.mkdir(parents=True)
        self.org.parent.mkdir()
        (self.dir / "sources").mkdir()
        self.configure(personal=True)
        (self.dir / "sources" / "notes.yml").write_text(
            "version: 2\nsources:\n  - name: notes\n    path: ./notes/\n"
            "    file_pattern: '*.*'\n    recursive: true\n",
            encoding="utf-8",
        )
        self.note.write_text(NOTE, encoding="utf-8")
        write_policy(self.dir / "sharing.yml")
        write_policy(self.org, allow())

    def configure(self, *, personal: bool) -> None:
        (self.dir / "stel_project.yml").write_text(
            f"name: mine\nversion: '0.1.0'\npersonal: {str(personal).lower()}\n", encoding="utf-8"
        )

    def run(self, *args: str) -> Result:
        return CliRunner().invoke(cli, ["--project-dir", str(self.dir), "share", *args])

    def propose(self, *args: str, org: bool = True) -> Result:
        policy = ["--org-policy", str(self.org)] if org else []
        return self.run("propose", str(self.note), "--access-group", "eng", *policy, *args)

    def accept(self, *args: str) -> str:
        """Propose what the dry run shows, and return its output."""
        shown = self.propose(*args)
        assert shown.exit_code == 0, shown.output
        accepted = self.propose(*args, "--accept", shown_hash(shown))
        assert accepted.exit_code == 0, accepted.output
        return shown.output

    def send(self, *args: str) -> Result:
        return self.run(
            "send", str(self.note), "--org-policy", str(self.org), "--output", str(self.out), *args
        )

    def submission(self) -> ShareSubmission:
        return ShareSubmission.model_validate_json(self.out.read_bytes())


def shown_hash(result: Result) -> str:
    return line_of(result.output, "Hash:")


def line_of(output: str, label: str) -> str:
    return next(
        line.removeprefix(label).strip()
        for line in output.splitlines()
        if line.startswith(label)
    )


def assert_refused(result: Result, reason: str, project: Project) -> None:
    assert result.exit_code == 1, result.output
    assert reason in result.output
    assert not project.out.exists()
