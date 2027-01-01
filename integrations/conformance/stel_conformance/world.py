"""The stel a case runs against: the stub with its recordings, or a real one."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

from . import project, recordings
from .contract import Overlap, Scenario

REAL_COMMAND_VARIABLE = "STEL_CONFORMANCE_STEL"
_STUB = Path(__file__).resolve().parent / "stub.py"
_MAX_RETRIES = 2
_STOP_GRACE_SECONDS = 1.0


def real_command() -> list[str] | None:
    """The command that starts a real stel, when the cases marked R can run."""
    setting = os.environ.get(REAL_COMMAND_VARIABLE)
    return shlex.split(setting, posix=os.name != "nt") if setting else None


class World:
    """One project, one stel, and the record of every call made to it."""

    def __init__(self, directory: Path, sequence: str, *, real: list[str] | None) -> None:
        self.real = real is not None
        self.root = directory / "project"
        self._state = directory / "stub"
        self._state.mkdir()
        self._sequence = recordings.SEQUENCES[sequence]
        self._recorded = {} if self.real else recordings.load(sequence)
        self._replies: list[dict[str, Any]] = []
        self._repeat_last = False
        project.write_project(
            self.root, guard=self._sequence.guard, failing_test=self._sequence.failing_test
        )
        manifest = recordings.manifest_path(search=False)
        if real is not None:
            self._write_script({"real": real})
            subprocess.run([*real, "compile", "--project-dir", str(self.root)], check=True)
            manifest = self.root / "target" / "manifest.json"
        self.scenario = Scenario(
            command=(sys.executable, str(_STUB), str(self._state)),
            project_dir=self.root,
            manifest=manifest,
            target=None,
            max_retries=_MAX_RETRIES,
            stop_grace_seconds=_STOP_GRACE_SECONDS,
        )

    # --- arranging what stel will say ----------------------------------------

    def given(self, *situations: str) -> None:
        """Put stel in each situation, for the builds that follow. With a real
        stel that changes the project now, so name one situation a build."""
        steps = {step.name: step for step in self._sequence.steps}
        for name in situations:
            if self.real:
                steps[name].arrange(self.root)
            else:
                recorded = self._recorded[name]
                self.reply(recorded.payload, recorded.exit_code)

    def recorded(self, situation: str) -> recordings.Recorded:
        return self._recorded[situation]

    def reply(
        self,
        payload: dict[str, Any],
        exit_code: int,
        *,
        behavior: str | None = None,
        for_ever: bool = False,
    ) -> None:
        """Stub only: one more reply. `behavior` is `hang` (run until
        signalled, then print this), `wait` (print this once `release` is called)
        or `cut` (print half of it and die)."""
        assert not self.real, "a real stel says what it says"
        self._replies.append(
            {"stdout": json.dumps(payload), "exit_code": exit_code, "behavior": behavior}
        )
        self._repeat_last = for_ever
        self._write_script({"replies": self._replies, "repeat_last": self._repeat_last})

    def hang(self) -> Path:
        """The next build runs until it is stopped. Returns the file that
        appears once it is running."""
        if self.real:
            project.tell_totals(self.root, hang=True)
            return project.started_file(self.root)
        interrupted = recordings.load("stopped")["interrupted"]
        self.reply(interrupted.payload, interrupted.exit_code, behavior="hang")
        return self._state / "started"

    def stop_hanging(self) -> None:
        if self.real:
            project.tell_totals(self.root)

    def overlap(self, *, limited: bool) -> Overlap:
        """Two builds at once: the first of them runs until it is released."""
        if self.real:
            project.tell_totals(self.root, hang=True)
            return Overlap(
                limited,
                started=project.started_file(self.root),
                release=lambda: project.release_totals(self.root),
            )
        first = self.recorded("first")
        self.reply(first.payload, first.exit_code, behavior="wait")
        if limited:
            self.given("unchanged")
        else:
            busy = recordings.load("held")["busy"]
            for _ in range(1 + _MAX_RETRIES):
                self.reply(busy.payload, busy.exit_code)
        return Overlap(
            limited,
            started=self._state / "started",
            release=(self._state / "released").touch,
        )

    # --- what happened ---------------------------------------------------------

    def calls(self) -> list[list[str]]:
        """The arguments of every call to stel so far, oldest first."""
        return self._lines("calls.jsonl")

    def signals(self) -> list[str]:
        """Stub only: the signals a hanging stel received."""
        return self._lines("signals.jsonl")

    def hung_pids(self) -> list[int]:
        """The processes a hanging build left to stop: stel's own with a real
        stel, and with the stub a child of it that ignores signals."""
        files = [project.pid_file(self.root), self._state / "grandchild.pid"]
        return [int(path.read_text(encoding="utf-8")) for path in files if path.exists()]

    def _lines(self, name: str) -> list[Any]:
        path = self._state / name
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    def _write_script(self, script: dict[str, Any]) -> None:
        (self._state / "script.json").write_text(json.dumps(script), encoding="utf-8")
