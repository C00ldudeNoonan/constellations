"""What a `run` or `build` reports, however it ends (ADR-0096, ALE-1265).

The runner fills `record` as models finish, so a run that a signal, a locked
warehouse or a crash stops still reports the rows it published. The same
payload goes to stdout and to `target/run_results.json`.

The file of the previous run is removed before this one starts. A command that
is killed therefore leaves no file, and never one that looks like its result.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Collection
from pathlib import Path
from typing import Any

from ..atomic_file import ArtifactWriteError, discard, replace_text
from ..checks import TestResult
from ..command_result import Verdict, classify, run_verdict
from ..downstream import downstream_report
from ..interrupts import interruption_requested
from ..manifest import run_results_path, run_results_payload
from ..runner import BuildResult

log = logging.getLogger(__name__)


class RunRecorder:
    def __init__(self, project_dir: Path, *, invocation: str, invocation_id: str) -> None:
        self.record = BuildResult()
        self._invocation = invocation
        self._invocation_id = invocation_id
        self._started = time.monotonic()
        # Found once: a file at the default path is known as stel's by its
        # content, which `start` removes.
        self._path = run_results_path(project_dir)

    def start(self) -> None:
        """Remove the last run's file, which must not pass for this run's."""
        if self._path is not None:
            discard(self._path)

    def finish(self) -> dict[str, Any]:
        """Write and return the payload of a run that reached its end."""
        record = self.record
        verdict = run_verdict(
            record.run_results,
            # A plain `run` reports the models it skipped on the run log only.
            skipped=record.skipped,
            failed_tests=[t.model_name for t in record.test_results if t.is_hard_failure],
            failures=record.failures,
        )
        if verdict.error is not None and interruption_requested():
            # The signal ended a model that reported it instead of raising.
            verdict = classify(KeyboardInterrupt(), interrupted=True)
        payload = self._payload(verdict)
        if self._path is not None:
            replace_text(self._path, json.dumps(payload, indent=2))
        return payload

    def fail(self, verdict: Verdict) -> dict[str, Any]:
        """Write and return the payload of a run that something ended early."""
        payload = self._payload(verdict)
        if self._path is None:
            return payload
        try:
            replace_text(self._path, json.dumps(payload, indent=2))
        except ArtifactWriteError as error:
            # The last run's file is gone already, so none is left to mislead.
            log.warning("%s", error)
        return payload

    def _payload(self, verdict: Verdict) -> dict[str, Any]:
        record = self.record
        tests: dict[str, list[dict[str, Any]]] = {name: [] for name in record.tested}
        test_failures: dict[str, list[str]] = {}
        for test in record.test_results:
            tests.setdefault(test.model_name, []).append(_test_entry(test))
            # Hard test failures don't populate ModelRunResult.errors, so feed
            # them in or a failing test on a leaf model would report success.
            if test.is_hard_failure:
                test_failures.setdefault(test.model_name, []).append(_failure_label(test))
        return run_results_payload(
            record.context,
            record.run_results,
            invocation=self._invocation,
            invocation_id=self._invocation_id,
            verdict=verdict,
            skipped=record.skipped,
            test_failures=test_failures,
            tests=tests,
            downstream=self._downstream(failed_tests=test_failures),
            elapsed_seconds=round(time.monotonic() - self._started, 3),
        )

    def _downstream(self, *, failed_tests: Collection[str]) -> list[dict[str, Any]] | None:
        record = self.record
        if record.context is None or record.selected is None:
            return None
        return downstream_report(
            record.context.project,
            selected=record.selected,
            results=record.run_results,
            tested=record.tested,
            failed_tests=failed_tests,
            versions_before=record.versions_before,
        )


def _test_entry(test: TestResult) -> dict[str, Any]:
    return {
        "name": test.test_name,
        "column": test.column,
        "status": test.status,
        "severity": test.severity,
        "message": test.message_for_artifact,
    }


def _failure_label(test: TestResult) -> str:
    name = f"{test.test_name}({test.column})" if test.column else test.test_name
    message = test.message_for_artifact
    return f"{name}: {message}" if message else name
