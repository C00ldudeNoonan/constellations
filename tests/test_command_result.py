"""How an ending becomes an outcome, and how an artifact is replaced (issue #1104)."""

from __future__ import annotations

import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import cast

import click
import pytest

from stel import atomic_file
from stel.adapters import AdapterError, WarehouseAdapter
from stel.adapters.errors import WarehouseBusyError, WriterClaimRetainedError
from stel.atomic_file import ArtifactWriteError, replace_text, temporary_target
from stel.checks import TestResult
from stel.checks.schema import _apply_severity, _python
from stel.command_result import Outcome, Verdict, classify, run_verdict
from stel.config import ConfigError
from stel.execution import ApprovalRequiredError, ModelRunResult, RunError
from stel.providers import ProviderRequestError
from stel.retrieval import RetrievalBusyError, RetrievalError, ServingBusyError

_SECRET = "raw text of a document sk-live-1"


def _caused(error: Exception, cause: BaseException) -> Exception:
    error.__cause__ = cause
    return error


def _during(error: Exception, context: BaseException) -> Exception:
    """What `raise error from None` leaves inside an `except` block."""
    error.__context__ = context
    error.__suppress_context__ = True
    return error


def _model_error(error: Exception) -> RunError:
    failed = RunError(f"Model 'b' failed: {error}")
    failed.model_name = "b"
    failed.__cause__ = error
    return failed


def _classify(cause: Exception, *, interrupted: bool = False) -> Verdict:
    return classify(_caused(click.ClickException(str(cause)), cause), interrupted=interrupted)


def _failed_run(error: RunError) -> Verdict:
    return run_verdict(
        [ModelRunResult("b", "full", "transform", errors=["it failed"])],
        skipped=["c"],
        failed_tests=[],
        failures={"b": error},
    )


@pytest.mark.parametrize("end", [_classify, _failed_run])
@pytest.mark.parametrize(
    ("cause", "retryable"),
    [
        (ProviderRequestError("p", "embed", code="rate_limited", retryable=True), True),
        (ProviderRequestError("p", "embed", code="bad_request"), False),
        (RetrievalBusyError("held"), True),
        (ServingBusyError("held"), True),
        (RetrievalError("the index is gone"), False),
        (ValueError("retryable, please retry"), False),
    ],
)
def test_retryable_comes_from_the_type_that_failed(
    end: Callable[[RunError], Verdict], cause: Exception, retryable: bool
) -> None:
    verdict = end(_model_error(cause))
    assert verdict.outcome is Outcome.FAILED
    assert verdict.error is not None
    assert verdict.error.code == "model_failed"
    assert verdict.error.retryable is retryable


def test_one_model_that_a_retry_would_not_help_makes_the_run_not_retryable() -> None:
    transient = _model_error(RetrievalBusyError("held"))
    rows = [ModelRunResult(n, "full", "search", errors=["x"]) for n in ("a", "b")]
    verdict = run_verdict(
        rows, skipped=[], failed_tests=[], failures={"a": transient, "b": RunError("no")}
    )
    assert verdict.error is not None and verdict.error.retryable is False
    # Nor does a model that failed without raising say that a retry would help.
    verdict = run_verdict(rows, skipped=[], failed_tests=[], failures={"a": transient})
    assert verdict.error is not None and verdict.error.retryable is False


def test_a_refusal_outranks_another_failure() -> None:
    refusal = ApprovalRequiredError("no", code="source_deletion_refused", action="review it")
    rows = [ModelRunResult(n, "full", "search", errors=["x"]) for n in ("a", "b")]
    verdict = run_verdict(
        rows,
        skipped=[],
        failed_tests=["a"],
        failures={"a": _model_error(RetrievalBusyError("held")), "b": refusal},
    )
    assert verdict.outcome is Outcome.NEEDS_APPROVAL


@pytest.mark.parametrize(
    "cause",
    [
        ValueError(_SECRET),
        AdapterError(_SECRET),
        RetrievalError(_SECRET),
        ImportError(_SECRET),
        _model_error(ValueError(_SECRET)),
        _caused(RunError(f"could not start: {_SECRET}"), ValueError(_SECRET)),
        _during(RunError(f"could not start: {_SECRET}"), ValueError(_SECRET)),
        _caused(ConfigError(f"bad value {_SECRET}"), ValueError(_SECRET)),
    ],
    ids=lambda error: type(error).__name__,
)
@pytest.mark.parametrize("exit_code", [1, 2])
def test_text_stel_did_not_write_never_reaches_error(cause: Exception, exit_code: int) -> None:
    wrapped = click.ClickException(str(cause))
    wrapped.exit_code = exit_code
    verdict = classify(_caused(wrapped, cause), interrupted=False)
    assert _SECRET not in str(verdict.as_metadata())
    assert _SECRET not in str(classify(cause, interrupted=False).as_metadata())


def test_an_interrupt_outranks_the_error_it_caused() -> None:
    verdict = _classify(AdapterError("cancelled"), interrupted=True)
    assert verdict.outcome is Outcome.INTERRUPTED


@pytest.mark.parametrize("interrupted", [False, True])
def test_a_retained_writer_claim_says_to_look_at_it(interrupted: bool) -> None:
    """A signal can leave the BigQuery claim behind; the next run would be busy."""
    retained = WriterClaimRetainedError("claim retained", code="bigquery_writer_claim_retained")
    verdict = _classify(retained, interrupted=interrupted)
    assert verdict.outcome is (Outcome.INTERRUPTED if interrupted else Outcome.FAILED)
    assert verdict.error is not None
    assert verdict.error.code == "bigquery_writer_claim_retained"
    assert "writer-claim status" in verdict.error.action


def test_busy_is_retryable() -> None:
    busy = WarehouseBusyError("held", code="bigquery_writer_claimed", action="wait")
    verdict = _classify(busy)
    assert verdict.outcome is Outcome.BUSY
    assert verdict.error is not None and verdict.error.retryable is True


def test_a_long_list_of_failed_models_is_cut() -> None:
    rows = [ModelRunResult(f"m{n}", "full", "sql", errors=["x"]) for n in range(30)]
    verdict = run_verdict(rows, skipped=[], failed_tests=[], failures={})
    assert verdict.error is not None
    assert "m9 and 20 more" in verdict.error.message
    assert "m10" not in verdict.error.message


def test_a_warning_severity_keeps_the_message_for_the_artifact() -> None:
    result = TestResult("t", "m", None, "fail", "saw 'x'", artifact_message="1 value")
    (warned,) = _apply_severity([result], "warn")
    assert warned.message_for_artifact == "1 value"


def test_a_custom_test_that_does_not_import_is_named_by_type(tmp_path: Path) -> None:
    """Compile loads the module too, so this is one that broke since."""
    (tmp_path / "broken.py").write_text(f"raise RuntimeError({_SECRET!r})\n", encoding="utf-8")
    result = _python("m", "ref", cast(WarehouseAdapter, None), "broken", tmp_path)
    assert result.status == "fail"
    assert "RuntimeError" in result.message_for_artifact
    assert _SECRET not in result.message_for_artifact
    assert _SECRET in result.message


# --- replacing a file -------------------------------------------------------


def test_a_failed_replace_keeps_the_old_file_and_leaves_no_other(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "run_results.json"
    replace_text(target, "old")

    def refuse(_source: object, _target: object) -> None:
        raise OSError("a path nobody should see")

    monkeypatch.setattr(atomic_file.os, "replace", refuse)
    with pytest.raises(ArtifactWriteError) as error:
        replace_text(target, "new")

    assert target.read_text(encoding="utf-8") == "old"
    assert [p.name for p in tmp_path.iterdir()] == ["run_results.json"]
    assert "nobody" not in str(error.value)


def test_a_reader_never_sees_a_partial_file(tmp_path: Path) -> None:
    target = tmp_path / "run_results.json"
    texts = {letter * 200_000 for letter in "ab"}
    replace_text(target, "a" * 200_000)
    stop = threading.Event()
    seen: set[bool] = set()

    def read() -> None:
        while not stop.is_set():
            try:
                seen.add(target.read_text(encoding="utf-8") in texts)
            except PermissionError:  # Windows, at the instant of the move
                continue

    reader = threading.Thread(target=read)
    reader.start()
    try:
        for letter in "ab" * 20:
            replace_text(target, letter * 200_000)
    finally:
        stop.set()
        reader.join()
    assert seen == {True}


@pytest.mark.skipif(sys.platform != "win32", reason="an open file blocks a move on Windows only")
def test_a_reader_that_closes_in_time_does_not_fail_the_write(tmp_path: Path) -> None:
    target = tmp_path / "run_results.json"
    replace_text(target, "old")
    holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import sys, time; f = open(sys.argv[1]); print('ready', flush=True); time.sleep(0.5)",
            str(target),
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    with holder:
        assert holder.stdout is not None
        assert holder.stdout.readline().strip() == "ready"
        start = time.monotonic()
        replace_text(target, "new")
        assert time.monotonic() - start > 0.05  # it waited
    assert target.read_text(encoding="utf-8") == "new"


@pytest.mark.skipif(sys.platform != "win32", reason="an open file blocks a move on Windows only")
def test_a_reader_that_keeps_the_file_open_is_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(atomic_file, "_ATTEMPTS", 2)
    target = tmp_path / "run_results.json"
    replace_text(target, "old")
    with target.open(encoding="utf-8"), pytest.raises(ArtifactWriteError):
        replace_text(target, "new")
    assert target.read_text(encoding="utf-8") == "old"


def test_only_stels_own_temporary_names_are_recognized() -> None:
    assert temporary_target(f".manifest.json.{'a' * 32}.tmp") == "manifest.json"
    for name in ("manifest.json", ".manifest.json.tmp", f"x.{'a' * 32}.tmp"):
        assert temporary_target(name) is None
