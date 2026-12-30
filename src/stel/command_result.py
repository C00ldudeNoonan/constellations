"""One JSON result on every exit of a command with ``--json`` (ADR-0096, ALE-1265).

`Verdict` is what a command ended as: one of six outcomes, and an error an
orchestrator can act on without matching text. `ResultCommand` is the Click
command class that prints the result whatever ends the command: a bad option, a
project that does not load, a locked warehouse, a signal or a bug.

To give another command a result: declare it with ``cls=ResultCommand`` and
``empty_result=`` a function that returns its payload with no rows, and call
``result_session(ctx).finish(payload, exit_code=...)`` where it succeeds.

**What may be in `error`.** An orchestrator stores it for a long time, so
`message` holds only text stel wrote. An exception's own text is copied when
every exception in its chain is of a type listed in `_own_words`; anything else
is named by its type and the text stays on stderr. Python transforms, warehouse
clients and providers are never in that list. The name of an environment
variable is taken out of what is copied.

This module is imported by ``cli.py`` at startup, so it imports only Click and
light modules at the top, and the exception types it classifies inside the
functions that need them.
"""

from __future__ import annotations

import contextlib
import io
import json
import logging
import os
import re
import sys
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any

import click

from .exception_chain import exception_chain
from .interrupts import defer_interrupts, interrupt_on_termination, interruption_requested

if TYPE_CHECKING:
    from .config import ConfigError
    from .execution import ModelRunResult, RunError

log = logging.getLogger(__name__)

SOURCE_ROOT_ACTION = (
    "Make the source's folder available or correct its `path:`, then run the "
    "same command again."
)

_SESSION_KEY = "stel.result_session"
_MAX_NAMES = 10


class Outcome(StrEnum):
    SUCCESS = "success"
    FAILED = "failed"
    BUSY = "busy"
    NEEDS_APPROVAL = "needs_approval"
    INTERRUPTED = "interrupted"
    CONFIG_ERROR = "config_error"


@dataclass(frozen=True)
class ResultError:
    """Why a command did not succeed. `code` is stable; `message` is for a person."""

    code: str
    message: str
    #: Whether the same command may succeed if it is only run again. False when
    #: stel does not know.
    retryable: bool
    #: What a person should do.
    action: str


@dataclass(frozen=True)
class Verdict:
    outcome: Outcome
    error: ResultError | None

    def as_metadata(self) -> dict[str, Any]:
        error = self.error
        return {
            "outcome": self.outcome.value,
            "error": None
            if error is None
            else {
                "code": error.code,
                "message": error.message,
                "retryable": error.retryable,
                "action": error.action,
            },
        }


SUCCESS = Verdict(Outcome.SUCCESS, None)


def with_envelope(
    payload: dict[str, Any], *, invocation_id: str | None, verdict: Verdict
) -> dict[str, Any]:
    """`payload` with the metadata fields every contract command shares."""
    metadata = {**payload["metadata"], "invocation_id": invocation_id, **verdict.as_metadata()}
    return {**payload, "metadata": metadata}


# --- from an exception to a verdict -----------------------------------------


def classify(error: BaseException, *, interrupted: bool) -> Verdict:
    """The verdict for a command that `error` ended. By type, never by text."""
    # First, because a refused command line should not pay for the imports below.
    if isinstance(error, click.UsageError) and not interrupted:
        return Verdict(
            Outcome.CONFIG_ERROR,
            ResultError(
                "invalid_usage",
                _without_env_names(error.format_message()),
                False,
                "Correct the command line.",
            ),
        )
    from .adapters.errors import WarehouseBusyError
    from .execution import ApprovalRequiredError

    # The CLI wraps a failure in a ClickException to print it; the failure
    # itself is what has a type worth reading.
    cause = error
    if isinstance(error, click.ClickException) and error.__cause__ is not None:
        cause = error.__cause__
    if interrupted or isinstance(cause, KeyboardInterrupt | click.Abort):
        return _interrupted(cause)
    if isinstance(error, click.ClickException) and error.exit_code == 2:
        return Verdict(Outcome.CONFIG_ERROR, _config_error(cause))
    busy = _in_chain(cause, WarehouseBusyError)
    if busy is not None:
        return Verdict(Outcome.BUSY, ResultError(busy.code, str(busy), True, busy.action))
    if isinstance(cause, ApprovalRequiredError):
        return Verdict(
            Outcome.NEEDS_APPROVAL, ResultError(cause.code, str(cause), False, cause.action)
        )
    return Verdict(Outcome.FAILED, _failure(cause))


def refusal_verdict(error: RunError | ConfigError) -> Verdict:
    """What a run ends as when it raises `error`, for a plan that foresees it."""
    from .cli_services.context import CONFIG_ERRORS, ConfigClickError

    if not isinstance(error, CONFIG_ERRORS):
        return classify(error, interrupted=False)
    # The class is what gives a configuration error its exit code, 2.
    wrapped = ConfigClickError(str(error))
    wrapped.__cause__ = error
    return classify(wrapped, interrupted=False)


def run_verdict(
    results: Sequence[ModelRunResult],
    *,
    skipped: Sequence[str],
    failed_tests: Sequence[str],
    failures: Mapping[str, Exception],
) -> Verdict:
    """The verdict for a run that reached its end.

    `failed_tests` names the model of each failed test. `failures` holds what
    each failed model raised; a model can also fail without raising.
    """
    from .execution import ApprovalRequiredError

    # A refusal outranks any other failure: no retry finishes the run until a
    # person has answered it.
    refusals = [e for e in failures.values() if isinstance(e, ApprovalRequiredError)]
    if refusals:
        return Verdict(
            Outcome.NEEDS_APPROVAL,
            ResultError(
                refusals[0].code,
                "\n".join(str(refusal) for refusal in refusals),
                False,
                "\n".join(refusal.action for refusal in refusals),
            ),
        )
    failed = [result.model_name for result in results if result.errors]
    if failed:
        # A retry helps only if it would help every model that failed.
        retryable = not failed_tests and all(
            name in failures and _is_retryable(failures[name]) for name in failed
        )
        return Verdict(
            Outcome.FAILED,
            ResultError(
                "model_failed",
                f"{len(failed)} model(s) failed: {_names(failed)}.",
                retryable,
                "Read `errors` on each failed row of this result.",
            ),
        )
    if failed_tests:
        return Verdict(
            Outcome.FAILED,
            ResultError(
                "test_failed",
                f"{len(failed_tests)} test(s) failed on: "
                f"{_names(list(dict.fromkeys(failed_tests)))}.",
                False,
                "Read `tests` on each failed row of this result.",
            ),
        )
    if skipped:
        return Verdict(
            Outcome.FAILED,
            ResultError(
                "model_skipped",
                f"{len(skipped)} model(s) were skipped: {_names(skipped)}.",
                False,
                "Fix the model they depend on, then run the same command again.",
            ),
        )
    return SUCCESS


def _names(names: Sequence[str]) -> str:
    shown = ", ".join(names[:_MAX_NAMES])
    hidden = len(names) - _MAX_NAMES
    return f"{shown} and {hidden} more" if hidden > 0 else shown


def _interrupted(cause: BaseException) -> Verdict:
    from .adapters.errors import WriterClaimRetainedError

    action = (
        "Run the same command again. stel resumes from its own state, so finished "
        "models are not repeated unless they are `full`."
    )
    retained = _in_chain(cause, WriterClaimRetainedError)
    if retained is not None:
        # The signal was honored, but the next run will find the claim.
        return Verdict(
            Outcome.INTERRUPTED,
            ResultError(
                retained.code, str(retained), False, "Run `stel writer-claim status` first."
            ),
        )
    return Verdict(
        Outcome.INTERRUPTED,
        ResultError("interrupted", "Stopped by a signal before it finished.", False, action),
    )


def _config_error(cause: BaseException) -> ResultError:
    from .config import ConfigError
    from .dag import SelectionError
    from .optional_dependencies import OptionalDependencyError
    from .profile import ProfileError

    codes: tuple[tuple[type[Exception], str, str], ...] = (
        (OptionalDependencyError, "missing_dependency", "Install the extra stel names."),
        (SelectionError, "invalid_selection", "Correct --select, --exclude or --state."),
        (ProfileError, "invalid_profile", "Fix the profile, then run the command again."),
        (ConfigError, "invalid_project", "Fix the project, then run the command again."),
    )
    code, action = next(
        ((code, action) for kind, code, action in codes if isinstance(cause, kind)),
        ("invalid_configuration", "Fix the project or profile, then run the command again."),
    )
    return ResultError(code, _message(cause, "The project or profile is not valid"), False, action)


def _failure(cause: BaseException) -> ResultError:
    from .adapters import AdapterError
    from .adapters.errors import CodedAdapterError, WriterClaimRetainedError
    from .atomic_file import ArtifactWriteError
    from .credentials import CredentialResolutionError
    from .execution import RunError
    from .execution.contracts import SourceRootUnavailable
    from .plan import PlanError
    from .sources import SourceError, SourceRootError

    see_stderr = "Read this command's stderr, fix the cause, then run it again."
    if isinstance(cause, ArtifactWriteError):
        return ResultError(
            "artifact_write_failed",
            str(cause),
            False,
            "Close whatever has the file under `target/` open, or make the folder writable.",
        )
    if isinstance(cause, CredentialResolutionError):
        return ResultError(
            "credential_not_set",
            "A credential the profile refers to is not set in the environment.",
            False,
            "Set it where the command runs.",
        )
    retained = _in_chain(cause, WriterClaimRetainedError)
    if retained is not None:
        return ResultError(
            retained.code, str(retained), False, "Run `stel writer-claim status` first."
        )
    if isinstance(cause, SourceRootUnavailable | SourceRootError):
        # The second is from `source freshness`, which reads a source outside a
        # run. Not retryable: stel cannot tell a drive that will come back from a
        # folder that was renamed.
        return ResultError(cause.code, str(cause), False, SOURCE_ROOT_ACTION)
    if isinstance(cause, SourceError):
        return ResultError(
            "source_unreadable", _message(cause, "A source could not be read"), False, see_stderr
        )
    if isinstance(cause, RunError) and cause.model_name is not None:
        return ResultError(
            "model_failed",
            f"1 model(s) failed: {cause.model_name}.",
            _is_retryable(cause),
            see_stderr,
        )
    code = "internal_error"
    if isinstance(cause, CodedAdapterError):
        code = cause.code
    elif isinstance(cause, AdapterError):
        code = "warehouse_error"
    elif isinstance(cause, RunError | PlanError):
        code = "command_refused"
    return ResultError(
        code, _message(cause, "The command failed"), _is_retryable(cause), see_stderr
    )


def _in_chain[E: BaseException](error: BaseException, kind: type[E]) -> E | None:
    return next((link for link in exception_chain(error) if isinstance(link, kind)), None)


def _is_retryable(error: BaseException) -> bool:
    """True only where the failure's own type says that waiting helps."""
    from .providers import ProviderBatchError, ProviderRequestError
    from .retrieval import RetrievalBusyError, ServingBusyError

    # The nearest one decides: it is what the stage gave up on.
    for link in exception_chain(error):
        if isinstance(link, ProviderRequestError | ProviderBatchError):
            return link.retryable
        if isinstance(link, RetrievalBusyError | ServingBusyError):
            return True
    return False


def _message(error: BaseException, fallback: str) -> str:
    if all(_own_words(link) for link in exception_chain(error)):
        return _without_env_names(str(error))
    return f"{fallback} [{type(error).__name__}]. The detail is on stderr."


def _own_words(error: BaseException) -> bool:
    """Whether stel wrote this exception's text, from names and settings only."""
    from .adapters import AdapterConfigError, LegacyWarehouseNamesError
    from .adapters.errors import CodedAdapterError
    from .config import ConfigError
    from .dag import DAGError, SelectionError
    from .execution import RunError
    from .manifest import StateError
    from .optional_dependencies import OptionalDependencyError
    from .plan import PlanError
    from .profile import ProfileError
    from .providers import ProviderError
    from .test_specs import TestSpecError

    if isinstance(error, ProviderError):
        return error.safe_for_display
    if isinstance(error, RunError):
        return error.model_name is None
    if isinstance(error, OptionalDependencyError):
        return True
    if isinstance(error, ImportError):
        # The interpreter names the module it did not find. One raised by hand,
        # which can say anything, has no name.
        return error.name is not None
    return isinstance(
        error,
        AdapterConfigError
        | CodedAdapterError
        | ConfigError
        | DAGError
        | LegacyWarehouseNamesError
        | PlanError
        | ProfileError
        | SelectionError
        | StateError
        | TestSpecError,
    )


_ENV_VAR_CALL = re.compile(r"env_var\([^)]*\)")
_ENV_NAME = re.compile(r"\$?\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+\b")


def _without_env_names(text: str) -> str:
    """A profile error may say which variable is unset. That name can be a
    credential's, which AGENTS.md keeps out of artifacts; stderr still has it."""
    return _ENV_NAME.sub("<variable>", _ENV_VAR_CALL.sub("env_var(...)", text))


# --- printing it ------------------------------------------------------------


@dataclass
class ResultSession:
    """One invocation's result, from its first line to the document it prints."""

    empty_result: Callable[[], dict[str, Any]]
    prints: bool
    invocation_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    #: Set by a command that can say more about a failure than an empty payload:
    #: which rows finished, or a file to replace.
    on_failure: Callable[[Verdict], dict[str, Any]] | None = None
    _finished: tuple[dict[str, Any], int] | None = None

    def finish(self, payload: dict[str, Any], *, exit_code: int) -> None:
        """Record the result. From here on a signal no longer changes it."""
        self._finished = (payload, exit_code)

    @property
    def finished(self) -> tuple[dict[str, Any], int] | None:
        return self._finished

    def failure(self, verdict: Verdict) -> dict[str, Any]:
        if self.on_failure is not None:
            try:
                return self.on_failure(verdict)
            except Exception as error:
                # An error boundary: failing to describe a failure in full must
                # not cost the caller the result.
                log.warning("could not report the finished rows [%s]", type(error).__name__)
        return with_envelope(
            self.empty_result(), invocation_id=self.invocation_id, verdict=verdict
        )


def result_session(ctx: click.Context) -> ResultSession:
    return ctx.meta[_SESSION_KEY]


class ResultCommand(click.Command):
    """A command that prints exactly one JSON document under ``--json``.

    ``empty_result`` receives the flags in use, because ``plan --pending`` has
    another payload than ``plan``. The exception that ended the command is
    raised again after the result is printed, so stderr and the exit code are
    what they are without ``--json``.
    """

    def __init__(
        self,
        *args: Any,
        empty_result: Callable[[frozenset[str]], dict[str, Any]],
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._empty_result = empty_result

    def make_context(
        self,
        info_name: str | None,
        args: list[str],
        parent: click.Context | None = None,
        **extra: Any,
    ) -> click.Context:
        given = list(args)  # Click consumes `args`
        try:
            return super().make_context(info_name, args, parent=parent, **extra)
        except click.UsageError as error:
            self.report_usage_error(given, error)
            raise

    def report_usage_error(self, args: Sequence[str], error: click.UsageError) -> None:
        """The result for a command line that Click refused, if it asked for JSON."""
        if "--json" not in args:
            return
        session = ResultSession(lambda: self._empty_result(frozenset(args)), prints=True)
        _print(session.failure(classify(error, interrupted=False)))

    def invoke(self, ctx: click.Context) -> Any:
        flags = frozenset(
            f"--{name.replace('_', '-')}" for name, value in ctx.params.items() if value is True
        )
        session = ResultSession(
            lambda: self._empty_result(flags),
            # A watch loop has no end to report; its output is for a person.
            prints=bool(ctx.params.get("json_output")) and not ctx.params.get("watch"),
        )
        ctx.meta[_SESSION_KEY] = session
        with interrupt_on_termination():
            return self._invoke(ctx, session)

    def _invoke(self, ctx: click.Context, session: ResultSession) -> Any:
        try:
            with _stdout_reserved() if session.prints else contextlib.nullcontext():
                value = super().invoke(ctx)
        except click.exceptions.Exit:
            _print_finished(session)
            raise
        except BaseException as error:
            if session.finished is not None and not session.prints:
                raise  # Only the table was still being printed; the result stands.
            if session.finished is not None and isinstance(error, KeyboardInterrupt):
                # The work was done and recorded before the signal arrived.
                raise click.exceptions.Exit(_print_finished(session)) from None
            if session.prints or session.on_failure is not None:
                _report_failure(session, error)
            if isinstance(error, SystemExit):
                raise click.exceptions.Exit(1) from error
            if isinstance(error, OSError) and _is_artifact_error(error):
                raise click.ClickException(str(error)) from error
            raise
        _print_finished(session)
        return value


class ResultGroup(click.Group):
    """A group above a `ResultCommand`: the root, `source`, `transcripts`. It
    refuses its own options, such as a ``--project-dir`` that does not exist,
    before the command they were meant for is reached."""

    def make_context(
        self,
        info_name: str | None,
        args: list[str],
        parent: click.Context | None = None,
        **extra: Any,
    ) -> click.Context:
        given = list(args)
        try:
            return super().make_context(info_name, args, parent=parent, **extra)
        except click.UsageError as error:
            command = _named_command(self, given)
            if isinstance(command, ResultCommand):
                command.report_usage_error(given, error)
            raise


def _named_command(group: click.Group, args: Sequence[str]) -> click.Command | None:
    """The command `args` name under `group`, through any group between them."""
    for position, arg in enumerate(args):
        command = group.commands.get(arg)
        if isinstance(command, click.Group):
            return _named_command(command, args[position + 1 :])
        if command is not None:
            return command
    return None


def _is_artifact_error(error: OSError) -> bool:
    from .atomic_file import ArtifactWriteError

    return isinstance(error, ArtifactWriteError)


def _report_failure(session: ResultSession, error: BaseException) -> None:
    with defer_interrupts():
        verdict = classify(error, interrupted=interruption_requested())
        payload = session.failure(verdict)
        if session.prints:
            _print(payload)


def _print_finished(session: ResultSession) -> int:
    """Print the recorded result, if there is one, and return its exit code."""
    if session.finished is None:
        return 0
    payload, exit_code = session.finished
    if session.prints:
        with defer_interrupts():
            _print(payload)
    return exit_code


def _print(payload: dict[str, Any]) -> None:
    click.echo(json.dumps(payload, indent=2))


@contextlib.contextmanager
def _stdout_reserved() -> Iterator[None]:
    """Send everything else that is written to stdout to stderr.

    A transform may `print`, and a program it starts inherits the descriptor, so
    both the Python stream and descriptor 1 are redirected. A test runner's
    stdout has no descriptor, and then only the stream is.
    """
    # Redirected already, by a test runner or an embedding program: then leave
    # the process's own descriptor alone.
    saved = _point_stdout_at_stderr() if sys.stdout is sys.__stdout__ else None
    with contextlib.redirect_stdout(sys.stderr):
        try:
            yield
        finally:
            sys.stderr.flush()
            if saved is not None:
                os.dup2(saved, 1)
                os.close(saved)


def _point_stdout_at_stderr() -> int | None:
    real = sys.__stdout__
    if real is None or sys.__stderr__ is None:
        return None
    try:
        if real.fileno() != 1:
            return None
        real.flush()
        saved = os.dup(1)
        os.dup2(sys.__stderr__.fileno(), 1)
    except (OSError, io.UnsupportedOperation):
        return None
    return saved
