"""The ``stel`` command line: Click commands and their error boundary.

Imports are deferred into command bodies by design (issue #818, ALE-790). A
command pays for what it uses: ``stel --version``, ``stel --help`` and shell
completion load only Click and the few light modules imported below, never the
runner, compiler, warehouse adapters or a dataframe library, which cost
seconds. Keep it that way:

* A new command imports its dependencies inside its own body, or inside a
  helper that only that command calls. Do not add a module-level
  ``from .runner import ...`` (or any import that reaches polars, pyarrow,
  duckdb, numpy, jinja2, the compiler or the adapters) to this file.
* A name used only in a signature is imported under ``TYPE_CHECKING``;
  ``from __future__ import annotations`` keeps it from being evaluated.
* A Click option declaration runs at import, so a constant it needs (a choice
  list, a default) is duplicated below as a literal rather than imported from
  a module that loads the heavy stack. ``tests/test_cli_literals.py`` pins each
  literal to its source of truth.
* ``tests/test_cli_import_budget.py`` runs each entry point in a subprocess and
  fails when a forbidden module is in ``sys.modules`` afterwards.

An import error in one command's dependencies therefore surfaces when that
command runs, not at startup.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict, cast

import click

from ._distribution import distribution_version
from .command_result import SUCCESS, ResultCommand, ResultGroup, result_session, with_envelope
from .interrupts import interrupt_on_termination
from .logging_setup import (
    configure_diagnostics_file,
    configure_verbose_logging,
    diagnostics_file_written,
    resolve_diagnostics_file,
    resolve_verbosity,
)
from .optional_dependencies import OptionalDependencyError
from .progress import OutputLevel, configure_progress, get_reporter
from .synth import (
    generate_arxiv_papers,
    generate_invoice_pdfs,
    generate_invoice_texts,
    generate_invoices,
    generate_posts,
    generate_product_pages,
    generate_support_emails,
    generate_support_tickets,
)
from .table_layout import column_width

if TYPE_CHECKING:
    from .adapters import AdapterError
    from .adapters.bigquery import BigQueryAdapter
    from .checks import TestResult
    from .cli_services.revoke import RevokeRun
    from .cli_services.share import OrgPolicyOptions
    from .cli_services.share import Preview as SharePreview
    from .command_result import Verdict
    from .concept_cloud import ConceptCloudExport
    from .config.model import ModelConfig
    from .config.project import ProjectConfig
    from .config.source import SourceConfig
    from .cost_guard import CostConfirmation, CostProjection
    from .runner import BuildResult, ModelRunResult, RunError
    from .search import SearchFilter, SearchResult
    from .sharing.credentials import CredentialFinding
    from .sharing.evaluate import ShareVerdict
    from .sharing.intake import SessionWithdrawalReview, SubmissionReview, WithdrawalReview
    from .sharing.session_facts import SessionFacts
    from .sharing.submission import ClearedFindings, StatedFacts

# Click declarations run at import, so these constants are literals here rather
# than imports from modules that load the heavy stack. Each is pinned to its
# source of truth in tests/test_cli_literals.py.
_SEARCH_MODES = ["vector", "text", "hybrid"]
_DEFAULT_SEARCH_MODE = "hybrid"
_SEARCH_FILTER_OPERATORS = [
    "eq",
    "ne",
    "lt",
    "le",
    "gt",
    "ge",
    "in",
    "array_contains_any",
]
_GRAPH_FORMATS = ("jsonl", "jsonld", "turtle", "graphiti")
_DEFAULT_MIN_EVIDENCE = 3
_DEFAULT_MIN_PEOPLE = 3
_MAX_CONTEXT_TIMEOUT_SECONDS = 600.0
_DEFAULT_CONTEXT_TIMEOUT_SECONDS = 30.0


def _context_override(
    name: str,
    *,
    resolve_path: bool = False,
) -> Callable[[click.Context, click.Parameter, Any], Any]:
    def callback(
        ctx: click.Context,
        _param: click.Parameter,
        value: Any,
    ) -> Any:
        if value is not None:
            ctx.ensure_object(dict)
            ctx.obj[name] = value.resolve() if resolve_path else value
        return value

    return callback


def _verbose_option(command: Callable[..., Any]) -> Callable[..., Any]:
    """``-v`` for progress output. Enables per-source discovery lines,
    per-model start/finish lines, and a live progress bar on a TTY (non-TTY
    stderr gets plain log lines instead). Also honored via ``STEL_VERBOSE``.
    Extra ``v``s are silently capped — verbose is always INFO-level; the flag
    intentionally does not expose DEBUG.

    ``--diagnostics-file`` travels with it: the one place the native detail
    behind a sanitized failure may be written, and only because the operator
    named it (issue #590, ADR-0012). Also honored via ``STEL_DIAGNOSTICS_FILE``.
    """
    command = click.option(
        "--diagnostics-file",
        "diagnostics_file",
        type=click.Path(dir_okay=False, writable=True, path_type=Path),
        default=None,
        help=(
            "Append the native exception and traceback behind any sanitized "
            "failure to this file, which is created owner-readable only. "
            "Nothing else changes: the CLI, run_results.json and the logs stay "
            "sanitized. Also honored via STEL_DIAGNOSTICS_FILE."
        ),
    )(command)
    return click.option(
        "-v",
        "--verbose",
        "verbose",
        count=True,
        help=(
            "Enable progress output: per-source discovery, per-model "
            "start/finish, and a TTY progress bar. Also honored via "
            "STEL_VERBOSE=1."
        ),
    )(command)


def _configure_output(
    verbose_count: int,
    *,
    diagnostics_file: Path | None,
    bars_safe: bool = True,
    json_output: bool = False,
) -> None:
    """Pick the output level for this invocation and install its channels.

    ``--json`` is the machine path, so it goes quiet: the payload on stdout is
    the whole output, and a caller who wants narration alongside it can add
    ``-v`` for the log channel on stderr. Otherwise the default is the running
    ledger (issue #404) and ``-v`` layers detail on top of it — discovery lines,
    progress bars on a TTY, and the forwarded INFO log.

    On a TTY with bars live the log handler is routed through the reporter so
    records defer past a bar instead of writing over it (issue #403).
    ``bars_safe=False`` (``run --threads N`` over multiple models) drops the
    bars: each model would open its own ``click.progressbar`` on the one stderr
    and their redraws would interleave. INFO records are emitted atomically
    under the logging lock, so parallel models stay individually intact."""
    verbosity = resolve_verbosity(verbose_count)
    if json_output:
        level = OutputLevel.QUIET
    elif verbosity > 0:
        level = OutputLevel.VERBOSE
    else:
        level = OutputLevel.NORMAL
    bars = configure_progress(level, bars_safe=bars_safe)
    configure_verbose_logging(
        verbosity, reporter=get_reporter() if bars else None
    )
    path = resolve_diagnostics_file(diagnostics_file)
    if path is not None:
        source = (
            "--diagnostics-file" if diagnostics_file is not None else "STEL_DIAGNOSTICS_FILE"
        )
        _require_writable_diagnostics_path(path, source=source)
    configure_diagnostics_file(path)


def _require_writable_diagnostics_path(path: Path, *, source: str) -> None:
    """Refuse a destination that cannot be written before the run starts.

    The flag is validated by Click; the environment variable is not, and the
    first write happens while a failure is being handled, so a run that fails
    and then cannot record why has paid twice. A symlink is refused too: the
    handler opens without following one, and a swap between check and open
    should fail rather than redirect the native detail.
    """
    if path.is_symlink():
        reason = "it is a symbolic link"
    elif path.is_dir():
        reason = "it is a directory"
    elif path.exists():
        reason = None if os.access(path, os.W_OK) else "the file is not writable"
    elif not path.parent.is_dir():
        reason = "its directory does not exist"
    elif not os.access(path.parent, os.W_OK):
        reason = "its directory is not writable"
    else:
        reason = None
    if reason is not None:
        raise click.UsageError(f"{source}: cannot write {path}: {reason}.")


def _run_failure(error: RunError | AdapterError) -> click.ClickException:
    """The failure as the operator sees it.

    The message is already artifact-safe; when the native detail it leaves out
    was written to the diagnostics file, say where, since the message is
    otherwise a failure that names its own opacity and stops (issue #590).
    """
    message = str(error)
    written = diagnostics_file_written()
    if written is not None:
        message = f"{message}\nNative error detail was written to {written}"
    return click.ClickException(message)


def _note_diagnostics() -> None:
    """After a run finished, point at the diagnostics file if anything reached it.

    A model that fails inside a run is recorded on its result rather than
    raised, so the table's `ERROR:` line is as sanitized as a `RunError`
    message and needs the same pointer. On stderr, so a `--json` run keeps
    stdout a single payload.
    """
    written = diagnostics_file_written()
    if written is not None:
        click.echo(f"Native error detail was written to {written}", err=True)


def _project_context_options(command: Callable[..., Any]) -> Callable[..., Any]:
    """Allow dbt-style global options after a project-aware subcommand."""
    command = click.option(
        "--target",
        default=None,
        expose_value=False,
        callback=_context_override("target"),
        help="Target name within the active profile.",
    )(command)
    command = click.option(
        "--profiles-dir",
        type=click.Path(exists=True, file_okay=False, path_type=Path),
        default=None,
        expose_value=False,
        callback=_context_override("profiles_dir", resolve_path=True),
        help="Directory containing profiles.yml. Overrides discovery.",
    )(command)
    command = click.option(
        "--project-dir",
        type=click.Path(exists=True, file_okay=False, path_type=Path),
        default=None,
        expose_value=False,
        callback=_context_override("project_dir", resolve_path=True),
        help="Path to the stel project (where stel_project.yml lives).",
    )(command)
    return command


@click.group(cls=ResultGroup)
@click.option(
    "--project-dir",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=Path.cwd,
    help="Path to the stel project (where stel_project.yml lives).",
)
@click.option(
    "--profiles-dir",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
    help="Directory containing profiles.yml. Overrides discovery.",
)
@click.option("--target", default=None, help="Target name within the active profile.")
@click.version_option(
    version=distribution_version(),
    prog_name="stel",
    message="%(prog)s %(version)s",
)
@click.pass_context
def cli(
    ctx: click.Context,
    project_dir: Path,
    profiles_dir: Path | None,
    target: str | None,
) -> None:
    ctx.ensure_object(dict)
    ctx.obj["project_dir"] = project_dir.resolve()
    ctx.obj["profiles_dir"] = profiles_dir.resolve() if profiles_dir else None
    ctx.obj["target"] = target


@cli.command()
@_project_context_options
@click.option(
    "--check-models",
    is_flag=True,
    default=False,
    help=(
        "Also check that every model a transform will load (each NLP route's "
        "spaCy model) is installed and reports the expected language, without "
        "loading it. Imports the optional extras plain compile does not."
    ),
)
@click.pass_context
def compile(ctx: click.Context, check_models: bool) -> None:
    """Parse YAML, validate DAG, write target/manifest.json."""
    from .adapters import create_adapter
    from .cli_services.context import (
        CONFIG_ERRORS as _CONFIG_ERRORS,
    )
    from .cli_services.context import (
        ConfigClickError,
    )
    from .cli_services.context import (
        load_project_or_click as _load,
    )
    from .compiler import (
        validate_project_contract,
        validate_sql_model_statements,
        validate_warehouse_capabilities,
    )
    from .manifest import write_manifest
    from .profile import resolve_profile, validate_inference_dependencies
    project_dir: Path = ctx.obj["project_dir"]
    profiles_dir = ctx.obj["profiles_dir"]
    target = ctx.obj["target"]
    project, sources, models = _load(project_dir)
    try:
        dag = validate_project_contract(project, sources, models, project_dir)
        resolved = resolve_profile(
            project, project_dir, target=target, profiles_dir=profiles_dir
        )
        validate_inference_dependencies(models, project, resolved)
        adapter = create_adapter(resolved.warehouse, project_dir=project_dir)
        validate_warehouse_capabilities(models, adapter)
        validate_sql_model_statements(
            models, adapter, project_dir, resolved.target_name
        )
        manifest_path = write_manifest(
            project_dir, target=target, profiles_dir=profiles_dir
        )
    except _CONFIG_ERRORS as e:
        raise ConfigClickError(str(e)) from e

    click.echo(f"Project: {project.name} v{project.version}")
    click.echo(f"  Sources: {len(sources)}")
    click.echo(f"  Models:  {len(models)}")
    click.echo("")
    click.echo("Execution order:")
    for i, name in enumerate(dag.execution_order(), 1):
        click.echo(f"  {i}. {name}")
    click.echo("")
    click.echo(f"Wrote {manifest_path.relative_to(project_dir)}")

    # Surface backend-related warnings (e.g. a missing LLM credential).
    for warning in _compile_warnings(project, models, project_dir, target, profiles_dir):
        click.echo(f"warning: {warning}", err=True)

    if check_models:
        _check_models_preflight(models, project_dir)


def _check_models_preflight(models: list[ModelConfig], project_dir: Path) -> None:
    """Ask each transform's `check_models` hook whether the models it will load
    are installed (issue #1030, ALE-801). Explicit only: a hook may import an
    optional extra, which plain compile must never do. Nothing is installed;
    a missing model is reported with the command that installs it."""
    from .cli_services.context import ConfigClickError
    from .transforms.runner import transform_model_checks

    click.echo("")
    click.echo("Model preflight:")
    problems = 0
    checked = 0
    for model in models:
        transform = model.transform
        if transform is None or transform.type != "python" or transform.module is None:
            continue
        for check in transform_model_checks(
            transform.module, project_dir, transform.options
        ):
            checked += 1
            line = f"model '{model.name}' {check.subject}"
            click.echo(f"  {check.status:<9} {line}: {check.detail}")
            if check.status == "problem":
                problems += 1
    if checked == 0:
        click.echo("  no transform declares a model to check")
    if problems:
        raise ConfigClickError(
            f"{problems} model(s) not ready; each line marked 'problem' "
            "under Model preflight says how to fix it"
        )


def _compile_warnings(
    project: ProjectConfig,
    models: list[ModelConfig],
    project_dir: Path,
    target: str | None,
    profiles_dir: Path | None,
) -> list[str]:
    from .credentials import CredentialReference, CredentialReferenceError
    from .profile import ProfileError, resolve_llm_options, resolve_profile
    from .providers import get_inference_provider
    out: list[str] = []
    uses_llm = any(
        (
            model.extraction is not None
            and (
                model.extraction.backend or project.extraction.default_backend
            )
            == "llm"
        )
        or (model.transform is not None and model.transform.uses_llm)
        for model in models
    )

    if uses_llm:
        try:
            resolved = resolve_profile(
                project, project_dir, target=target, profiles_dir=profiles_dir
            )
        except ProfileError:
            return out

        missing: set[str] = set()
        for model in models:
            if model.extraction is not None and (
                model.extraction.backend or project.extraction.default_backend
            ) == "llm":
                options = resolve_llm_options(model.extraction.options, resolved)
            elif model.transform is not None and model.transform.uses_llm:
                options = resolve_llm_options({}, resolved)
            else:
                continue
            provider = get_inference_provider(str(options["provider"]))
            if options.get("batch") and not options.get("cache_path"):
                out.append(
                    f"Model '{model.name}' uses batch extraction without "
                    "llm.cache_path; interrupted batch jobs cannot be resumed "
                    "and completed responses are not cached."
                )
            env_value = options.get("api_key_env") or provider.default_credential_env
            if env_value is None:
                if not provider.requires_credentials:
                    continue
                out.append(
                    f"Inference provider '{provider.name()}' requires credentials; "
                    "configure llm.api_key_env in profiles.yml."
                )
                continue
            try:
                reference = (
                    env_value
                    if isinstance(env_value, CredentialReference)
                    else CredentialReference.from_env_name(env_value)
                )
            except (TypeError, CredentialReferenceError):
                missing.add(provider.name())
                continue
            if not reference.is_available():
                missing.add(provider.name())

        for provider_name in sorted(missing):
            out.append(
                f"Inference provider '{provider_name}' credential environment "
                "variable is not set; models using LLM inference will fail at "
                "run time."
            )

    return out


Seeder = Callable[[int, Path, int], list[Path]]


_SEEDERS_BY_BACKEND: dict[str, Seeder] = {
    "json": generate_invoices,
    "markdown": generate_posts,
    "llm": generate_invoice_texts,
    "pdf": generate_invoice_pdfs,
    "html": generate_product_pages,
    "email": generate_support_emails,
}

_SEEDERS_BY_TYPE: dict[str, Seeder] = {
    "invoices": generate_invoices,
    "posts": generate_posts,
    "invoice_texts": generate_invoice_texts,
    "invoice_pdfs": generate_invoice_pdfs,
    "product_pages": generate_product_pages,
    "tickets": generate_support_tickets,
    "emails": generate_support_emails,
    "arxiv": generate_arxiv_papers,
}


_AVAILABLE_TEMPLATES = ("json", "pdf", "markdown", "html", "demo", "personal", "group")
_TEMPLATED_SUFFIXES = frozenset({".yml", ".yaml", ".md", ".py", ".sql"})
_TEMPLATES_ROOT = Path(__file__).parent / "templates"
# Importing a template's transform module (a test does; so can a user poking
# at an installed package) leaves bytecode beside it. It is not part of the
# template, is not text, and must not land in a new project.
_TEMPLATE_IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo")


@cli.command()
@click.argument("path")
@click.option(
    "--template",
    "template",
    type=click.Choice(_AVAILABLE_TEMPLATES, case_sensitive=False),
    default="json",
    show_default=True,
    help=(
        "Which backend to scaffold for, `demo` for a complete offline "
        "project with its own documents, `personal` for a local search "
        "store over your own notes folder, or `group` for a store over the notes "
        "people share with their group."
    ),
)
def init(path: str, template: str) -> None:
    """Scaffold a new stel project in a new folder at PATH.

    The project is named after the folder: `stel init work/acme` creates
    ./work/acme/ and names the project `acme`.
    """
    # Lexical, so the name is the folder the user typed: `Path.resolve()` would
    # follow a symlinked parent and report a different path back.
    target = Path(os.path.abspath(path))
    name = target.name
    if target.exists():
        raise click.ClickException(f"{target} already exists")

    template_dir = _TEMPLATES_ROOT / template
    if not template_dir.is_dir():
        raise click.ClickException(f"Template directory missing: {template_dir}")

    shutil.copytree(template_dir, target, ignore=_TEMPLATE_IGNORE)
    for gitkeep in target.rglob(".gitkeep"):
        gitkeep.unlink()

    # Every text file a template ships may name the project: its config, its
    # README, and transforms that record `model.<project>.<name>` provenance.
    for file in sorted(target.rglob("*")):
        if file.suffix not in _TEMPLATED_SUFFIXES or not file.is_file():
            continue
        text = file.read_text(encoding="utf-8")
        if "__PROJECT_NAME__" in text:
            file.write_text(text.replace("__PROJECT_NAME__", name), encoding="utf-8")

    click.echo(f"Created stel project at {target} (template: {template})")
    click.echo("")
    click.echo("Next:")
    click.echo(f"  cd {path}")
    if template == "demo":
        click.echo("  stel build")
        click.echo("  # then follow README.md: search, incremental rebuilds, the star map, MCP")
        return
    if template == "personal":
        click.echo("  # put your markdown notes in ./notes/ (two samples are there already)")
        click.echo("  stel run")
        click.echo('  stel search --model notes_search --query "drafts" --mode text')
        click.echo("  # then follow README.md: serving it to an agent, and what embedding sends")
        return
    if template == "group":
        click.echo("  # read README.md first: it says what sharing does not protect against")
        click.echo("  # change the group in sharing.yml, then accept a share:")
        click.echo("  stel intake FILE --from SUBJECT --target local")
        click.echo("  stel run")
        return
    if template == "json":
        click.echo("  uv run stel seed --count 20")
    else:
        click.echo(
            f"  # drop your {template} files into ./data/, "
            "or `stel seed --count 20` for synthetic data"
        )
    click.echo("  uv run stel run")
    click.echo("  uv run stel test")


@cli.command()
@click.argument("model_name")
@click.option("--limit", default=10, show_default=True, help="Number of rows to show.")
@_project_context_options
@click.pass_context
def show(ctx: click.Context, model_name: str, limit: int) -> None:
    """Pretty-print rows from a materialized model table."""
    from .adapters import AdapterError, create_adapter
    from .cli_services.context import ConfigClickError
    from .cli_services.context import load_project_or_click as _load
    from .profile import ProfileError, resolve_profile
    project_dir: Path = ctx.obj["project_dir"]
    profiles_dir = ctx.obj["profiles_dir"]
    target = ctx.obj["target"]
    project, _, models = _load(project_dir)
    selected_model = next((model for model in models if model.name == model_name), None)
    if selected_model is not None and selected_model.search is not None:
        raise click.ClickException(
            f"Search resource '{model_name}' has no warehouse relation. Inspect its "
            "serving_resource descriptor in target/manifest.json or query it with "
            "`stel search`."
        )
    try:
        resolved = resolve_profile(
            project, project_dir, target=target, profiles_dir=profiles_dir
        )
    except ProfileError as e:
        raise ConfigClickError(str(e)) from e

    try:
        with create_adapter(resolved.warehouse, project_dir=project_dir) as adapter:
            tables = adapter.list_tables()
            if model_name not in tables:
                raise click.ClickException(
                    f"Table '{model_name}' not found in the "
                    f"{adapter.adapter_type()} target. "
                    f"Run `stel run` first. Available: {tables or '(none)'}"
                )
            df = adapter.read_table(model_name, limit=limit)
    except AdapterError as e:
        raise click.ClickException(str(e)) from e

    stdout = click.get_text_stream("stdout")
    click.echo(_safe_console_text(str(df), stdout), file=stdout)


@cli.command("search")
@click.option("--model", "model_name", required=True, help="Search-index model name.")
@click.option("--query", default=None, help="Query text for text or embedded search.")
@click.option(
    "--mode",
    type=click.Choice(_SEARCH_MODES, case_sensitive=False),
    default=_DEFAULT_SEARCH_MODE,
    show_default=True,
)
@click.option("--limit", type=click.IntRange(1, 1000), default=10, show_default=True)
@click.option(
    "--candidate-limit",
    type=click.IntRange(1, 1000),
    default=None,
    help="Candidates requested per retrieval mode before fusion.",
)
@click.option(
    "--max-chunks-per-document",
    type=click.IntRange(min=1),
    default=None,
    help="Most results from one document. 1 gives one result per document.",
)
@click.option(
    "--group-by",
    type=click.Choice(["document", "chunk"]),
    default="document",
    show_default=True,
    help=(
        "Order of a text or vector search. 'document' puts every document's best "
        "chunk before any second one; 'chunk' keeps the order of the index."
    ),
)
@click.option(
    "--filter",
    "filter_values",
    type=(
        str,
        click.Choice(_SEARCH_FILTER_OPERATORS),
        str,
    ),
    multiple=True,
    help=(
        "Repeatable FIELD OP VALUE filter. The 'in' and 'array_contains_any' "
        "operators take a JSON array. An array[string] field must use "
        "'array_contains_any', which matches when the row's list shares any "
        "value with the array given."
    ),
)
@click.option(
    "--field",
    "fields",
    multiple=True,
    help="Declared return field to include. Repeat for multiple fields.",
)
@click.option(
    "--vector",
    "vector_json",
    default=None,
    help="Precomputed query vector as a JSON array.",
)
@click.option(
    "--output",
    "output_format",
    type=click.Choice(["table", "json"]),
    default="table",
    show_default=True,
)
@_verbose_option
@_project_context_options
@click.pass_context
def search_command(
    ctx: click.Context,
    model_name: str,
    query: str | None,
    mode: str,
    limit: int,
    candidate_limit: int | None,
    max_chunks_per_document: int | None,
    group_by: str,
    filter_values: tuple[tuple[str, str, str], ...],
    fields: tuple[str, ...],
    vector_json: str | None,
    output_format: str,
    verbose: int,
    diagnostics_file: Path | None,
) -> None:
    """Query a published retrieval index without provider-specific request shapes.

    `-v` reports where the query's wall clock went -- compile, warehouse
    connect, lease, embed, store open, inspect, the searches themselves --
    on stderr, so it composes with `--output json` on stdout (issue #519).
    """
    from .cli_services.context import CONFIG_ERRORS as _CONFIG_ERRORS
    from .cli_services.context import ConfigClickError
    from .search import SearchError, SearchGrouping, SearchMode, SearchRequest
    from .search import search as run_search
    _configure_output(
        verbose, diagnostics_file=diagnostics_file, json_output=output_format == "json"
    )
    project_dir: Path = ctx.obj["project_dir"]
    profiles_dir = ctx.obj["profiles_dir"]
    target = ctx.obj["target"]
    try:
        vector = _parse_search_vector(vector_json)
        filters = tuple(
            _parse_search_filter(field, operator, value)
            for field, operator, value in filter_values
        )
        request = SearchRequest(
            model=model_name,
            query=query,
            vector=vector,
            mode=SearchMode(mode),
            limit=limit,
            candidate_limit=candidate_limit,
            filters=filters,
            fields=fields,
            max_chunks_per_document=max_chunks_per_document,
            group_by=SearchGrouping(group_by),
        )
        outcome = run_search(
            project_dir,
            request,
            target=target,
            profiles_dir=profiles_dir,
        )
    except (*_CONFIG_ERRORS, ValueError) as error:
        raise ConfigClickError(str(error)) from error
    except SearchError as error:
        raise click.ClickException(str(error)) from error

    if outcome.degraded:
        # Stderr, like `-v`'s phase breakdown, so `--output json` on stdout
        # stays a plain array for a script and a human still sees why an
        # index answering fine might be answering from last week (#617).
        click.echo(
            f"Warning: '{model_name}' is serving a stale generation; the "
            "last publish failed "
            f"({outcome.safe_error_code or 'no error code recorded'})",
            err=True,
        )

    if outcome.text_no_match_reason is not None:
        # Stderr for the same reason as the warning above.
        rest = (
            "the results come from the vector search alone"
            if outcome.results
            else "a text search cannot match anything"
        )
        click.echo(
            f"Note: '{model_name}' indexes none of the words in this query, so {rest} "
            f"({outcome.text_no_match_reason})",
            err=True,
        )

    if output_format == "json":
        click.echo(
            json.dumps([result.to_dict() for result in outcome.results], indent=2)
        )
        return
    _echo_search_table(outcome.results)


def _parse_search_vector(value: str | None) -> tuple[float, ...] | None:
    if value is None:
        return None
    try:
        decoded = json.loads(value)
        if (
            not isinstance(decoded, list)
            or not decoded
            or any(isinstance(item, bool) or not isinstance(item, int | float) for item in decoded)
        ):
            raise ValueError
        return tuple(float(item) for item in decoded)
    except (TypeError, ValueError, json.JSONDecodeError):
        raise ValueError("--vector must be a non-empty JSON array of numbers") from None


_JSON_ARRAY_FILTER_OPERATORS = frozenset({"in", "array_contains_any"})


def _parse_search_filter(field: str, operator: str, value: str) -> SearchFilter:
    from .search import SearchFilter, SearchFilterOperator
    resolved_operator = SearchFilterOperator(operator)
    if resolved_operator.value not in _JSON_ARRAY_FILTER_OPERATORS:
        return SearchFilter(field, resolved_operator, value)
    name = resolved_operator.value
    try:
        decoded = json.loads(value)
    except json.JSONDecodeError:
        raise ValueError(f"Search filter '{name}' values must be a JSON array") from None
    if not isinstance(decoded, list) or not decoded:
        raise ValueError(
            f"Search filter '{name}' values must be a non-empty JSON array"
        )
    return SearchFilter(field, resolved_operator, tuple(decoded))


def _echo_search_table(results: Sequence[SearchResult]) -> None:
    if not results:
        click.echo("No results.")
        return
    provenance = results[0].provenance
    click.echo(
        f"Index: {provenance.unique_id}  Target: {provenance.target}  "
        f"Store: {provenance.store_type}  Collection: {provenance.logical_collection}"
    )
    dynamic_fields: list[str] = []
    for result in results:
        for values in (result.text, result.metadata, result.display):
            for field in values:
                if field not in dynamic_fields:
                    dynamic_fields.append(field)
    headers = ["rank", "score", "record_id", "document_id", "chunk_id", *dynamic_fields]
    rows: list[list[str]] = []
    for result in results:
        values = {**result.text, **result.metadata, **result.display}
        rows.append(
            [
                str(result.rank),
                f"{result.score:.6f}",
                result.record_id,
                result.document_id or "",
                result.chunk_id or "",
                *[_display_search_value(values.get(field)) for field in dynamic_fields],
            ]
        )
    widths = [
        min(80, max(len(headers[index]), *(len(row[index]) for row in rows)))
        for index in range(len(headers))
    ]
    click.echo("  ".join(header.ljust(widths[index]) for index, header in enumerate(headers)))
    click.echo("  ".join("-" * width for width in widths))
    for row in rows:
        click.echo(
            "  ".join(
                value[: widths[index]].ljust(widths[index])
                for index, value in enumerate(row)
            )
        )


def _display_search_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, dict | list | tuple):
        return json.dumps(value, default=str, sort_keys=True)
    return str(value).replace("\n", " ")


def _safe_console_text(text: str, stream: object | None = None) -> str:
    target = stream or click.get_text_stream("stdout")
    encoding = getattr(target, "encoding", None) or "utf-8"
    return text.encode(encoding, errors="replace").decode(
        encoding, errors="replace"
    )


@cli.command()
@click.option("--count", default=20, show_default=True, help="Number of documents to generate.")
@click.option("--seed", default=42, show_default=True, help="Random seed for deterministic output.")
@click.option(
    "--source",
    "source_name",
    default=None,
    help="Source name to seed (required if the project has multiple sources).",
)
@click.option(
    "--type",
    "data_type",
    type=click.Choice(sorted(_SEEDERS_BY_TYPE), case_sensitive=False),
    default=None,
    help="Synthetic data shape. Defaults based on the source's backend.",
)
@_project_context_options
@click.pass_context
def seed(
    ctx: click.Context,
    count: int,
    seed: int,
    source_name: str | None,
    data_type: str | None,
) -> None:
    """Generate synthetic documents into the source's data path.

    If --type is not given, the seeder is chosen by the backend of the model
    consuming the source: json → invoices, markdown → posts, pdf → invoice_pdfs,
    html → product_pages, llm → invoice_texts.
    """
    from .cli_services.context import ConfigClickError
    from .cli_services.context import load_project_or_click as _load
    from .config import ConfigError
    from .paths import resolve_within_project
    from .profile import ProfileError, apply_source_path_overrides, resolve_profile
    project_dir: Path = ctx.obj["project_dir"]
    profiles_dir = ctx.obj["profiles_dir"]
    target = ctx.obj["target"]
    project, sources, models = _load(project_dir)
    try:
        resolved = resolve_profile(
            project, project_dir, target=target, profiles_dir=profiles_dir
        )
        sources = apply_source_path_overrides(sources, resolved)
    except ProfileError as e:
        raise ConfigClickError(str(e)) from e
    source = _pick_source(sources, source_name)
    if _is_remote_source_path(source.path):
        raise ConfigClickError(
            f"`stel seed` only supports local source paths; source "
            f"'{source.name}' points to remote path '{source.path}'. "
            "Use a local target source_paths override, or seed remote storage "
            "outside stel."
        )

    if data_type:
        seeder = _SEEDERS_BY_TYPE[data_type]
        label = data_type
    else:
        backend_name = _backend_for_source(source, models)
        backend_seeder = _SEEDERS_BY_BACKEND.get(backend_name)
        if backend_seeder is None:
            raise click.ClickException(
                f"No default seeder for backend '{backend_name}'. "
                f"Pass --type explicitly. Available: {sorted(_SEEDERS_BY_TYPE)}"
            )
        seeder = backend_seeder
        label = backend_name

    try:
        output_dir = resolve_within_project(
            source.path,
            project_dir,
            surface=f"Source '{source.name}' path",
            external=source.external,
            hint="Set `external: true` on the source to allow it.",
        )
    except ConfigError as e:
        raise ConfigClickError(str(e)) from e
    try:
        paths = seeder(count, output_dir, seed)
    except OptionalDependencyError as e:
        raise ConfigClickError(str(e)) from e
    click.echo(f"Wrote {len(paths)} {label} documents to {output_dir}")


@cli.command()
@_project_context_options
@click.pass_context
def graph(ctx: click.Context) -> None:
    """Print a Mermaid diagram of the project DAG."""
    from .cli_services.context import (
        build_dag_or_click as _build_dag,
    )
    from .cli_services.context import (
        load_project_or_click as _load,
    )
    project_dir: Path = ctx.obj["project_dir"]
    _, sources, models = _load(project_dir)
    dag = _build_dag(sources, models)
    click.echo(dag.to_mermaid())


class _ResourceListRow(TypedDict):
    name: str
    resource_type: str
    kind: str
    tags: list[str]


@cli.command(name="ls")
@click.option(
    "--select",
    "select",
    default=None,
    help=(
        "Selector expression for models: a name, 'name+' / '+name' for "
        "descendants / ancestors, 'tag:x', or 'kind:x' where x is one of "
        "extraction, transform, ml, chunk, embed, llm, search, eval."
    ),
)
@click.option("--exclude", default=None, help="Selector expression for models to skip.")
@click.option(
    "--resource-type",
    type=click.Choice(
        ["model", "search_index", "source", "all"], case_sensitive=False
    ),
    default="model",
    show_default=True,
    help="Which resources to list. Selectors apply to models.",
)
@click.option(
    "--output",
    type=click.Choice(["name", "json"], case_sensitive=False),
    default="name",
    show_default=True,
    help="Output format.",
)
@click.option(
    "--orphans",
    is_flag=True,
    help=(
        "List warehouse tables and state scopes in the target schema that no "
        "model in this project claims (a renamed model, a dropped for_each "
        "variant). Read-only; connects to the warehouse."
    ),
)
@_project_context_options
@click.pass_context
def ls(
    ctx: click.Context,
    select: str | None,
    exclude: str | None,
    resource_type: str,
    output: str,
    orphans: bool,
) -> None:
    """List project resources (models/sources) matching a selector."""
    from .cli_services.context import (
        build_dag_or_click as _build_dag,
    )
    from .cli_services.context import (
        load_project_or_click as _load,
    )
    from .dag import SelectionError
    project_dir: Path = ctx.obj["project_dir"]
    if orphans:
        if select is not None or exclude is not None:
            raise click.UsageError(
                "--orphans lists what no model claims; --select/--exclude do not apply."
            )
        _ls_orphans(ctx, project_dir, output=output)
        return
    _, sources, models = _load(project_dir)
    dag = _build_dag(sources, models)
    models_by_name = {m.name: m for m in models}

    rows: list[_ResourceListRow] = []
    if resource_type in ("model", "search_index", "all"):
        try:
            selected = dag.select_models(select=select, exclude=exclude)
        except SelectionError as e:
            raise click.ClickException(str(e)) from e
        for name in selected:
            model = models_by_name[name]
            is_search = model.search is not None
            if resource_type == "model" and is_search:
                continue
            if resource_type == "search_index" and not is_search:
                continue
            rows.append(
                {
                    "name": name,
                    "resource_type": "search_index" if is_search else "model",
                    "kind": _model_kind(model),
                    "tags": sorted(model.tags),
                }
            )
    if resource_type in ("source", "all"):
        for s in sources:
            rows.append(
                {
                    "name": s.name,
                    "resource_type": "source",
                    "kind": "source",
                    "tags": sorted(s.tags),
                }
            )

    if not rows:
        click.echo("No resources matched.")
        return

    if output == "json":
        click.echo(json.dumps(rows, indent=2))
        return
    nw = column_width((row["name"] for row in rows), minimum=24)
    rw = column_width((row["resource_type"] for row in rows), minimum=10)
    kw = column_width((row["kind"] for row in rows), minimum=12)
    for row in rows:
        tags = ",".join(row["tags"]) if row["tags"] else "-"
        click.echo(f"{row['name']:<{nw}}{row['resource_type']:<{rw}}{row['kind']:<{kw}}{tags}")


def _ls_orphans(ctx: click.Context, project_dir: Path, *, output: str) -> None:
    from .adapters import AdapterError
    from .cli_services.context import CONFIG_ERRORS as _CONFIG_ERRORS
    from .cli_services.context import ConfigClickError
    from .orphans import find_orphans, format_orphans
    try:
        report = find_orphans(
            project_dir,
            target=ctx.obj["target"],
            profiles_dir=ctx.obj["profiles_dir"],
        )
    except _CONFIG_ERRORS as e:
        raise ConfigClickError(str(e)) from e
    except AdapterError as e:
        raise click.ClickException(str(e)) from e
    if output == "json":
        click.echo(json.dumps(report.to_dict(), indent=2))
        return
    for line in format_orphans(report):
        click.echo(line)


def _model_kind(model: ModelConfig) -> str:
    """The kind column in `stel ls`.

    Was a verbatim copy of the runner's label function, which is two places
    able to disagree about what a model is — and a `kind:` selector would have
    made a third (issue #494). Both delegate now.
    """
    return model.kind_label()


def _empty_plan(flags: frozenset[str]) -> dict[str, Any]:
    """What `plan --json` prints when it ends before it has a plan."""
    if "--pending" in flags:
        from .pending import empty_pending

        return empty_pending(dry_run="--dry-run" in flags).to_dict()
    from .cli_services.plan_payload import empty_plan_payload

    return empty_plan_payload()


@cli.command(cls=ResultCommand, empty_result=_empty_plan)
@click.option(
    "--select",
    "select",
    default=None,
    help=(
        "Selector expression (e.g. 'raw_invoices+', '+invoice_summary', "
        "'tag:raw', 'kind:embed')."
    ),
)
@click.option("--exclude", default=None, help="Selector expression for models to skip.")
@click.option(
    "--reprocess-all",
    is_flag=True,
    help=(
        "Report what `run --reprocess-all` would reprocess: every published "
        "row, rather than only the rows whose code_version moved."
    ),
)
@click.option(
    "--json",
    "json_output",
    is_flag=True,
    help="Print one JSON result to stdout on every exit, instead of the table.",
)
@click.option(
    "--pending",
    is_flag=True,
    help=(
        "Report upstream rows no state row covers yet (new) and state rows "
        "whose upstream row is gone (deleted), per model, reading key and "
        "layout columns only. Exits 3 when any model has pending rows, 0 when "
        "none; writes target/pending.json."
    ),
)
@click.option(
    "--dry-run",
    "dry_run",
    is_flag=True,
    help="With --pending: print the bytes estimate and read nothing.",
)
@click.option(
    "--include-changed",
    "include_changed",
    is_flag=True,
    help=(
        "With --pending: also count rows whose input changed since they were "
        "published. Reads every column of the upstream, so price it first "
        "with --dry-run."
    ),
)
@click.option(
    "--read-filter",
    multiple=True,
    nargs=3,
    metavar="FIELD OP VALUE",
    help="With --pending: report only matching upstream rows. Omits deletion counts.",
)
@_verbose_option
@_project_context_options
@click.pass_context
def plan(
    ctx: click.Context,
    select: str | None,
    exclude: str | None,
    reprocess_all: bool,
    json_output: bool,
    pending: bool,
    dry_run: bool,
    include_changed: bool,
    read_filter: tuple[tuple[str, str, str], ...],
    verbose: int,
    diagnostics_file: Path | None,
) -> None:
    """Report what the next run would reprocess, before it spends anything.

    Compares each selected model's code_version against the rows its
    published state records, names the downstream models a change reaches,
    and estimates the provider requests those rows imply -- and, when the
    target keeps a run log, what they cost. Reads stel's own state table and
    run log, and checks that each source is there; it lists a source only for
    a model with a deletion limit or guard. No provider call, no model table.
    """
    from .adapters import AdapterError
    from .cli_services.context import CONFIG_ERRORS as _CONFIG_ERRORS
    from .cli_services.context import ConfigClickError
    from .cli_services.plan_payload import plan_payload
    from .cost_guard import project_cost
    from .dag import SelectionError
    from .pending import format_pending_table, pending_project, write_pending_artifact
    from .plan import (
        PlanError,
        format_plan_table,
        format_source_refusals,
        plan_project,
        write_plan_artifact,
    )
    from .reprocess_guard import guard_reprocess
    session = result_session(ctx)
    project_dir: Path = ctx.obj["project_dir"]
    profiles_dir = ctx.obj["profiles_dir"]
    target = ctx.obj["target"]
    _configure_output(verbose, diagnostics_file=diagnostics_file, json_output=json_output)
    if read_filter and not pending:
        raise click.UsageError("--read-filter applies to --pending only.")
    if (dry_run or include_changed) and not pending:
        raise click.UsageError("--dry-run and --include-changed apply to --pending only.")
    if pending:
        if reprocess_all:
            raise click.UsageError("--reprocess-all does not apply to --pending.")
        try:
            report = pending_project(
                project_dir,
                select=select,
                exclude=exclude,
                target=target,
                profiles_dir=profiles_dir,
                dry_run=dry_run,
                include_changed=include_changed,
                read_filter=read_filter,
            )
        except _CONFIG_ERRORS as e:
            raise ConfigClickError(str(e)) from e
        except (SelectionError, PlanError, AdapterError) as e:
            raise click.ClickException(str(e)) from e
        payload = with_envelope(
            report.to_dict(), invocation_id=session.invocation_id, verdict=SUCCESS
        )
        write_pending_artifact(report, payload)
        session.finish(payload, exit_code=report.exit_code)
        if json_output:
            ctx.exit(report.exit_code)
        if not report.models:
            click.echo("No models selected.")
        else:
            for line in format_pending_table(report):
                click.echo(line)
        ctx.exit(report.exit_code)
    try:
        result = plan_project(
            project_dir,
            select=select,
            exclude=exclude,
            target=target,
            profiles_dir=profiles_dir,
            reprocess_all=reprocess_all,
        )
    except _CONFIG_ERRORS as e:
        raise ConfigClickError(str(e)) from e
    except (SelectionError, PlanError, AdapterError) as e:
        raise click.ClickException(str(e)) from e
    refusals = guard_reprocess(result.models, reprocess_all=reprocess_all)
    projection = None
    if result.confirm_cost_above_usd is not None and result.cost_source is not None:
        projection = project_cost(
            result.models,
            threshold_usd=result.confirm_cost_above_usd,
            source=result.cost_source,
        )
    # The plan was made, so the command succeeded; `refusals` is where the
    # payload says that a run would not start.
    payload = with_envelope(
        plan_payload(result, reprocess=refusals, cost=projection),
        invocation_id=session.invocation_id,
        verdict=SUCCESS,
    )
    write_plan_artifact(project_dir, payload)
    session.finish(payload, exit_code=0)
    if json_output:
        # The payload leaves out text stel did not write; stderr has all of it.
        for line in format_source_refusals(result):
            click.echo(line, err=True)
        return
    if not result.models:
        click.echo("No models selected.")
        return
    for line in format_plan_table(result):
        click.echo(line)
    for line in format_source_refusals(result):
        click.echo(line)
    if refusals:
        click.echo("")
        click.echo(
            f"`stel run` would refuse to start: {len(refusals)} model(s) under "
            "on_code_change: fail would reprocess more than their reprocess_limit:"
        )
        for refusal in refusals:
            click.echo(f"  {refusal.describe()}")
        click.echo(
            "Pass --accept-reprocess or --full-refresh, or set on_code_change: "
            "reprocess on the model."
        )
    if projection is not None and projection.exceeds_threshold:
        click.echo("")
        click.echo(
            "`stel run` would ask before starting (and refuse without a "
            "terminal), unless passed --accept-cost:"
        )
        for line in projection.describe():
            click.echo(line)


@cli.command()
@click.option(
    "--select",
    "select",
    required=True,
    help=(
        "Selector expression for the models to adopt (e.g. 'sec_document_registry'). "
        "Required: adopting is a statement about named models, never a default."
    ),
)
@click.option("--exclude", default=None, help="Selector expression for models to skip.")
@click.option(
    "--dry-run",
    is_flag=True,
    help="Report the rows that would be restamped and change nothing.",
)
@_verbose_option
@_project_context_options
@click.pass_context
@interrupt_on_termination()
def adopt(
    ctx: click.Context,
    select: str,
    exclude: str | None,
    dry_run: bool,
    verbose: int,
    diagnostics_file: Path | None,
) -> None:
    """Record that a code_version change left the output unchanged.

    After `stel plan` shows a model's code_version moved and you have checked
    its output would not, this restamps the model's published rows to the
    current code_version so the next run skips them -- no rewrite, no provider
    call, no model table touched. Only stel's state table changes; each
    restamp is logged to stel_adoption_log with who, when, and the old and new
    versions. A model's own `code_version` output column keeps its old value
    until that row is next rewritten.
    """
    from .adapters import AdapterError
    from .adopt import adopt_project
    from .cli_services.context import CONFIG_ERRORS as _CONFIG_ERRORS
    from .cli_services.context import ConfigClickError
    from .dag import SelectionError
    from .plan import PlanError
    project_dir: Path = ctx.obj["project_dir"]
    _configure_output(verbose, diagnostics_file=diagnostics_file, json_output=False)
    try:
        results = adopt_project(
            project_dir,
            select=select,
            exclude=exclude,
            target=ctx.obj["target"],
            profiles_dir=ctx.obj["profiles_dir"],
            dry_run=dry_run,
        )
    except _CONFIG_ERRORS as e:
        raise ConfigClickError(str(e)) from e
    except (SelectionError, PlanError, AdapterError) as e:
        raise click.ClickException(str(e)) from e
    if not results:
        click.echo("No models selected.")
        return
    verb = "would restamp" if dry_run else "restamped"
    for result in results:
        if result.status == "adopted":
            old = ", ".join(f"{v[:12]} ({n} rows)" for v, n in result.adopted_rows.items())
            click.echo(
                f"{result.model}: {verb} {result.rows} rows from {old} "
                f"to {result.code_version[:12]}"
            )
        elif result.status == "current":
            click.echo(f"{result.model}: already at {result.code_version[:12]}; nothing to adopt")
        elif result.status == "empty":
            click.echo(f"{result.model}: no published state; nothing to adopt")
        else:
            click.echo(f"{result.model}: materialization full keeps no state; nothing to adopt")


@cli.group("writer-claim")
@_project_context_options
def writer_claim() -> None:
    """Inspect or recover a BigQuery dataset's writer claim (BigQuery only)."""


def _writer_claim_refusal(warehouse: object) -> str:
    """Say why a non-BigQuery target has no writer claim (#920, ADR-0074)."""
    if getattr(warehouse, "is_motherduck", False):
        return (
            "writer-claim requires a BigQuery target. A MotherDuck (md:) database has no "
            "writer claim and no lock: run one `stel run`, `stel build` or `stel adopt` "
            "against it at a time, because overlapping runs are not kept apart."
        )
    return "writer-claim requires a BigQuery target."


def _writer_claim_adapter(ctx: click.Context) -> BigQueryAdapter:
    from .adapters import create_adapter
    from .adapters.bigquery import BigQueryAdapter
    from .cli_services.context import (
        CONFIG_ERRORS as _CONFIG_ERRORS,
    )
    from .cli_services.context import (
        ConfigClickError,
    )
    from .cli_services.context import (
        load_project_or_click as _load,
    )
    from .profile import resolve_profile
    project_dir: Path = ctx.obj["project_dir"]
    project, _, _ = _load(project_dir)
    try:
        resolved = resolve_profile(
            project, project_dir, target=ctx.obj["target"], profiles_dir=ctx.obj["profiles_dir"]
        )
        adapter = create_adapter(resolved.warehouse, project_dir=project_dir)
    except _CONFIG_ERRORS as error:
        raise ConfigClickError(str(error)) from error
    if not isinstance(adapter, BigQueryAdapter):
        raise ConfigClickError(_writer_claim_refusal(resolved.warehouse))
    return adapter


@writer_claim.command("status")
@_project_context_options
@click.pass_context
def writer_claim_status(ctx: click.Context) -> None:
    """Show the dataset's current writer claim as JSON."""
    from .adapters import AdapterError
    try:
        status = _writer_claim_adapter(ctx).writer_claim_status()
    except AdapterError as error:
        raise click.ClickException(str(error)) from error
    click.echo(json.dumps(status))


@writer_claim.command("release")
@click.option("--run-id", required=True, help="Run ID from writer-claim status.")
@click.option(
    "--confirm-quiescent",
    is_flag=True,
    help="Confirm the writer cannot resume and all outstanding API requests are accounted for.",
)
@_project_context_options
@click.pass_context
def writer_claim_release(ctx: click.Context, run_id: str, confirm_quiescent: bool) -> None:
    """Release the specified claim after verifying its BigQuery jobs are terminal."""
    from .adapters import AdapterError
    if not confirm_quiescent:
        raise click.UsageError(
            "Stop the old writer and account for every outstanding API request before "
            "using --confirm-quiescent. See BigQuery writer claim recovery in the reference."
        )
    try:
        _writer_claim_adapter(ctx).release_writer_claim(run_id=run_id)
    except AdapterError as error:
        raise click.ClickException(str(error)) from error
    click.echo("BigQuery writer claim released.")


def _parse_deletion_approvals(values: Sequence[str]) -> dict[str, str]:
    from .execution.deletion_guard import is_valid_approval
    approvals: dict[str, str] = {}
    for value in values:
        name, separator, token = value.partition("=")
        if not separator or not name or name in approvals or not is_valid_approval(token):
            raise click.UsageError(
                "Invalid source deletion approval; expected distinct MODEL=SHA256 values."
            )
        approvals[name] = token
    return approvals


def _stdin_is_interactive() -> bool:
    return click.get_text_stream("stdin").isatty()


def _cost_confirmation(json_output: bool) -> CostConfirmation | None:
    """The cost guard's question (issue #586), when someone can answer it.

    None is "no one to ask", which the guard turns into a refusal: a
    scheduled or piped run must not wait on a prompt, and must not take a
    missing answer as yes. `--json` counts as no one -- its stdout belongs
    to a program."""
    if json_output or not _stdin_is_interactive():
        return None
    return _confirm_cost


def _confirm_cost(projection: CostProjection) -> bool:
    # stderr, beside the run ledger: stdout carries the results table.
    for line in projection.describe():
        click.echo(line, err=True)
    return click.confirm("Proceed?", default=False, err=True)


def _empty_run_results(invocation: str) -> Callable[[frozenset[str]], dict[str, Any]]:
    """What `run` or `build --json` prints when it ends before its body starts."""

    def payload(_flags: frozenset[str]) -> dict[str, Any]:
        from .manifest import run_results_payload

        return run_results_payload(
            None,
            [],
            invocation=invocation,
            invocation_id=None,
            verdict=SUCCESS,
            skipped=[],
            test_failures={},
            tests={},
            downstream=None,
            elapsed_seconds=None,
        )

    return payload


@cli.command(cls=ResultCommand, empty_result=_empty_run_results("run"))
@click.option(
    "--full-refresh", is_flag=True, help="Ignore incremental state and reprocess everything."
)
@click.option(
    "--reprocess-all",
    is_flag=True,
    help=(
        "Reprocess every published row while keeping what the target already "
        "holds: an embed model re-reads its own vectors by input hash, so a "
        "re-run whose inputs have not changed costs no provider calls. Unlike "
        "--full-refresh, incremental state is kept and removals still reconcile."
    ),
)
@click.option(
    "--accept-reprocess",
    is_flag=True,
    help=(
        "Proceed when an embed or llm model would reprocess published rows at "
        "provider cost (on_code_change: fail). `stel plan` shows what that is."
    ),
)
@click.option(
    "--accept-cost",
    is_flag=True,
    help=(
        "Proceed without asking when the projected provider cost is over the "
        "target's confirm_cost_above_usd. Without it, such a run asks at a "
        "terminal and refuses anywhere else."
    ),
)
@click.option(
    "--select",
    "select",
    default=None,
    help=(
        "Selector expression (e.g. 'raw_invoices+', '+invoice_summary', "
        "'+name+', 'tag:raw', 'kind:embed')."
    ),
)
@click.option(
    "--exclude", default=None, help="Selector expression for nodes to exclude."
)
@click.option(
    "--watch",
    is_flag=True,
    help="Watch source paths and re-run on file changes (Ctrl-C to stop).",
)
@click.option(
    "--threads",
    type=int,
    default=1,
    show_default=True,
    help="Parallel worker threads per extraction model.",
)
@click.option(
    "--state",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Previous manifest.json (or its directory) for state:modified selection.",
)
@click.option(
    "--source-filter",
    "source_filter",
    multiple=True,
    metavar="GLOB",
    help="Process only source documents whose relative path matches this glob "
    "(repeatable, e.g. --source-filter 'AAPL/*'). Additive/upsert-only: a "
    "filtered run never deletes and cannot be combined with --full-refresh.",
)
@click.option(
    "--approve-source-deletions",
    "deletion_approval_args",
    multiple=True,
    metavar="MODEL=TOKEN",
    help="Approve a reviewed guarded source-deletion snapshot (repeatable).",
)
@click.option(
    "--new-only",
    is_flag=True,
    help="Process only keys without a state row in selected incremental embed models.",
)
@click.option(
    "--read-filter",
    "read_filter",
    multiple=True,
    nargs=3,
    metavar="FIELD OP VALUE",
    help="Narrow what transform parent reads and embed source reads see, as a "
    "typed predicate pushed down to the warehouse (repeatable; ops: eq, ne, "
    "lt, le, gt, ge, in -- 'in' takes a JSON array). Additive/upsert-only, "
    "like --source-filter: a filtered run never deletes and cannot be "
    "combined with --full-refresh.",
)
@click.option(
    "--json",
    "json_output",
    is_flag=True,
    help="Print one JSON result to stdout on every exit, instead of the table.",
)
@_verbose_option
@_project_context_options
@click.pass_context
def run(
    ctx: click.Context,
    full_refresh: bool,
    reprocess_all: bool,
    accept_reprocess: bool,
    accept_cost: bool,
    select: str | None,
    exclude: str | None,
    watch: bool,
    threads: int,
    state: Path | None,
    source_filter: tuple[str, ...],
    deletion_approval_args: tuple[str, ...],
    read_filter: tuple[tuple[str, str, str], ...],
    new_only: bool,
    json_output: bool,
    verbose: int,
    diagnostics_file: Path | None,
) -> None:
    """Extract and materialize selected models into the configured warehouse."""
    from .adapters import AdapterError
    from .cli_services.context import CONFIG_ERRORS as _CONFIG_ERRORS
    from .cli_services.context import ConfigClickError
    from .cli_services.run_record import RunRecorder
    from .cli_services.watch import run_watch as _run_watch
    from .run_events import record_run_events
    from .runner import RunError, run_project
    project_dir: Path = ctx.obj["project_dir"]
    profiles_dir = ctx.obj["profiles_dir"]
    target = ctx.obj["target"]
    session = result_session(ctx)
    recorder = RunRecorder(project_dir, invocation="run", invocation_id=session.invocation_id)
    if not watch:
        # The watch loop reports each of its runs itself.
        session.on_failure = recorder.fail
    deletion_approvals = _parse_deletion_approvals(deletion_approval_args)
    if watch and new_only:
        raise click.UsageError("--new-only cannot be combined with --watch.")
    if watch and deletion_approvals:
        raise click.UsageError("Source deletion approval cannot be used with --watch.")
    # `run --threads N` executes independent models concurrently, each with its
    # own progress bar on one stderr — fall back to interleave-safe log lines.
    _configure_output(
        verbose,
        diagnostics_file=diagnostics_file,
        bars_safe=threads <= 1,
        json_output=json_output,
    )

    if watch:
        if reprocess_all:
            raise click.UsageError(
                "--reprocess-all cannot be combined with --watch: a watch loop "
                "would reprocess every published row on every file change. Run "
                "it once by hand instead."
            )
        try:
            _run_watch(
                project_dir,
                profiles_dir=profiles_dir,
                target=target,
                full_refresh=full_refresh,
                select=select,
                exclude=exclude,
                threads=threads,
                source_filter=source_filter,
                read_filter=read_filter,
                accept_reprocess=accept_reprocess,
                accept_cost=accept_cost,
                confirm_cost=_cost_confirmation(json_output),
            )
        except AdapterError as error:
            raise _run_failure(error) from error
        return

    recorder.start()
    invocation_id = session.invocation_id
    try:
        with record_run_events(project_dir, command="run", invocation_id=invocation_id):
            results = run_project(
                project_dir,
                full_refresh=full_refresh,
                reprocess_all=reprocess_all,
                select=select,
                exclude=exclude,
                target=target,
                profiles_dir=profiles_dir,
                threads=threads,
                state=state,
                source_filter=source_filter,
                read_filter=read_filter,
                new_only=new_only,
                deletion_approvals=deletion_approvals,
                accept_reprocess=accept_reprocess,
                accept_cost=accept_cost,
                confirm_cost=_cost_confirmation(json_output),
                persist_manifest=True,
                invocation_id=invocation_id,
                record=recorder.record,
            )
    except _CONFIG_ERRORS as e:
        raise ConfigClickError(str(e)) from e
    except (RunError, AdapterError) as e:
        raise _run_failure(e) from e
    _note_diagnostics()
    session.finish(recorder.finish(), exit_code=1 if any(r.errors for r in results) else 0)

    if json_output:
        if any(r.errors for r in results):
            ctx.exit(1)
        return

    if not results:
        click.echo("No models selected.")
        return

    nw = column_width((r.model_name for r in results), minimum=22)
    kw = column_width((r.kind for r in results), minimum=12)
    mw = column_width((r.materialization for r in results), minimum=14)
    header = (
        f"{'model':<{nw}}{'kind':<{kw}}{'mater.':<{mw}}"
        f"{'processed':>10}{'skipped':>10}{'deleted':>9}{'rows':>8}{'time(s)':>10}"
    )
    click.echo(header)
    click.echo("-" * len(header))
    for r in results:
        click.echo(
            f"{r.model_name:<{nw}}{r.kind:<{kw}}{r.materialization:<{mw}}"
            f"{r.documents_processed:>10}{r.documents_skipped:>10}"
            f"{r.documents_deleted:>9}{r.rows_written:>8}{r.duration_seconds:>10.3f}"
        )
        if r.status is not None:
            click.echo(f"  STATUS: {r.status}", err=True)
        for err in r.errors:
            click.echo(f"  ERROR: {err}", err=True)
        _echo_warnings(r)

    usage_lines = [
        f"{r.model_name:<{nw}}"
        f"{_usage_summary(r.metrics, provider=r.provider, model=r.provider_model)}"
        for r in results
        if "api_calls" in r.metrics or "provider_calls" in r.metrics
    ]
    if usage_lines:
        click.echo("")
        for line in usage_lines:
            click.echo(line)

    if any(r.errors for r in results):
        ctx.exit(1)


_MAX_WARNING_LINES = 5


def _echo_warnings(r: ModelRunResult) -> None:
    """Backend warnings under the model's summary row, capped so a corpus-wide
    papercut (one warning per document) can't flood the terminal. The full set
    is always in run_results.json. Warnings never change the exit code."""
    shown = list(r.warnings.items())[:_MAX_WARNING_LINES]
    for message, count in shown:
        suffix = f" ({count} documents)" if count > 1 else ""
        click.echo(f"  WARNING: {message}{suffix}", err=True)
    hidden = len(r.warnings) - len(shown)
    if hidden > 0:
        click.echo(
            f"  ... {hidden} more distinct warnings (see run_results.json)", err=True
        )


def _usage_summary(
    m: dict[str, object],
    *,
    provider: str | None = None,
    model: str | None = None,
) -> str:
    """One-line provider usage: calls, cache hits, tokens, and optional cost."""
    if "api_calls" in m:
        # Native `llm:` models and `backend: llm` extraction report api_calls;
        # embed models report only provider_calls.
        parts = [
            f"llm: {m.get('api_calls', 0)} calls, "
            f"{m.get('cache_hits', 0)} cache hits"
        ]
    elif "provider_calls" in m:
        parts = [
            f"embedding: {m.get('provider_calls', 0)} calls, "
            f"{m.get('cache_hits', 0)} cache hits"
        ]
    else:
        parts = [
            f"llm: {m.get('api_calls', 0)} calls, "
            f"{m.get('cache_hits', 0)} cache hits"
        ]
    if provider is not None:
        identity = f"provider={provider}"
        if model is not None:
            identity += f" model={model}"
        parts.append(identity)
    tokens_in = m.get("input_tokens", 0)
    tokens_out = m.get("output_tokens", 0)
    if tokens_in or tokens_out:
        parts.append(f"{tokens_in:,} in / {tokens_out:,} out tokens")
    if (reported_cost := m.get("reported_cost_usd")) is not None:
        parts.append(f"${reported_cost:.4f} reported")
    if (estimated_cost := m.get("estimated_cost_usd")) is not None:
        parts.append(f"~${estimated_cost:.4f} estimated")
    return "  ".join(parts)


@cli.command(cls=ResultCommand, empty_result=_empty_run_results("build"))
@click.option(
    "--full-refresh", is_flag=True, help="Ignore incremental state and reprocess everything."
)
@click.option(
    "--reprocess-all",
    is_flag=True,
    help=(
        "Reprocess every published row while keeping what the target already "
        "holds: an embed model re-reads its own vectors by input hash, so a "
        "re-run whose inputs have not changed costs no provider calls. Unlike "
        "--full-refresh, incremental state is kept and removals still reconcile."
    ),
)
@click.option(
    "--accept-reprocess",
    is_flag=True,
    help=(
        "Proceed when an embed or llm model would reprocess published rows at "
        "provider cost (on_code_change: fail). `stel plan` shows what that is."
    ),
)
@click.option(
    "--accept-cost",
    is_flag=True,
    help=(
        "Proceed without asking when the projected provider cost is over the "
        "target's confirm_cost_above_usd. Without it, such a run asks at a "
        "terminal and refuses anywhere else."
    ),
)
@click.option("--select", "select", default=None, help="Selector expression.")
@click.option("--exclude", default=None, help="Selector expression for nodes to exclude.")
@click.option(
    "--threads",
    type=int,
    default=1,
    show_default=True,
    help="Parallel worker threads per extraction model.",
)
@click.option(
    "--store-failures",
    is_flag=True,
    help="Persist failing test rows to stel_test_failures__* tables.",
)
@click.option(
    "--state",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Previous manifest.json (or its directory) for state:modified selection.",
)
@click.option(
    "--source-filter",
    "source_filter",
    multiple=True,
    metavar="GLOB",
    help="Process only source documents whose relative path matches this glob "
    "(repeatable, e.g. --source-filter 'AAPL/*'). Additive/upsert-only: a "
    "filtered run never deletes and cannot be combined with --full-refresh.",
)
@click.option(
    "--approve-source-deletions",
    "deletion_approval_args",
    multiple=True,
    metavar="MODEL=TOKEN",
    help="Approve a reviewed guarded source-deletion snapshot (repeatable).",
)
@click.option(
    "--read-filter",
    "read_filter",
    multiple=True,
    nargs=3,
    metavar="FIELD OP VALUE",
    help="Narrow what transform parent reads and embed source reads see, as a "
    "typed predicate pushed down to the warehouse (repeatable; ops: eq, ne, "
    "lt, le, gt, ge, in -- 'in' takes a JSON array). Additive/upsert-only, "
    "like --source-filter: a filtered run never deletes and cannot be "
    "combined with --full-refresh.",
)
@click.option(
    "--json",
    "json_output",
    is_flag=True,
    help="Print one JSON result to stdout on every exit, instead of the table.",
)
@_verbose_option
@_project_context_options
@click.pass_context
def build(
    ctx: click.Context,
    full_refresh: bool,
    reprocess_all: bool,
    accept_reprocess: bool,
    accept_cost: bool,
    select: str | None,
    exclude: str | None,
    threads: int,
    store_failures: bool,
    state: Path | None,
    source_filter: tuple[str, ...],
    deletion_approval_args: tuple[str, ...],
    read_filter: tuple[tuple[str, str, str], ...],
    json_output: bool,
    verbose: int,
    diagnostics_file: Path | None,
) -> None:
    """Run and test each model in dependency order; downstream models are skipped
    when an upstream model errors or fails a test."""
    from .adapters import AdapterError
    from .cli_services.context import CONFIG_ERRORS as _CONFIG_ERRORS
    from .cli_services.context import ConfigClickError
    from .cli_services.run_record import RunRecorder
    from .run_events import record_run_events
    from .runner import RunError, build_project
    project_dir: Path = ctx.obj["project_dir"]
    profiles_dir = ctx.obj["profiles_dir"]
    target = ctx.obj["target"]
    session = result_session(ctx)
    recorder = RunRecorder(project_dir, invocation="build", invocation_id=session.invocation_id)
    session.on_failure = recorder.fail
    deletion_approvals = _parse_deletion_approvals(deletion_approval_args)
    _configure_output(verbose, diagnostics_file=diagnostics_file, json_output=json_output)
    recorder.start()
    invocation_id = session.invocation_id
    try:
        with record_run_events(project_dir, command="build", invocation_id=invocation_id):
            result = build_project(
                project_dir,
                full_refresh=full_refresh,
                reprocess_all=reprocess_all,
                select=select,
                exclude=exclude,
                target=target,
                profiles_dir=profiles_dir,
                threads=threads,
                store_failures=store_failures,
                state=state,
                source_filter=source_filter,
                read_filter=read_filter,
                deletion_approvals=deletion_approvals,
                accept_reprocess=accept_reprocess,
                accept_cost=accept_cost,
                confirm_cost=_cost_confirmation(json_output),
                persist_manifest=True,
                invocation_id=invocation_id,
                record=recorder.record,
            )
    except _CONFIG_ERRORS as e:
        raise ConfigClickError(str(e)) from e
    except (RunError, AdapterError) as e:
        raise _run_failure(e) from e
    _note_diagnostics()

    failed_tests = any(t.status == "fail" for t in result.test_results)
    errored_models = any(r.errors for r in result.run_results)
    exit_code = 1 if failed_tests or errored_models or result.skipped else 0
    session.finish(recorder.finish(), exit_code=exit_code)

    if not json_output:
        _echo_build(result)

    if exit_code:
        ctx.exit(exit_code)


def _echo_build(result: BuildResult) -> None:
    if not result.run_results and not result.skipped:
        click.echo("No models selected.")
        return

    nw = column_width(
        [*(r.model_name for r in result.run_results), *result.skipped], minimum=22
    )
    kw = column_width((r.kind for r in result.run_results), minimum=12)
    rheader = f"{'model':<{nw}}{'kind':<{kw}}{'rows':>8}{'time(s)':>10}  status"
    click.echo(rheader)
    click.echo("-" * len(rheader))
    for r in result.run_results:
        status = r.status.upper() if r.status else ("ERROR" if r.errors else "ok")
        click.echo(
            f"{r.model_name:<{nw}}{r.kind:<{kw}}{r.rows_written:>8}"
            f"{r.duration_seconds:>10.3f}  {status}"
        )
        for err in r.errors:
            click.echo(f"  ERROR: {err}", err=True)
        _echo_warnings(r)
    for name in result.skipped:
        click.echo(f"{name:<{nw}}{'-':<{kw}}{'-':>8}{'-':>10}  SKIPPED (upstream failed)")

    if result.test_results:
        click.echo("")
        tnw = column_width((t.model_name for t in result.test_results), minimum=22)
        ttw = column_width((t.test_name for t in result.test_results), minimum=14)
        tcw = column_width((t.column or "" for t in result.test_results), minimum=22)
        theader = f"{'model':<{tnw}}{'test':<{ttw}}{'column':<{tcw}}{'status':<8}{'message'}"
        click.echo(theader)
        click.echo("-" * 90)
        for t in result.test_results:
            click.echo(
                f"{t.model_name:<{tnw}}{t.test_name:<{ttw}}{(t.column or ''):<{tcw}}"
                f"{t.status:<8}{_test_message(t)}"
            )


def _test_message(t: TestResult) -> str:
    if t.failures_table:
        return f"{t.message} [stored {t.failure_count} rows in {t.failures_table}]"
    return t.message


def _empty_tests(_flags: frozenset[str]) -> dict[str, Any]:
    from .cli_services.check_payloads import tests_payload

    return tests_payload([])


_JSON_RESULT_HELP = "Print one JSON result to stdout on every exit, instead of the table."


@cli.command(cls=ResultCommand, empty_result=_empty_tests)
@click.option("--select", "select", default=None, help="Selector expression for models to test.")
@click.option("--exclude", default=None, help="Selector expression for models to skip.")
@click.option(
    "--store-failures",
    is_flag=True,
    help="Persist failing test rows to stel_test_failures__* tables.",
)
@click.option(
    "--state",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Previous manifest.json (or its directory) for state:modified selection.",
)
@click.option("--json", "json_output", is_flag=True, help=_JSON_RESULT_HELP)
@_project_context_options
@click.pass_context
def test(
    ctx: click.Context,
    select: str | None,
    exclude: str | None,
    store_failures: bool,
    state: Path | None,
    json_output: bool,
) -> None:
    """Run schema tests against materialized tables."""
    from .adapters import AdapterError
    from .checks import run_project_tests
    from .cli_services.check_payloads import tests_payload, tests_verdict
    from .cli_services.context import CONFIG_ERRORS as _CONFIG_ERRORS
    from .cli_services.context import ConfigClickError
    project_dir: Path = ctx.obj["project_dir"]
    profiles_dir = ctx.obj["profiles_dir"]
    target = ctx.obj["target"]
    try:
        results = run_project_tests(
            project_dir,
            select=select,
            exclude=exclude,
            target=target,
            profiles_dir=profiles_dir,
            store_failures=store_failures,
            state=state,
        )
    except _CONFIG_ERRORS as e:
        raise ConfigClickError(str(e)) from e
    except AdapterError as e:
        raise click.ClickException(str(e)) from e

    failed = sum(1 for r in results if r.status == "fail")
    session = result_session(ctx)
    session.finish(
        with_envelope(
            tests_payload(results),
            invocation_id=session.invocation_id,
            verdict=tests_verdict(results),
        ),
        exit_code=1 if failed else 0,
    )
    if json_output:
        ctx.exit(1 if failed else 0)

    if not results:
        click.echo("No tests defined.")
        return

    passed = sum(1 for r in results if r.status == "pass")
    warned = sum(1 for r in results if r.status == "warn")
    nw = column_width((r.model_name for r in results), minimum=22)
    tw = column_width((r.test_name for r in results), minimum=14)
    cw = column_width((r.column or "" for r in results), minimum=22)
    header = f"{'model':<{nw}}{'test':<{tw}}{'column':<{cw}}{'status':<8}{'message'}"
    click.echo(header)
    click.echo("-" * 90)
    for r in results:
        click.echo(
            f"{r.model_name:<{nw}}{r.test_name:<{tw}}{(r.column or ''):<{cw}}"
            f"{r.status:<8}{_test_message(r)}"
        )
    click.echo("-" * 90)
    summary = f"{passed} passed"
    if warned:
        summary += f", {warned} warned"
    summary += f", {failed} failed (of {len(results)})"
    click.echo(summary)
    if failed:
        ctx.exit(1)


@cli.command("eval")
@click.option(
    "--select",
    "select",
    default=None,
    help="Selector expression for search models, or search group names, to evaluate.",
)
@click.option(
    "--exclude", default=None, help="Selector expression, or search group names, to skip."
)
@click.option(
    "--compare",
    "compare",
    default=None,
    metavar="EXPR",
    help=(
        "Selector for two or more search models or search groups to score on the same "
        "golden set and report side by side, with each variant's delta from the baseline "
        "and the queries that moved. Writes target-path/retrieval_compare.json."
    ),
)
@click.option(
    "--baseline",
    default=None,
    metavar="MODEL",
    help="With --compare: the model deltas are measured from (default: the first selected).",
)
@click.option(
    "--bootstrap-seed",
    type=int,
    default=0,
    show_default=True,
    help="Seed for paired-bootstrap confidence intervals with --compare.",
)
@click.option(
    "--against",
    "against",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    metavar="PATH",
    help=(
        "A recorded retrieval_eval.json to compare this run with: per test and metric@k "
        "the delta, a bootstrap interval, and the queries that moved. Refused when the "
        "golden set or its query ids differ. Keep the file outside target-path, which "
        "this command overwrites."
    ),
)
@click.option(
    "--tolerance",
    type=click.FloatRange(min=0.0),
    default=None,
    metavar="FALL",
    help=(
        "With --against: exit 1 when any metric@k falls by more than FALL (absolute) "
        "from the recorded run. Without it the comparison only reports."
    ),
)
@click.option(
    "--max-group-fanout",
    type=click.IntRange(min=1, max=1000),
    default=16,
    show_default=True,
    help=(
        "Most members one query on a search group may search, as on `stel mcp serve`; "
        "a query that selects more fails the evaluation."
    ),
)
@click.option("--json", "as_json", is_flag=True, help="Print the eval artifact to stdout.")
@_verbose_option
@_project_context_options
@click.pass_context
def eval_(
    ctx: click.Context,
    select: str | None,
    exclude: str | None,
    compare: str | None,
    baseline: str | None,
    bootstrap_seed: int,
    against: Path | None,
    tolerance: float | None,
    max_group_fanout: int,
    as_json: bool,
    verbose: int,
    diagnostics_file: Path | None,
) -> None:
    """Run golden-set retrieval evaluations declared as `retrieval_tests:` on
    search models and search groups (issue #137): recall/precision/hit-rate/
    MRR/NDCG@k against labeled queries, plus hard policy-filter assertions.
    Writes target-path/retrieval_eval.json."""
    from .adapters import AdapterError
    from .cli_services.context import (
        CONFIG_ERRORS as _CONFIG_ERRORS,
    )
    from .cli_services.context import (
        ConfigClickError,
    )
    from .cli_services.context import (
        load_project_or_click as _load,
    )
    from .retrieval_compare import against_to_dict, compare_against_prior, format_against
    from .retrieval_eval import (
        RetrievalEvalError,
        load_retrieval_eval_artifact,
        run_retrieval_evaluation,
        write_retrieval_eval_artifact,
    )
    project_dir: Path = ctx.obj["project_dir"]
    profiles_dir = ctx.obj["profiles_dir"]
    target = ctx.obj["target"]
    _configure_output(verbose, diagnostics_file=diagnostics_file, json_output=as_json)
    if against is not None and compare is not None:
        raise click.UsageError("--against does not combine with --compare.")
    if tolerance is not None and against is None:
        raise click.UsageError("--tolerance only applies with --against.")
    if compare is not None:
        if select is not None or exclude is not None:
            raise click.UsageError(
                "--compare is itself the selection; --select/--exclude do not apply."
            )
        _eval_compare(
            ctx,
            project_dir,
            compare=compare,
            baseline=baseline,
            bootstrap_seed=bootstrap_seed,
            max_group_fanout=max_group_fanout,
            target=target,
            profiles_dir=profiles_dir,
            as_json=as_json,
        )
        return
    if baseline is not None:
        raise click.UsageError("--baseline only applies with --compare.")
    if bootstrap_seed != 0:
        raise click.UsageError("--bootstrap-seed only applies with --compare.")
    try:
        # Read before the run: the recorded file may be the artifact this run
        # overwrites, and a bad path should cost nothing.
        prior = load_retrieval_eval_artifact(against) if against is not None else None
        results = run_retrieval_evaluation(
            project_dir,
            select=select,
            exclude=exclude,
            target=target,
            profiles_dir=profiles_dir,
            max_group_fanout=max_group_fanout,
        )
    except _CONFIG_ERRORS as e:
        raise ConfigClickError(str(e)) from e
    except (RetrievalEvalError, AdapterError) as e:
        raise click.ClickException(str(e)) from e

    project, _sources, _models = _load(project_dir)
    report = None
    if prior is not None:
        try:
            report = compare_against_prior(prior, results, tolerance=tolerance)
        except RetrievalEvalError as e:
            # Nothing is written: the file on disk may be the baseline.
            raise click.ClickException(str(e)) from e
    artifact_path = write_retrieval_eval_artifact(
        project_dir,
        project,
        results,
        against=against_to_dict(report) if report is not None else None,
    )
    failed = sum(1 for r in results if r.status == "fail")
    regressed = report is not None and report.regressed()

    if not results:
        click.echo("No retrieval_tests defined.")
        return

    if as_json:
        click.echo(artifact_path.read_text(encoding="utf-8"))
        if failed or regressed:
            ctx.exit(1)
        return

    nw = column_width((r.model_name for r in results), minimum=22)
    tw = column_width((r.test_name for r in results), minimum=26)
    header = f"{'model':<{nw}}{'test':<{tw}}{'status':<8}{'thresholds'}"
    click.echo(header)
    click.echo("-" * 90)
    for r in results:
        threshold_summary = ", ".join(
            f"{t.key}={t.actual:.3f}(>={t.min:.3f}){'*' if t.status != 'pass' else ''}"
            for t in r.thresholds
        )
        click.echo(f"{r.model_name:<{nw}}{r.test_name:<{tw}}{r.status:<8}{threshold_summary}")
        fanout = r.fanout()
        if r.group is not None and fanout is not None:
            click.echo(
                f"    search group: {fanout[0]} to {fanout[1]} of {len(r.group.members)} "
                f"members searched per query (max {r.group.max_fanout})"
            )
        for violation in r.policy_violations:
            click.echo(
                f"    POLICY VIOLATION [{violation.query_id}] {violation.kind}: "
                f"{list(violation.ids)}"
            )
    click.echo("-" * 90)
    passed = sum(1 for r in results if r.status == "pass")
    warned = sum(1 for r in results if r.status == "warn")
    summary = f"{passed} passed"
    if warned:
        summary += f", {warned} warned"
    summary += f", {failed} failed (of {len(results)})"
    click.echo(summary)
    if report is not None:
        click.echo("")
        for line in format_against(report):
            click.echo(line)
        if regressed:
            click.echo("REGRESSION: a metric fell by more than the tolerance")
        elif tolerance is not None:
            click.echo("no metric fell by more than the tolerance")
        click.echo("")
    click.echo(f"Wrote {artifact_path}")
    if failed or regressed:
        ctx.exit(1)


def _eval_compare(
    ctx: click.Context,
    project_dir: Path,
    *,
    compare: str,
    baseline: str | None,
    bootstrap_seed: int,
    max_group_fanout: int,
    target: str | None,
    profiles_dir: Path | None,
    as_json: bool,
) -> None:
    """`stel eval --compare` (issue #532): the per-model evaluation for every
    selected variant, then one comparison against the baseline. Exits 1 when
    any side fails, exactly as the plain form does for that side alone."""
    from .adapters import AdapterError
    from .cli_services.context import (
        CONFIG_ERRORS as _CONFIG_ERRORS,
    )
    from .cli_services.context import (
        ConfigClickError,
    )
    from .cli_services.context import (
        load_project_or_click as _load,
    )
    from .retrieval_compare import (
        compare_retrieval_variants,
        format_comparison,
        write_retrieval_compare_artifact,
    )
    from .retrieval_eval import RetrievalEvalError, write_retrieval_eval_artifact
    try:
        comparison = compare_retrieval_variants(
            project_dir,
            compare=compare,
            baseline=baseline,
            target=target,
            profiles_dir=profiles_dir,
            bootstrap_seed=bootstrap_seed,
            max_group_fanout=max_group_fanout,
        )
    except _CONFIG_ERRORS as e:
        raise ConfigClickError(str(e)) from e
    except (RetrievalEvalError, AdapterError) as e:
        raise click.ClickException(str(e)) from e

    project, _sources, _models = _load(project_dir)
    write_retrieval_eval_artifact(project_dir, project, list(comparison.results))
    artifact_path = write_retrieval_compare_artifact(project_dir, project, comparison)
    failed = comparison.status() == "fail"
    if as_json:
        click.echo(artifact_path.read_text(encoding="utf-8"))
    else:
        for line in format_comparison(comparison):
            click.echo(line)
        click.echo(
            f"{len(comparison.models) - 1} variant(s) compared against "
            f"{comparison.baseline} on {len(comparison.tests)} test(s): "
            f"{comparison.status()}"
        )
        click.echo(f"Wrote {artifact_path}")
    if failed:
        ctx.exit(1)


@cli.command("emit-dbt-sources")
@click.option(
    "--source-name",
    default=None,
    help="dbt source name (default: dbt_ml_<project-name>).",
)
@click.option("--select", "select", default=None, help="Selector expression.")
@click.option("--exclude", default=None, help="Selector expression for nodes to skip.")
@click.option(
    "--output",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Output file (default: <target-path>/sources.yml).",
)
@click.option(
    "--dagster-meta",
    is_flag=True,
    help="Stamp meta.dagster.asset_key on each table so the emitted sources map "
    "cleanly onto dagster-dbt assets. Ignored by pure dbt.",
)
@_project_context_options
@click.pass_context
def emit_dbt_sources(
    ctx: click.Context,
    source_name: str | None,
    select: str | None,
    exclude: str | None,
    output: Path | None,
    dagster_meta: bool,
) -> None:
    """Write a dbt-compatible sources.yml declaring stel's materialized tables.

    Drop the output into a dbt project using the matching warehouse adapter so
    models can refer to stel tables via `{{ source(...) }}`. With
    --dagster-meta, each table also carries a Dagster asset key for the
    dagster-dbt integration.
    """
    from .cli_services.context import CONFIG_ERRORS as _CONFIG_ERRORS
    from .cli_services.context import ConfigClickError
    from .dbt_export import write_dbt_sources
    project_dir: Path = ctx.obj["project_dir"]
    profiles_dir = ctx.obj["profiles_dir"]
    target = ctx.obj["target"]
    try:
        path = write_dbt_sources(
            project_dir,
            source_name=source_name,
            select=select,
            exclude=exclude,
            output=output,
            target=target,
            profiles_dir=profiles_dir,
            dagster_meta=dagster_meta,
        )
    except _CONFIG_ERRORS as e:
        raise ConfigClickError(str(e)) from e
    click.echo(f"Wrote {path}")


@cli.command("codegen")
@click.option(
    "--output",
    "output",
    type=click.Path(file_okay=False, path_type=Path),
    required=True,
    help="Directory in the dbt project to write the shims + schema.yml into "
    "(e.g. <dbt-project>/models/stel).",
)
@click.option(
    "--source-name",
    default=None,
    help="Name used in the generated schema.yml (default: dbt_ml_<project-name>).",
)
@_project_context_options
@click.pass_context
def codegen(
    ctx: click.Context,
    output: Path,
    source_name: str | None,
) -> None:
    """Generate dbt Python-model shims + schema.yml from this stel project (#177).

    Emits one dbt Python model per extraction/transform model — each calls
    stel in-process via `stel.dbt_embed.materialize` — plus a schema.yml
    carrying the models' fields and tests. Point --output at a directory under
    your dbt project's model-paths so `dbt build` runs stel as native dbt
    nodes. Set STEL_PROJECT_DIR to this project when running dbt.
    """
    from .cli_services.context import CONFIG_ERRORS as _CONFIG_ERRORS
    from .cli_services.context import ConfigClickError
    from .dbt_embed.codegen import generate_dbt_models

    project_dir: Path = ctx.obj["project_dir"]
    try:
        written = generate_dbt_models(project_dir, output, source_name=source_name)
    except _CONFIG_ERRORS as e:
        raise ConfigClickError(str(e)) from e
    for path in written:
        click.echo(f"Wrote {path}")


def _grant_ttl_seconds(
    _ctx: click.Context, param: click.Parameter, value: str | None
) -> float | None:
    """`--grant-ttl-seconds` through the rule the gateway's
    `STEL_MCP_GRANT_TTL_SECONDS` uses, so the two cannot disagree (issue
    #1002): `click.FloatRange(min=1)` let `inf` and `nan` through."""
    if value is None:
        return None
    # Lazy, like the rest of `mcp serve`: the MCP server is an optional extra.
    from .mcp_server.grants import parse_grant_ttl_seconds

    try:
        return parse_grant_ttl_seconds(value, name="--grant-ttl-seconds")
    except ValueError as error:
        raise click.BadParameter(str(error), param=param) from error


@cli.group()
@_project_context_options
def mcp() -> None:
    """Serve governed document context to MCP clients."""


@mcp.command("serve")
@click.option(
    "--timeout-seconds",
    # Bounded here as well as in the settings model so an operator raising the
    # deadline learns the ceiling from the CLI, instead of from a validation
    # error after the server has been told to start (issue #461).
    type=click.FloatRange(min=0.1, max=_MAX_CONTEXT_TIMEOUT_SECONDS),
    default=_DEFAULT_CONTEXT_TIMEOUT_SECONDS,
    show_default=True,
)
@click.option(
    "--max-concurrency",
    type=click.IntRange(1, 64),
    default=4,
    show_default=True,
)
@click.option(
    "--max-requests-per-minute",
    type=click.IntRange(1, 100_000),
    default=120,
    show_default=True,
)
@click.option(
    "--max-requests-per-minute-per-principal",
    type=click.IntRange(1, 100_000),
    default=None,
    help=(
        "Each caller's share of --max-requests-per-minute, keyed by subject. "
        "Unset, the global cap is all there is and one caller can exhaust it "
        "for everyone. Requests with no resolvable principal share one "
        "anonymous bucket of this size."
    ),
)
@click.option(
    "--max-response-bytes",
    type=click.IntRange(1024, 10_000_000),
    default=256_000,
    show_default=True,
)
@click.option(
    "--max-scan-rows",
    type=click.IntRange(1, 1_000_000),
    default=10_000,
    show_default=True,
)
@click.option(
    "--transport",
    type=click.Choice(["stdio", "streamable-http", "sse"]),
    default="stdio",
    show_default=True,
    help="stdio for a local client; the others serve many callers over HTTP.",
)
@click.option("--host", default="127.0.0.1", show_default=True)
@click.option("--port", type=click.IntRange(1, 65535), default=8000, show_default=True)
@click.option(
    "--jwt-issuer",
    default=None,
    help=(
        "Verify each caller's bearer token was issued by this issuer. With "
        "--jwt-audience and --jwt-jwks-uri, identity comes from the token this "
        "server verified rather than from a header it was told to trust."
    ),
)
@click.option(
    "--jwt-audience",
    default=None,
    help=(
        "The audience every accepted token must name — this deployment. "
        "Required with --jwt-issuer: without it, a token a caller legitimately "
        "holds for another service is a valid token here."
    ),
)
@click.option(
    "--jwt-jwks-uri",
    default=None,
    help="HTTPS URL of the issuer's JWKS, used to verify token signatures.",
)
@click.option(
    "--introspection-endpoint",
    default=None,
    help=(
        "HTTPS URL of the issuer's RFC 7662 introspection endpoint. Use this "
        "instead of the --jwt-* flags when the authorization server issues "
        "opaque tokens that cannot be verified locally. Costs a round trip "
        "per token, cached briefly."
    ),
)
@click.option(
    "--introspection-issuer",
    default=None,
    help=(
        "The issuer every introspected token must name, when the response "
        "carries one."
    ),
)
@click.option(
    "--introspection-audience",
    default=None,
    help=(
        "The audience every introspected token must name — this deployment. "
        "An `active` token is only valid at the issuer, not necessarily for "
        "you, so an authorization server that omits `aud` cannot be used."
    ),
)
@click.option(
    "--introspection-client-id",
    default=None,
    help="Client id this server authenticates to the introspection endpoint with.",
)
@click.option(
    "--introspection-client-secret-env",
    default=None,
    help=(
        "Name of the environment variable holding the introspection client "
        "secret. The name, not the secret: a value passed on the command line "
        "is visible in the process list and the shell history."
    ),
)
@click.option(
    "--public-url",
    default=None,
    help=(
        "This deployment's externally reachable URL, e.g. "
        "https://stel.example/mcp. Required with either verifier: it is what "
        "the OAuth protected-resource metadata publishes and what a client is "
        "pointed at when it is challenged. Not derivable from --host/--port, "
        "which are what the process binds behind a proxy, not what a caller "
        "reaches."
    ),
)
@click.option(
    "--trust-proxy-principal-headers",
    is_flag=True,
    help=(
        "Take each caller's identity from X-Stel-Principal-Id and friends. "
        "ONLY safe when a proxy in front authenticates the caller and "
        "OVERWRITES those headers — reachable directly, any caller can claim "
        "any tenant. The weakest of the three options: prefer --jwt-* or "
        "--introspection-*, which verify the caller rather than trusting a "
        "hop in front of it."
    ),
)
@click.option(
    "--grants-relation",
    type=str,
    default=None,
    help=(
        "Warehouse relation of (subject_id, attribute, value) grants. When "
        "set, authorization is looked up by authenticated subject instead of "
        "being read from caller-supplied claim headers."
    ),
)
@click.option(
    "--grant-ttl-seconds",
    type=str,
    default=None,
    show_default="60",
    callback=_grant_ttl_seconds,
    help=(
        "How long a subject's grants are cached, from 1 to 3600 seconds. This "
        "is the ceiling on how long a revoked grant keeps applying."
    ),
)
@click.option(
    "--max-group-fanout",
    type=click.IntRange(min=1, max=1000),
    default=16,
    show_default=True,
    help="Maximum selected search-group members per query.",
)
@click.option(
    "--enforce-warehouse-identity",
    is_flag=True,
    default=False,
    help=(
        "Execute each caller's governed reads as the warehouse principal "
        "named by their reserved 'warehouse_identity' grant, so the warehouse "
        "refuses a query stel's filters should not have issued. Requires "
        "--grants-relation, and refuses to start on a warehouse that cannot "
        "connect as a named principal."
    ),
)
@_project_context_options
@click.pass_context
def mcp_serve(
    ctx: click.Context,
    transport: str,
    host: str,
    port: int,
    jwt_issuer: str | None,
    jwt_audience: str | None,
    jwt_jwks_uri: str | None,
    introspection_endpoint: str | None,
    introspection_issuer: str | None,
    introspection_audience: str | None,
    introspection_client_id: str | None,
    introspection_client_secret_env: str | None,
    public_url: str | None,
    trust_proxy_principal_headers: bool,
    timeout_seconds: float,
    max_concurrency: int,
    max_requests_per_minute: int,
    max_requests_per_minute_per_principal: int | None,
    max_response_bytes: int,
    max_scan_rows: int,
    grants_relation: str | None,
    grant_ttl_seconds: float | None,
    enforce_warehouse_identity: bool,
    max_group_fanout: int,
) -> None:
    """Run the read-only stel MCP server.

    Defaults to stdio, where the operator running the process is the
    principal. A network transport serves many callers, so it needs an
    identity per request and refuses to start without one.
    """
    from pydantic import ValidationError

    from .cli_services.context import CONFIG_ERRORS as _CONFIG_ERRORS
    from .cli_services.context import ConfigClickError
    from .mcp_server.authorization import AuthorizationError
    from .mcp_server.catalog import ArtifactCatalogError
    from .mcp_server.deployment import (
        IntrospectionIdentity,
        JwtIdentity,
        network_identity,
    )
    from .mcp_server.server import serve_network, serve_stdio
    from .mcp_server.service import ContextServerSettings
    from .mcp_server.tokens import TokenVerificationError

    jwt_settings = (jwt_issuer, jwt_audience, jwt_jwks_uri)
    introspection_settings = (
        introspection_endpoint,
        introspection_issuer,
        introspection_audience,
        introspection_client_id,
        introspection_client_secret_env,
    )
    verifying_jwt = any(jwt_settings)
    introspecting = any(introspection_settings)
    verifying_tokens = verifying_jwt or introspecting
    try:
        # Constructed inside the try: the per-principal-cap-under-global-cap
        # cross-field check raises pydantic's ValidationError, which is not
        # one of _CONFIG_ERRORS and was escaping as a bare traceback with exit
        # code 1 instead of the usual exit-2 configuration diagnostic (Codex
        # review, #466).
        settings = ContextServerSettings(
            timeout_seconds=timeout_seconds,
            max_concurrency=max_concurrency,
            max_requests_per_minute=max_requests_per_minute,
            max_requests_per_minute_per_principal=max_requests_per_minute_per_principal,
            max_response_bytes=max_response_bytes,
            max_scan_rows=max_scan_rows,
            max_group_fanout=max_group_fanout,
        )
        if enforce_warehouse_identity and grants_relation is None:
            # Checked here as well as in `from_project` so the operator gets
            # the usual exit-2 configuration diagnostic before any warehouse
            # work, rather than a traceback out of service construction.
            raise ConfigClickError(
                "--enforce-warehouse-identity needs --grants-relation: the "
                "warehouse identity a caller reads as is a reserved grant, so "
                "there is nowhere to look it up without a grants relation."
            )
        if transport == "stdio":
            if trust_proxy_principal_headers:
                raise ConfigClickError(
                    "--trust-proxy-principal-headers applies to a network "
                    "transport; stdio resolves its principal from the "
                    "operator's environment."
                )
            if verifying_tokens:
                # Refused rather than ignored: a flag that is accepted and
                # does nothing looks, from the outside, like authentication.
                raise ConfigClickError(
                    "Token verification (--jwt-* or --introspection-*) applies "
                    "to a network transport; stdio resolves its principal from "
                    "the operator's environment and would verify nothing."
                )
            serve_stdio(
                ctx.obj["project_dir"],
                target=ctx.obj["target"],
                profiles_dir=ctx.obj["profiles_dir"],
                grants_relation=grants_relation,
                grant_ttl_seconds=grant_ttl_seconds,
                enforce_warehouse_identity=enforce_warehouse_identity,
                settings=settings,
            )
            return
        identity = network_identity(
            transport=transport,
            jwt=JwtIdentity(
                issuer=jwt_issuer, audience=jwt_audience, jwks_uri=jwt_jwks_uri
            ),
            introspection=IntrospectionIdentity(
                endpoint=introspection_endpoint,
                issuer=introspection_issuer,
                audience=introspection_audience,
                client_id=introspection_client_id,
                client_secret_env=introspection_client_secret_env,
            ),
            public_url=public_url,
            trust_proxy_principal_headers=trust_proxy_principal_headers,
        )
        click.echo(
            f"Serving on {host}:{port} over {transport}. {identity.description}",
            err=True,
        )
        serve_network(
            ctx.obj["project_dir"],
            transport=transport,
            host=host,
            port=port,
            principal_resolver=identity.principal_resolver,
            token_verifier=identity.token_verifier,
            issuer_url=identity.issuer_url,
            public_url=identity.public_url,
            target=ctx.obj["target"],
            profiles_dir=ctx.obj["profiles_dir"],
            grants_relation=grants_relation,
            grant_ttl_seconds=grant_ttl_seconds,
            enforce_warehouse_identity=enforce_warehouse_identity,
            settings=settings,
        )
    except ValidationError as error:
        raise ConfigClickError(str(error)) from error
    except (
        ArtifactCatalogError,
        AuthorizationError,
        # `--enforce-warehouse-identity` against a warehouse that cannot
        # connect as a named principal refuses from `from_project` as a
        # `ValueError` once the profile resolves (#568). It is a
        # configuration mistake, so it exits 2 with a diagnostic rather than
        # a traceback.
        ValueError,
        *_CONFIG_ERRORS,
    ) as error:
        raise ConfigClickError(str(error)) from error
    except TokenVerificationError as error:
        # Raised at construction, before anything listens: a plaintext JWKS
        # URL or a blank issuer is a configuration mistake, not a runtime one.
        raise ConfigClickError(str(error)) from error


@cli.command("concept-cloud")
@click.option(
    "-o",
    "--output",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help=(
        "Where to write the self-contained HTML artifact. By default "
        "target/star_map/, with the bundle beside it, where `stel ui` shows it "
        "again (concept_cloud.html, demo.html or placeholder.html; the current "
        "directory when there is no project)."
    ),
)
@click.option(
    "--placeholder",
    is_flag=True,
    help="Render the tiny built-in placeholder bundle.",
)
@click.option(
    "--demo",
    is_flag=True,
    help="Render the sizable built-in economic-data demo bundle (~45 entities).",
)
@click.option(
    "--linking-model",
    default=None,
    help="Entity-linking model whose canonical_id rows become the cloud.",
)
@click.option(
    "--relation-model",
    default=None,
    help="Relation model whose rows become concept-to-concept edges.",
)
@click.option(
    "--entity-model",
    default=None,
    help="NLP entity model used to enrich labels/display text.",
)
@click.option(
    "--dbt-manifest",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Downstream dbt manifest.json to use as the DAG plane.",
)
@click.option(
    "--source-name",
    default=None,
    help=(
        "dbt source name the manifest declares, when it differs from the "
        "default (default: dbt_ml_<project-name>)."
    ),
)
@click.option(
    "--top-n",
    default=200,
    show_default=True,
    help="Cap the cloud to the N most frequent canonical concepts.",
)
@click.option(
    "--embed-model",
    default=None,
    help=(
        "Embed model over the linking mentions; bakes semantic 3D positions "
        "from mention-vector centroids (#345). Coordinates only — no vectors "
        "or text enter the bundle."
    ),
)
@click.option(
    "--with-query-log",
    is_flag=True,
    help=(
        "Derive a `retrieval` heat dimension (hot/warm/cold/never) from the "
        "MCP query log. Aggregate-only; absent log means no dimension."
    ),
)
@click.option(
    "--dimension",
    "dimensions",
    multiple=True,
    help=(
        "Categorical dimension from a concept-keyed column, as "
        "name=model.column (repeatable). Enum-field outputs fit directly."
    ),
)
@click.option(
    "--breakdown",
    "breakdowns",
    multiple=True,
    help=(
        "Count each concept's documents by a document-level field, as "
        "name=model.column (repeatable): the model is keyed `document_id`. "
        "The detail card shows who names the concept, e.g. its share of "
        "filings by sector."
    ),
)
@click.option(
    "--names-model",
    default=None,
    help=(
        "Model giving concepts their display names, keyed `canonical_id` with "
        "`display_name` and an optional `description`. Without it a concept "
        "shows its most frequent mention text."
    ),
)
@click.option(
    "--time-field",
    default=None,
    help=(
        "Column on the linking model carrying each mention's date or period. "
        "Adds per-period counts to concepts and edges so one artifact covers "
        "every period instead of one artifact per period."
    ),
)
@click.option(
    "--time-grain",
    type=click.Choice(["year", "quarter", "month"]),
    default="year",
    show_default=True,
    help="Period size for --time-field.",
)
@click.option(
    "--top-n-per-period",
    type=click.IntRange(min=0),
    default=0,
    show_default=True,
    help=(
        "Also keep the N biggest concepts *within* each period, on top of "
        "--top-n over the whole corpus. Ranking on totals trims exactly what "
        "a time axis is for: something that enters, dominates one period and "
        "is unremarkable across the corpus. Grows the bundle. Needs "
        "--time-field."
    ),
)
@click.option(
    "--context-model",
    default=None,
    help=(
        "Governed context model a card's `Show me a sentence` searches. The "
        "bundle carries the name only; the sentence is fetched on click from "
        "`--serve`, never baked into the artifact."
    ),
)
@click.option(
    "--serve",
    is_flag=True,
    help=(
        "After writing, serve the artifact on 127.0.0.1 so its cards can "
        "reach the source through this project's governed context service. "
        "Needs --context-model. Ctrl-C to stop."
    ),
)
@click.option(
    "--port",
    default=8081,
    show_default=True,
    help="Port for --serve.",
)
@click.option(
    "--title",
    default=None,
    help='Page heading and browser-tab title (default: "stel star map").',
)
@click.option(
    "--subtitle",
    default=None,
    help=(
        'Text shown after the title (default: "· <project> · N concepts", '
        "computed from the bundle)."
    ),
)
@_verbose_option
@_project_context_options
@click.pass_context
def concept_cloud(
    ctx: click.Context,
    output: Path | None,
    placeholder: bool,
    demo: bool,
    linking_model: str | None,
    relation_model: str | None,
    entity_model: str | None,
    dbt_manifest: Path | None,
    source_name: str | None,
    top_n: int,
    embed_model: str | None,
    with_query_log: bool,
    dimensions: tuple[str, ...],
    breakdowns: tuple[str, ...],
    names_model: str | None,
    time_field: str | None,
    time_grain: str,
    top_n_per_period: int,
    context_model: str | None,
    serve: bool,
    port: int,
    title: str | None,
    subtitle: str | None,
    verbose: int,
    diagnostics_file: Path | None,
) -> None:
    """Render the self-contained 3D concept-cloud artifact (#255).

    Pass ``--linking-model`` to export a real project's concepts (optionally with
    ``--relation-model``/``--entity-model`` and a downstream ``--dbt-manifest``),
    ``--demo`` for the sizable built-in example, or ``--placeholder`` for the
    minimal one.

    ``--context-model`` plus ``--serve`` adds the reach-the-source affordance
    (#678): the card fetches one sentence per concept from the project's
    governed context service while the server runs.
    """
    from .adapters import AdapterError
    from .cli_services.context import CONFIG_ERRORS as _CONFIG_ERRORS
    from .cli_services.context import ConfigClickError
    from .concept_cloud import (
        ConceptCloudExportError,
        TimeGrain,
        demo_export,
        export_concept_cloud,
        placeholder_export,
    )
    from .star_map import star_map_dir
    _configure_output(verbose, diagnostics_file=diagnostics_file)
    # Checked before the export, which reads the warehouse and can run for
    # hours: being told the flags do not combine is worth nothing afterwards.
    if serve and not context_model:
        raise click.ClickException(
            "--serve reaches the source through a context model, so it needs "
            "--context-model <model>. To view an artifact without one, open "
            "the HTML file directly."
        )
    # Refused rather than ignored. The built-in bundles return before the
    # export below, so either flag passed with one would silently do nothing,
    # and their concepts are samples no project's index contains. One check
    # covers both, because --serve without --context-model is already refused
    # above.
    if context_model and (placeholder or demo):
        raise click.ClickException(
            "--context-model names a model in your own project, so it does "
            "not apply to the built-in --placeholder or --demo bundle. "
            "Export with --linking-model to reach a project's own concepts."
        )
    # Resolved before the export too: a project that does not load should say so
    # now, not after a long warehouse read.
    try:
        maps = star_map_dir(ctx.obj["project_dir"])
    except _CONFIG_ERRORS as e:
        raise ConfigClickError(str(e)) from e
    if output is None:
        stem = "demo" if demo else "placeholder" if placeholder else "concept_cloud"
        output = (maps or Path()) / f"{stem}.html"
    if placeholder or demo:
        bundle = demo_export() if demo else placeholder_export()
        written = _write_star_map(bundle, output, maps, title=title, subtitle=subtitle)
        click.echo(
            f"Wrote {'demo' if demo else 'placeholder'} concept-cloud artifact "
            f"({len(bundle.concepts)} concepts) to {written}"
        )
        return
    if not linking_model:
        raise click.ClickException(
            "Pass --linking-model <model> to export a project's concepts, "
            "or --demo / --placeholder for a built-in bundle."
        )
    dimension_specs = _named_specs("--dimension", dimensions)
    breakdown_specs = _named_specs("--breakdown", breakdowns)
    try:
        export = export_concept_cloud(
            ctx.obj["project_dir"],
            linking_model=linking_model,
            relation_model=relation_model,
            entity_model=entity_model,
            dbt_manifest=dbt_manifest,
            source_name=source_name,
            target=ctx.obj["target"],
            profiles_dir=ctx.obj["profiles_dir"],
            top_n=top_n,
            embed_model=embed_model,
            with_query_log=with_query_log,
            dimension_specs=dimension_specs or None,
            breakdown_specs=breakdown_specs or None,
            names_model=names_model,
            time_field=time_field,
            time_grain=cast(TimeGrain, time_grain),
            top_n_per_period=top_n_per_period,
            context_model=context_model,
        )
    except (ConceptCloudExportError, AdapterError, *_CONFIG_ERRORS) as e:
        raise ConfigClickError(str(e)) from e
    written = _write_star_map(export, output, maps, title=title, subtitle=subtitle)
    click.echo(
        f"Wrote concept-cloud artifact ({len(export.concepts)} concepts) to {written}"
    )
    if serve:
        _serve_concept_cloud(ctx, export, written, port=port)


def _write_star_map(
    export: ConceptCloudExport,
    output: Path,
    maps: Path | None,
    *,
    title: str | None,
    subtitle: str | None,
) -> Path:
    """Write the HTML, with the bundle beside it when it lands in `maps`."""
    from .concept_cloud import write_concept_cloud
    from .star_map import StarMapError, bundle_destination

    try:
        bundle = bundle_destination(output, maps)
    except StarMapError as e:
        raise click.ClickException(str(e)) from e
    if bundle is not None:
        # First, so an interrupted write never leaves a map `stel clean` cannot
        # recognize as its own.
        bundle.parent.mkdir(parents=True, exist_ok=True)
        bundle.write_text(export.to_json(), encoding="utf-8")
    return write_concept_cloud(export, output, title=title, subtitle=subtitle)


def _serve_concept_cloud(
    ctx: click.Context, export: ConceptCloudExport, artifact: Path, *, port: int
) -> None:
    """Hand off to the loopback viewer server (#678).

    Imported here rather than at module scope: it pulls in the context
    service and the catalog, which no other `stel` invocation needs.
    """
    from .adapters import AdapterError
    from .cli_services.context import CONFIG_ERRORS as _CONFIG_ERRORS
    from .cli_services.context import ConfigClickError
    from .concept_cloud.serve import ConceptCloudServeError, serve_concept_cloud
    from .mcp_server.catalog import ArtifactCatalogError

    try:
        serve_concept_cloud(
            export,
            artifact,
            project_dir=ctx.obj["project_dir"],
            target=ctx.obj["target"],
            profiles_dir=ctx.obj["profiles_dir"],
            port=port,
        )
    except ConceptCloudServeError as e:
        raise click.ClickException(str(e)) from e
    except (AdapterError, ArtifactCatalogError, *_CONFIG_ERRORS) as e:
        raise ConfigClickError(str(e)) from e


@cli.command("graph-export")
@click.option(
    "-o",
    "--output",
    type=click.Path(file_okay=False, path_type=Path),
    default=Path("graph_export"),
    show_default=True,
    help=(
        "Directory to write the per-document nodes/ and edges/ shards and "
        "graph_manifest.json to; an earlier export there is updated in place."
    ),
)
@click.option(
    "--format",
    "graph_format",
    type=click.Choice(_GRAPH_FORMATS),
    default="jsonl",
    show_default=True,
    help=(
        "Shard format. `jsonld` and `turtle` write the same graph as RDF and "
        "need the `rdf` extra (pip install 'stel[rdf]'); `graphiti` writes "
        "Graphiti's records for `stel graph-load` and needs the `graphiti` "
        "extra (pip install 'stel[graphiti]'). An export directory keeps "
        "one format."
    ),
)
@click.option(
    "--linking-model",
    required=True,
    help="Entity-linking model (link_entities output) whose matched links become nodes.",
)
@click.option(
    "--relation-model",
    required=True,
    help="Relation model (extract_relations output) whose asserted rows become edges.",
)
@click.option(
    "--entity-name",
    required=True,
    help=(
        "The entity_name your governed metrics and context_entity_links use "
        "(e.g. `system`). It is part of every node's entity_id, so a different "
        "value gives ids that do not join."
    ),
)
@_verbose_option
@_project_context_options
@click.pass_context
def graph_export(
    ctx: click.Context,
    output: Path,
    graph_format: str,
    linking_model: str,
    relation_model: str,
    entity_name: str,
    verbose: int,
    diagnostics_file: Path | None,
) -> None:
    """Export linked entities and relations as a graph (#762).

    Writes nodes keyed by the agent-context ``entity_id`` and one edge per
    extracted fact, each naming its document and extractor version, as one
    shard per document, plus a manifest. The shards are JSON Lines, or with
    --format jsonld / turtle the same graph as RDF (needs ``stel[rdf]``), or
    with --format graphiti Graphiti's records (needs ``stel[graphiti]``). A
    re-export rewrites only the documents that changed and removes those that
    left the source. Reads only the two models' output tables.
    """
    from .adapters import AdapterError
    from .cli_services.context import CONFIG_ERRORS as _CONFIG_ERRORS
    from .cli_services.context import ConfigClickError
    from .graph_export import GraphExportError, export_graph
    _configure_output(verbose, diagnostics_file=diagnostics_file)
    try:
        result = export_graph(
            ctx.obj["project_dir"],
            linking_model=linking_model,
            relation_model=relation_model,
            entity_name=entity_name,
            output_dir=output,
            graph_format=graph_format,
            target=ctx.obj["target"],
            profiles_dir=ctx.obj["profiles_dir"],
        )
    except (GraphExportError, AdapterError, *_CONFIG_ERRORS) as e:
        raise ConfigClickError(str(e)) from e
    skipped = sum(result.edges_skipped.values())
    click.echo(
        f"Wrote graph ({result.documents} documents, {result.node_rows} node rows, "
        f"{result.edges} edges"
        f"{f', {skipped} relations skipped' if skipped else ''}) to {result.output_dir}: "
        f"{result.shards_written} shards written, {result.shards_unchanged} unchanged, "
        f"{result.shards_removed} removed"
    )


@cli.command("graph-load")
@click.argument("export_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option(
    "--neo4j-uri",
    required=True,
    help="Bolt URI of the Neo4j database behind the Graphiti store (e.g. bolt://localhost:7687).",
)
@click.option("--neo4j-database", default=None, help="Database name (default: neo4j).")
@_verbose_option
def graph_load(
    export_dir: Path,
    neo4j_uri: str,
    neo4j_database: str | None,
    verbose: int,
    diagnostics_file: Path | None,
) -> None:
    """Load a `graph-export --format graphiti` directory into a Graphiti store.

    Saves each document's episode, entities and facts with graphiti-core, so the
    export loads with no hand transformation (needs ``stel[graphiti]``). The
    Neo4j credentials are read from the NEO4J_USER and NEO4J_PASSWORD
    environment variables, never from a flag. Loading twice leaves one copy.
    """
    from .cli_services.context import ConfigClickError
    from .graph_load import GraphLoadError, load_into_neo4j
    _configure_output(verbose, diagnostics_file=diagnostics_file)
    user = os.environ.get("NEO4J_USER")
    password = os.environ.get("NEO4J_PASSWORD")
    if not user or not password:
        raise click.UsageError("set NEO4J_USER and NEO4J_PASSWORD to load into Neo4j")
    try:
        result = load_into_neo4j(
            export_dir, uri=neo4j_uri, user=user, password=password, database=neo4j_database
        )
    except GraphLoadError as e:
        raise ConfigClickError(str(e)) from e
    click.echo(
        f"Loaded graph ({result.documents} documents: {result.entities} entity saves, "
        f"{result.episodes} episodes, {result.mentions} mentions, {result.edges} facts)"
    )


def _named_specs(flag: str, raws: tuple[str, ...]) -> dict[str, str]:
    """`name=model.column` values of a repeatable flag, by name."""
    specs: dict[str, str] = {}
    for raw in raws:
        name, _, spec = raw.partition("=")
        if not name or not spec:
            raise click.ClickException(f"{flag} must be name=model.column, got {raw!r}")
        specs[name] = spec
    return specs


@cli.group()
@_project_context_options
def docs() -> None:
    """Generate or serve a static docs site for the project."""


@docs.command("generate")
@click.option(
    "--output",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Output dir (default: <target-path>/docs).",
)
@_project_context_options
@click.pass_context
def docs_generate(ctx: click.Context, output: Path | None) -> None:
    """Render target/docs/*.html driven by manifest.json + run_results.json."""
    from .cli_services.context import ConfigClickError
    from .config import ConfigError
    from .docs import DocsError, generate_docs
    from .profile import ProfileError
    project_dir: Path = ctx.obj["project_dir"]
    profiles_dir = ctx.obj["profiles_dir"]
    target = ctx.obj["target"]
    try:
        result = generate_docs(
            project_dir,
            target=target,
            profiles_dir=profiles_dir,
            output_dir=output,
        )
    except (ConfigError, ProfileError) as e:
        raise ConfigClickError(str(e)) from e
    except DocsError as e:
        raise click.ClickException(str(e)) from e
    click.echo(f"Wrote {result.pages_written} page(s) to {result.output_dir}")


@docs.command("serve")
@click.option("--port", default=8080, show_default=True, help="HTTP port.")
@_project_context_options
@click.pass_context
def docs_serve(ctx: click.Context, port: int) -> None:
    """Serve the generated docs over http.server. Ctrl-C to stop."""
    from .cli_services.context import ConfigClickError
    from .config import ConfigError
    from .docs import DocsError, serve_docs
    project_dir: Path = ctx.obj["project_dir"]
    try:
        serve_docs(project_dir, port=port)
    except ConfigError as e:
        raise ConfigClickError(str(e)) from e
    except DocsError as e:
        raise click.ClickException(str(e)) from e


@cli.command("ui")
@click.option("--port", default=8765, show_default=True, help="HTTP port (loopback only).")
@click.option(
    "--sentences",
    is_flag=True,
    help=(
        "Let a star map's cards fetch `Show me a sentence`. Builds this "
        "project's governed context service, so it reads the warehouse and "
        "writes a query-log row per click. Off by default."
    ),
)
@click.option(
    "--previews",
    is_flag=True,
    help=(
        "Show up to 20 sample rows and the column types on each model page. "
        "Reads the warehouse through the profile's adapter, one bounded "
        "SELECT per model page view, leaving out columns the model withholds. "
        "Off by default."
    ),
)
@click.option(
    "--sessions",
    metavar="LANDING_DIR",
    type=click.Path(path_type=Path),
    default=None,
    help=(
        "Draw a map of agent sessions, the files they share and the context "
        "they retrieved, from the documents `stel transcripts sync --out "
        "LANDING_DIR` wrote. Shows no prompt or reply text. Off by default."
    ),
)
@_project_context_options
@click.pass_context
def ui(
    ctx: click.Context,
    port: int,
    sentences: bool,
    previews: bool,
    sessions: Path | None,
) -> None:
    """Serve a read-only operator view of target/ on loopback. Ctrl-C to stop.

    Shows the project, models and lineage, the last run, the plan and the
    pending report from the artifacts under target/. It runs nothing and
    opens no warehouse connection, unless `--sentences` or `--previews` is
    passed. `--sessions` also reads the transcript documents in the directory
    you name.
    """
    from .adapters import AdapterError
    from .cli_services.context import ConfigClickError
    from .config import ConfigError
    from .mcp_server.catalog import ArtifactCatalogError
    from .profile import ProfileError
    from .ui import UiError, serve_ui
    project_dir: Path = ctx.obj["project_dir"]
    try:
        serve_ui(
            project_dir,
            port=port,
            sentences=sentences,
            previews=previews,
            sessions=sessions,
            target=ctx.obj["target"],
            profiles_dir=ctx.obj["profiles_dir"],
        )
    except (ConfigError, AdapterError, ArtifactCatalogError, ProfileError) as e:
        raise ConfigClickError(str(e)) from e
    except UiError as e:
        raise click.ClickException(str(e)) from e


@cli.group(cls=ResultGroup)
@_project_context_options
def source() -> None:
    """Inspect sources (freshness, etc.)."""


def _empty_freshness(_flags: frozenset[str]) -> dict[str, Any]:
    from .cli_services.check_payloads import freshness_payload

    return freshness_payload([])


@source.command("freshness", cls=ResultCommand, empty_result=_empty_freshness)
@click.option("--json", "json_output", is_flag=True, help=_JSON_RESULT_HELP)
@_project_context_options
@click.pass_context
def source_freshness(ctx: click.Context, json_output: bool) -> None:
    """Check source freshness against configured warn/error thresholds."""
    from .adapters import AdapterError
    from .cli_services.check_payloads import freshness_payload, freshness_verdict
    from .cli_services.context import ConfigClickError
    from .config import ConfigError
    from .freshness import check_freshness
    from .profile import ProfileError
    from .sources import SourceError
    project_dir: Path = ctx.obj["project_dir"]
    profiles_dir = ctx.obj["profiles_dir"]
    target = ctx.obj["target"]
    try:
        results = check_freshness(
            project_dir, target=target, profiles_dir=profiles_dir
        )
    except (ConfigError, ProfileError) as e:
        raise ConfigClickError(str(e)) from e
    except (SourceError, AdapterError) as e:
        raise click.ClickException(str(e)) from e

    verdict = freshness_verdict(results)
    exit_code = 0 if verdict.error is None else 1
    session = result_session(ctx)
    session.finish(
        with_envelope(
            freshness_payload(results),
            invocation_id=session.invocation_id,
            verdict=verdict,
        ),
        exit_code=exit_code,
    )
    if json_output:
        ctx.exit(exit_code)

    if not results:
        click.echo("No sources defined.")
        return

    sw = column_width((r.source_name for r in results), minimum=24)
    stw = column_width((r.status for r in results), minimum=10)
    header = f"{'source':<{sw}}{'status':<{stw}}{'files':>8}{'age':>10}  {'message'}"
    click.echo(header)
    click.echo("-" * 90)
    for r in results:
        age = "-" if r.newest_age_seconds is None else f"{r.newest_age_seconds:.0f}s"
        click.echo(
            f"{r.source_name:<{sw}}{r.status:<{stw}}{r.file_count:>8}{age:>10}  {r.message}"
        )
    click.echo("-" * 90)
    failed = sum(1 for r in results if r.status == "fail")
    warned = sum(1 for r in results if r.status == "warn")
    nodata = sum(1 for r in results if r.status == "no_data")
    missing = sum(1 for r in results if r.status == "missing")
    passed = sum(1 for r in results if r.status == "pass")
    summary = f"{passed} pass"
    if warned:
        summary += f", {warned} warn"
    if failed:
        summary += f", {failed} fail"
    if nodata:
        summary += f", {nodata} no_data"
    if missing:
        summary += f", {missing} missing"
    click.echo(summary)
    ctx.exit(exit_code)


@cli.group()
@_project_context_options
def serving() -> None:
    """Inspect and recover serving-readiness state for search indexes."""


def _echo_serving_context(report: Any) -> None:
    """Name what the command resolved, before the ledger it produced.

    All three were already resolved and none of them were printed, so a
    command that defaulted onto the wrong target rendered a clean, confident
    answer about a store nobody had asked about (issue #511). The store
    location is the discriminator that makes it obvious: dev is a directory,
    prod is a bucket.

    ASCII only, like the rest of the ledger output.
    """
    click.echo(f"target:            {report.target}")
    click.echo(f"warehouse:         {report.warehouse}")
    click.echo(
        f"store:             {report.store_alias} ({report.store_type}) "
        f"{report.store_location}"
    )
    # Once a store can move, its location no longer says which logical store
    # this is; the declared identity does (issue #666).
    from .cli_services.serving import describe_identity

    click.echo(f"identity:          {describe_identity(report.store_identity)}")


@serving.command("status")
@click.argument("model_name")
@_project_context_options
@click.pass_context
def serving_status(ctx: click.Context, model_name: str) -> None:
    """Show the publication ledger for one search index."""
    import time

    from .adapters import AdapterError
    from .cli_services.context import ConfigClickError
    from .cli_services.serving import describe_mirror as _describe_mirror
    from .cli_services.serving import describe_publisher_claim as _describe_publisher
    from .cli_services.serving import describe_serving as _describe_serving
    from .cli_services.serving import serving_status as _serving_status
    from .config import ConfigError
    from .profile import ProfileError
    from .retrieval import ServingCoordinationError

    try:
        report = _serving_status(
            ctx.obj["project_dir"],
            profiles_dir=ctx.obj["profiles_dir"],
            target=ctx.obj["target"],
            model_name=model_name,
        )
    except (ConfigError, ProfileError) as e:
        raise ConfigClickError(str(e)) from e
    except (AdapterError, ServingCoordinationError) as e:
        raise click.ClickException(str(e)) from e
    _echo_serving_context(report)
    if not report.had_ledger_row:
        click.echo(
            f"note:              no ledger row for '{model_name}' in this "
            "warehouse. What follows is the default for an index it has "
            "never seen, not a record of one; check --target if you expected "
            "a published index."
        )
    entry = report.entry
    click.echo(f"status:            {entry.status}")
    click.echo(f"fencing_token:     {entry.fencing_token}")
    click.echo(f"active_generation: {entry.active_generation or '-'}")
    click.echo(f"active_collection: {entry.active_collection or '- (default)'}")
    # What the two lines above mean for a reader, in words (issue #617).
    click.echo(f"serving:           {_describe_serving(entry)}")
    click.echo(f"mirror:            {_describe_mirror(entry, mirror=report.store_mirror)}")
    # Who holds the claim and how long since they were heard from (issue
    # #621), where `active` used to stand in for both.
    click.echo(f"publisher:         {_describe_publisher(entry, now_epoch=int(time.time()))}")
    click.echo(f"query_leases:      {entry.query_leases}")
    click.echo(f"safe_error_code:   {entry.safe_error_code or '-'}")
    click.echo(
        "rows:              "
        f"inserted={entry.rows_inserted} updated={entry.rows_updated} "
        f"skipped={entry.rows_skipped} deleted={entry.rows_deleted}"
    )
    # Printed only while a publication holds the scope, which is the only time
    # it means anything: the completion write clears it, so a note here is a
    # live phase reporting itself (issue #635). Before this, a multi-hour
    # re-stamp left `rows:` showing the *previous* publish's counts and
    # nothing else moving, so "is it stuck?" could only be answered from
    # INFORMATION_SCHEMA.
    if entry.progress_note:
        click.echo(f"progress:          {entry.progress_note}")


@serving.command("recover")
@click.argument("model_name")
@click.option(
    "--owner-terminated",
    is_flag=True,
    help=(
        "Confirm every previous publisher and query process for this scope "
        "has been terminated. Recovery is refused without this confirmation."
    ),
)
@_project_context_options
@click.pass_context
def serving_recover(
    ctx: click.Context, model_name: str, owner_terminated: bool
) -> None:
    """Explicitly reassign serving authority after terminating the old owner.

    There is no timeout-based lease stealing: recovery advances the fencing
    token so any surviving process fails its next verification, clears all
    leases, and leaves the scope degraded (still serving the generation that
    was live) or failed (serving nothing) until the next successful publish.

    --owner-terminated is the operator's confirmation that every old owner is
    gone. It may be omitted in one case: the ledger names a publisher on this
    host whose PID and start time no longer match a running process, which is
    provable here (issue #621). Otherwise the refusal says what the ledger
    knows about the owner -- host, PID, label, last heartbeat -- so the
    confirmation is informed.
    """
    from .adapters import AdapterError
    from .cli_services.context import ConfigClickError
    from .cli_services.serving import describe_serving as _describe_serving
    from .cli_services.serving import serving_recover as _serving_recover
    from .config import ConfigError
    from .profile import ProfileError
    from .retrieval import ServingCoordinationError

    try:
        report = _serving_recover(
            ctx.obj["project_dir"],
            profiles_dir=ctx.obj["profiles_dir"],
            target=ctx.obj["target"],
            model_name=model_name,
            owner_terminated=owner_terminated,
        )
    except (ConfigError, ProfileError) as e:
        raise ConfigClickError(str(e)) from e
    except (AdapterError, ServingCoordinationError) as e:
        raise click.ClickException(str(e)) from e
    _echo_serving_context(report)
    if not report.had_ledger_row:
        click.echo(
            f"note:              '{model_name}' had no ledger row in this "
            "warehouse before recovery, so this reassigned authority over a "
            "scope that had never published. Check --target if you meant a "
            "different store."
        )
    click.echo(
        f"Recovered serving scope for '{model_name}' on target "
        f"'{report.target}': status={report.entry.status}, "
        f"fencing_token={report.entry.fencing_token}. "
        "Re-run `stel run` to publish."
    )
    click.echo(f"serving:           {_describe_serving(report.entry)}")


@serving.command("activate")
@click.argument("model_name")
@click.option(
    "--generation",
    "generation",
    required=True,
    help=(
        "The physical collection to serve, as `stel serving status` and the "
        "store name it (for example `...__g12fbc89e3823`, or the unsuffixed "
        "default collection)."
    ),
)
@click.option(
    "--rows-verified",
    is_flag=True,
    help=(
        "Confirm the collection's rows are the current corpus, so its "
        "publication state may be re-stamped at the current code version. "
        "Activation is refused without this confirmation."
    ),
)
@_project_context_options
@click.pass_context
def serving_activate(
    ctx: click.Context, model_name: str, generation: str, rows_verified: bool
) -> None:
    """Serve a physically complete generation without re-reading the corpus.

    A private generation holding every row, left behind by a publish that
    could not finish, is activated from the publication state stel recorded
    for it (issue #615): the collection must exist, match this model's
    configuration, hold no more rows than the upstream, and hold the rows its
    state names; its indices are built if missing; then it becomes the served
    generation. Nothing is read from the upstream but its schema and row count.

    A collection behind the upstream, or holding rows its state does not
    describe, is activated and the gap reported; the next incremental run
    publishes the one and re-checks the other (rows without state are marked
    so that run re-upserts or deletes them).

    Requires --target, and --rows-verified to accept the one claim this cannot
    check: that the rows are what the current code would publish, which is
    true after a release that changed only what the code_version hash reads.
    """
    from .adapters import AdapterError
    from .cli_services.context import ConfigClickError
    from .cli_services.serving import describe_serving as _describe_serving
    from .cli_services.serving import serving_activate as _serving_activate
    from .config import ConfigError
    from .execution.contracts import RunError
    from .profile import ProfileError
    from .retrieval import ServingCoordinationError

    try:
        outcome = _serving_activate(
            ctx.obj["project_dir"],
            profiles_dir=ctx.obj["profiles_dir"],
            target=ctx.obj["target"],
            model_name=model_name,
            generation=generation,
            rows_verified=rows_verified,
        )
    except (ConfigError, ProfileError) as e:
        raise ConfigClickError(str(e)) from e
    except (AdapterError, ServingCoordinationError, RunError) as e:
        raise click.ClickException(str(e)) from e
    _echo_serving_context(outcome.report)
    activation = outcome.activation
    click.echo(
        f"Activated '{activation.physical_collection}' for '{model_name}' on "
        f"target '{outcome.report.target}': {activation.rows} row(s), "
        f"fencing_token={activation.fencing_token}, "
        f"code_version={activation.code_version}."
    )
    click.echo(
        "state:             "
        f"{activation.state_rows_from_generation} row(s) from the generation's own "
        f"publication, {activation.state_rows_from_serving} filled from the "
        "serving scope"
    )
    if activation.rows_behind_upstream or activation.rows_without_state:
        # Said only when there is something to say: an index activated behind
        # the upstream is serving, and stale until the next incremental run,
        # which is what reconciles both numbers. The first is a net count --
        # a deletion and an insertion upstream cancel in it -- so it is worded
        # as the difference it is, not as the rows the run will write.
        click.echo(
            "pending:           "
            f"the upstream row count exceeds the collection's by "
            f"{activation.rows_behind_upstream} (net of deletions); "
            f"{activation.rows_without_state} held row(s) had no state and are "
            "marked unverified; the next incremental run reconciles both"
        )
    click.echo(f"serving:           {_describe_serving(outcome.report.entry)}")


@serving.command("migrate-scope")
@click.argument("model_name")
@click.option(
    "--from-path",
    "from_path",
    default=None,
    help=(
        "The location this index's store used to have, when the store has "
        "moved: its ledger row and publication state are keyed on where it "
        "was, so they are moved onto the scope the profile resolves now. Give "
        "the old `path` exactly as the profile carried it (for example "
        "`gs://bucket/lancedb`). Declare an `identity:` on the store as well, "
        "or the next move strands the scope again."
    ),
)
@_project_context_options
@click.pass_context
def serving_migrate_scope(
    ctx: click.Context, model_name: str, from_path: str | None
) -> None:
    """Move a search index's serving scope onto the one its profile resolves.

    Issue #355 re-keyed the retrieval serving scope from the physical
    collection to the logical one, so the ledger stays readable once a
    logical collection can have several physical generations behind it. An
    index published before that change keeps its ledger row and publication
    state under the old key, where nothing looks for it — and stel treats an
    index with unreachable state as unpublished, which means re-embedding it.

    `--from-path` covers the other way a scope is stranded: a store that moved
    (issue #666). A scope is keyed on the store's identity, which is derived
    from its location unless the profile declares an `identity:`, so copying a
    store to a cheaper location otherwise reads as a store that never
    published anything.

    Run this once per affected index. It is idempotent: a second run reports
    zero rows moved.
    """
    from .adapters import AdapterError
    from .cli_services.context import ConfigClickError
    from .cli_services.serving import serving_migrate_scope as _migrate
    from .config import ConfigError
    from .profile import ProfileError
    from .retrieval import ServingCoordinationError

    try:
        result = _migrate(
            ctx.obj["project_dir"],
            profiles_dir=ctx.obj["profiles_dir"],
            target=ctx.obj["target"],
            model_name=model_name,
            from_path=from_path,
        )
    except (ConfigError, ProfileError) as e:
        raise ConfigClickError(str(e)) from e
    except (AdapterError, ServingCoordinationError) as e:
        raise click.ClickException(str(e)) from e
    if not result["state_rows"] and not result["ledger_rows"]:
        click.echo(f"Nothing to migrate for '{model_name}'; scope is already current.")
        return
    click.echo(
        f"Migrated serving scope for '{model_name}': "
        f"ledger_rows={result['ledger_rows']} state_rows={result['state_rows']}"
    )


@serving.command("sync")
@click.argument("model_name")
@_project_context_options
@click.pass_context
def serving_sync(ctx: click.Context, model_name: str) -> None:
    """Copy the generation a search index serves to its store's mirror.

    Every successful publish and `serving activate` already ends with this
    when the store declares a `mirror:` (issue #666). Run it to retry a sync
    that failed, or to give an index published before the mirror existed its
    first copy. It copies only the files the mirror lacks, removes what the
    primary has pruned, and retires the mirror's superseded generations.

    The sync holds a query lease for its duration, so an in-place publish of
    the same index waits for it, as it would for any reader.
    """
    from .adapters import AdapterError
    from .cli_services.context import ConfigClickError
    from .cli_services.serving import describe_mirror as _describe_mirror
    from .cli_services.serving import serving_sync as _serving_sync
    from .config import ConfigError
    from .profile import ProfileError
    from .retrieval import RetrievalError

    try:
        outcome = _serving_sync(
            ctx.obj["project_dir"],
            profiles_dir=ctx.obj["profiles_dir"],
            target=ctx.obj["target"],
            model_name=model_name,
        )
    except (ConfigError, ProfileError) as e:
        raise ConfigClickError(str(e)) from e
    except (AdapterError, RetrievalError) as e:
        raise click.ClickException(str(e)) from e
    _echo_serving_context(outcome.report)
    sync = outcome.outcome
    click.echo(
        f"Synced '{sync.collection}' for '{model_name}': "
        f"{sync.copy.files_copied} file(s) copied ({sync.copy.bytes_copied} bytes), "
        f"{sync.copy.files_deleted} removed, {len(sync.retired)} superseded "
        "generation(s) retired."
    )
    if not sync.recorded:
        click.echo(
            "note:              a newer generation was activated during the copy; "
            "its own publish syncs it."
        )
    entry = outcome.report.entry
    click.echo(f"mirror:            {_describe_mirror(entry, mirror=outcome.report.store_mirror)}")


@serving.command("restore")
@click.argument("model_name")
@_project_context_options
@click.pass_context
def serving_restore(ctx: click.Context, model_name: str) -> None:
    """Bring the generation a search index serves back from its store's mirror.

    For a host whose primary lacks the index: a fresh machine, or one whose
    disk was lost (issue #666). The publication state is already in the
    warehouse, so once the bytes are back the index serves and the next
    incremental run reconciles from where the last one finished. Nothing is
    re-embedded.

    Restores only the generation the ledger serves, and only when the mirror
    holds exactly that generation. Never overwrites a file the primary
    already has. A store restored to a different path must declare the
    `identity:` it published under, or its serving record is not found.

    Requires --target.
    """
    from .adapters import AdapterError
    from .cli_services.context import ConfigClickError
    from .cli_services.serving import serving_restore as _serving_restore
    from .config import ConfigError
    from .profile import ProfileError
    from .retrieval import RetrievalError

    try:
        outcome = _serving_restore(
            ctx.obj["project_dir"],
            profiles_dir=ctx.obj["profiles_dir"],
            target=ctx.obj["target"],
            model_name=model_name,
        )
    except (ConfigError, ProfileError) as e:
        raise ConfigClickError(str(e)) from e
    except (AdapterError, RetrievalError) as e:
        raise click.ClickException(str(e)) from e
    _echo_serving_context(outcome.report)
    restore = outcome.outcome
    if not restore.copy.files_copied:
        click.echo(
            f"Nothing to restore for '{model_name}': the primary already holds "
            f"'{restore.collection}' at the served generation."
        )
        return
    click.echo(
        f"Restored '{restore.collection}' for '{model_name}': "
        f"{restore.copy.files_copied} file(s) ({restore.copy.bytes_copied} bytes). "
        "It is the served generation; queries can use it now."
    )


# Duplicated as literals rather than imported, because a Click decorator's
# default is evaluated at import and `stel.cli_services.grants` pulls the
# adapter and search stacks -- a cost every `stel --help` would pay for one
# string. `tests/test_grants_cli.py` pins both against their source of truth,
# so a rename fails a test rather than drifting.
_DEFAULT_GRANTS_RELATION = "stel_grants"
_WAREHOUSE_IDENTITY = "warehouse_identity"
_OPERATOR_BETWEEN = "between"


@cli.group()
@_project_context_options
def grants() -> None:
    """Administer the grants relation a governed MCP server authorizes from.

    `stel mcp serve --grants-relation` looks a caller's policy up by
    authenticated subject rather than trusting what the request carried. These
    commands are what write that relation.
    """


def _grants_relation_option(command: Callable[..., Any]) -> Callable[..., Any]:
    return click.option(
        "--relation",
        default=_DEFAULT_GRANTS_RELATION,
        show_default=True,
        help=(
            "Grants relation to administer. Must match the server's "
            "--grants-relation, or the server authorizes from a different table."
        ),
    )(command)


def _echo_grants_context(report: Any) -> None:
    """Name the relation and warehouse before the rows.

    An empty grant list is equally true of a subject with no access and of a
    relation the server never reads, and those are opposite outcomes. Same
    reasoning as `_echo_serving_context` (issue #511); ASCII only, to match.
    """
    click.echo(f"target:    {report.target}")
    click.echo(f"warehouse: {report.warehouse}")
    click.echo(f"relation:  {report.relation}")


def _echo_grant_rows(report: Any) -> None:
    if not report.rows:
        click.echo("grants:    (none)")
        return
    click.echo("grants:")
    for row in report.rows:
        marker = " (identity)" if row.attribute == _WAREHOUSE_IDENTITY else ""
        # An interval reads as a range, not an equality: rendering
        # `filing_date=2024-01-01/2025-12-31` invites reading it as a literal
        # value that happens to contain a slash.
        if row.operator == _OPERATOR_BETWEEN:
            click.echo(f"  {row.subject_id}  {row.attribute} in {row.value}{marker}")
            continue
        click.echo(f"  {row.subject_id}  {row.attribute}={row.value}{marker}")


def _run_grants(operation: Callable[[], Any]) -> Any:
    from .adapters import AdapterError
    from .cli_services.context import ConfigClickError
    from .config import ConfigError
    from .profile import ProfileError
    try:
        return operation()
    except (ConfigError, ProfileError) as e:
        raise ConfigClickError(str(e)) from e
    except AdapterError as e:
        raise click.ClickException(str(e)) from e


@grants.command("list")
@click.option("--subject", default=None, help="Show one subject only.")
@_grants_relation_option
@_project_context_options
@click.pass_context
def grants_list(ctx: click.Context, subject: str | None, relation: str) -> None:
    """Show the grants this target's relation holds."""
    from .cli_services.grants import list_grants

    report = _run_grants(
        lambda: list_grants(
            ctx.obj["project_dir"],
            profiles_dir=ctx.obj["profiles_dir"],
            target=ctx.obj["target"],
            relation=relation,
            subject=subject,
        )
    )
    _echo_grants_context(report)
    _echo_grant_rows(report)


@grants.command("show")
@click.argument("subject")
@_grants_relation_option
@_project_context_options
@click.pass_context
def grants_show(ctx: click.Context, subject: str, relation: str) -> None:
    """Show what one subject is permitted, and what it reads as."""
    from .cli_services.grants import list_grants

    report = _run_grants(
        lambda: list_grants(
            ctx.obj["project_dir"],
            profiles_dir=ctx.obj["profiles_dir"],
            target=ctx.obj["target"],
            relation=relation,
            subject=subject,
        )
    )
    _echo_grants_context(report)
    _echo_grant_rows(report)
    if not report.rows:
        click.echo(
            f"note:      '{subject}' holds no grants here, so a governed "
            "request from it is refused. Check --target and --relation if you "
            "expected otherwise."
        )


@grants.command("history")
@click.option("--subject", default=None, help="Show one subject only.")
@click.option(
    "--limit", default=50, show_default=True, help="Most recent entries to show."
)
@_grants_relation_option
@_project_context_options
@click.pass_context
def grants_history(
    ctx: click.Context, subject: str | None, limit: int, relation: str
) -> None:
    """Show recorded changes to the grants relation, newest first.

    `revoke` is a hard delete, so the grants relation holds only the present
    tense. This is what answers who was entitled to what, and since when.
    """
    from .cli_services.grants import grant_history

    report = _run_grants(
        lambda: grant_history(
            ctx.obj["project_dir"],
            profiles_dir=ctx.obj["profiles_dir"],
            target=ctx.obj["target"],
            relation=relation,
            subject=subject,
            limit=limit,
        )
    )
    click.echo(f"target:    {report.target}")
    click.echo(f"warehouse: {report.warehouse}")
    click.echo(f"relation:  {report.relation}")
    if not report.relation_exists:
        click.echo(
            "history:   (no audit relation here yet -- no change has been "
            "recorded against this target. Check --target and --relation if "
            "you expected some.)"
        )
        return
    if not report.entries:
        click.echo("history:   (none)")
        return
    click.echo("history:")
    for entry in report.entries:
        value = "" if entry.value is None else f"={entry.value}"
        click.echo(
            f"  {entry.logged_at}  {entry.action:<14} {entry.subject_id}  "
            f"{entry.attribute}{value}  rows={entry.rows_affected}  "
            f"by {entry.actor}"
        )
    click.echo(
        "note:      'by' is advisory -- anyone who can run this command can "
        "set STEL_GRANTS_ACTOR. It tells actors apart; it does not "
        "authenticate them."
    )


@grants.command("grant")
@click.argument("subject")
@click.argument("attribute")
@click.argument("value", required=False)
@click.option(
    "--interval",
    default=None,
    help=(
        "Permit a range instead of a literal, written '<lower>/<upper>' "
        "(e.g. 2024-01-01/2025-12-31). Use '..' for an open end. A subject "
        "may hold one interval per attribute."
    ),
)
@_grants_relation_option
@_project_context_options
@click.pass_context
def grants_grant(
    ctx: click.Context,
    subject: str,
    attribute: str,
    value: str | None,
    interval: str | None,
    relation: str,
) -> None:
    """Permit one value, or one interval, of a policy attribute for SUBJECT.

    Idempotent: re-granting what a subject already holds writes nothing.
    """
    from .cli_services.grants import grant as _grant

    report = _run_grants(
        lambda: _grant(
            ctx.obj["project_dir"],
            profiles_dir=ctx.obj["profiles_dir"],
            target=ctx.obj["target"],
            subject=subject,
            attribute=attribute,
            value=value,
            interval=interval,
            relation=relation,
        )
    )
    granted = value if interval is None else interval
    _echo_grants_context(report)
    _echo_grant_rows(report)
    if not report.rows_affected:
        click.echo(
            f"'{subject}' already held {attribute}={granted}; nothing was "
            "written, and nothing was recorded in the audit log."
        )
        return
    if interval is not None:
        click.echo(f"Granted '{subject}' the range {attribute} in {interval}.")
        return
    click.echo(f"Granted {attribute}={granted} to '{subject}'.")


@grants.command("revoke")
@click.argument("subject")
@click.argument("attribute")
@click.argument("value", required=False)
@_grants_relation_option
@_project_context_options
@click.pass_context
def grants_revoke(
    ctx: click.Context,
    subject: str,
    attribute: str,
    value: str | None,
    relation: str,
) -> None:
    """Remove one VALUE, or every value of ATTRIBUTE, for SUBJECT."""
    from .cli_services.grants import revoke as _revoke

    report = _run_grants(
        lambda: _revoke(
            ctx.obj["project_dir"],
            profiles_dir=ctx.obj["profiles_dir"],
            target=ctx.obj["target"],
            subject=subject,
            attribute=attribute,
            value=value,
            relation=relation,
        )
    )
    _echo_grants_context(report)
    _echo_grant_rows(report)
    if not report.rows_affected:
        click.echo(
            f"note:      nothing matched {attribute}"
            f"{'=' + value if value else ''} for '{subject}', so nothing was "
            "revoked. A typo in the subject looks exactly like this."
        )
        return
    click.echo(
        f"Revoked {report.rows_affected} row(s) of {attribute} from "
        f"'{subject}'. A running server keeps applying them for up to its "
        "--grant-ttl-seconds; restart it to cut that short."
    )


@grants.group("identity")
@_project_context_options
def grants_identity() -> None:
    """Administer the warehouse principal a subject's reads execute as.

    Separate from `grant` because `warehouse_identity` is not a policy value:
    it names the principal a governed read connects as (ADR-0010). A subject
    may hold many `tenant_id` grants; it may hold exactly one identity.
    """


@grants_identity.command("set")
@click.argument("subject")
@click.argument("principal")
@_grants_relation_option
@_project_context_options
@click.pass_context
def grants_identity_set(
    ctx: click.Context, subject: str, principal: str, relation: str
) -> None:
    """Make SUBJECT's governed reads execute as PRINCIPAL.

    Replaces any principal the subject already had, because a second one is a
    configuration error the server refuses rather than a second permission.
    """
    from .cli_services.grants import set_identity

    report = _run_grants(
        lambda: set_identity(
            ctx.obj["project_dir"],
            profiles_dir=ctx.obj["profiles_dir"],
            target=ctx.obj["target"],
            subject=subject,
            principal=principal,
            relation=relation,
        )
    )
    _echo_grants_context(report)
    _echo_grant_rows(report)
    click.echo(f"'{subject}' now reads as {principal}.")


@grants_identity.command("clear")
@click.argument("subject")
@_grants_relation_option
@_project_context_options
@click.pass_context
def grants_identity_clear(
    ctx: click.Context, subject: str, relation: str
) -> None:
    """Remove SUBJECT's warehouse identity.

    This denies the subject's governed reads under an enforcing server. It
    does not fall back to the operator's credentials: a missing identity must
    never read as unprotected.
    """
    from .cli_services.grants import clear_identity

    report = _run_grants(
        lambda: clear_identity(
            ctx.obj["project_dir"],
            profiles_dir=ctx.obj["profiles_dir"],
            target=ctx.obj["target"],
            subject=subject,
            relation=relation,
        )
    )
    _echo_grants_context(report)
    _echo_grant_rows(report)
    if not report.rows_affected:
        click.echo(f"note:      '{subject}' had no warehouse identity here.")
        return
    click.echo(
        f"Cleared the warehouse identity for '{subject}'. Under "
        "--enforce-warehouse-identity its governed reads are now refused."
    )


@cli.command()
@click.option(
    "--from-candidates",
    "relation",
    required=True,
    help="Relation holding candidate judgments, produced by the transcript project.",
)
@click.option(
    "--output",
    "output",
    required=True,
    type=click.Path(dir_okay=False, path_type=Path),
    help="Golden-set file to draft, e.g. golden_sets/context_search.yml.",
)
@click.option(
    "--promoted-by",
    "promoted_by",
    required=True,
    help="Who is promoting these rows. Recorded on every row as provenance.",
)
@click.option(
    "--context-model",
    "context_model",
    default=None,
    help=(
        "Draft only judgments of this context model. Required when the "
        "candidates span more than one index."
    ),
)
@click.option(
    "--write",
    is_flag=True,
    help="Write the draft. Without this it is printed and nothing changes.",
)
@click.option(
    "--force",
    is_flag=True,
    help="Overwrite an existing golden-set file, discarding its review.",
)
@_project_context_options
@click.pass_context
def promote(
    ctx: click.Context,
    relation: str,
    output: Path,
    promoted_by: str,
    context_model: str | None,
    write: bool,
    force: bool,
) -> None:
    """Draft a golden set from candidate judgments, for review (#380).

    This drafts; it does not promote. The file it writes is the artifact a
    human reads, edits and merges — nothing becomes a golden until that
    happens, and no eval reads the candidates it came from.

    Only ids an answer actually cited become `relevant_ids`. Ids that were
    returned and not cited are left out on purpose: an agent may use a chunk
    without naming it, so that is absence of evidence, not evidence of
    irrelevance.
    """
    from .adapters import AdapterError
    from .cli_services.context import ConfigClickError
    from .cli_services.promote import promote_from_candidates
    from .config import ConfigError
    from .profile import ProfileError

    try:
        rendered, draft = promote_from_candidates(
            ctx.obj["project_dir"],
            profiles_dir=ctx.obj["profiles_dir"],
            target=ctx.obj["target"],
            relation=relation,
            output=output,
            promoted_by=promoted_by,
            context_model=context_model,
            write=write,
            force=force,
        )
    except (ConfigError, ProfileError) as e:
        raise ConfigClickError(str(e)) from e
    except AdapterError as e:
        raise click.ClickException(str(e)) from e

    if not write:
        click.echo(rendered, nl=False)
    click.echo(
        f"{len(draft.drafted)} quer{'y' if len(draft.drafted) == 1 else 'ies'} "
        f"drafted{f' to {output}' if write else ''}."
    )
    # Shown for confirmation: a transcribed query is more faithful than a
    # remembered one, but it is still the reviewer who decides it is the
    # question this golden should ask (#380 constraint 2).
    for query in draft.drafted:
        source = "from corpus" if query.text_from_corpus else "NEEDS TEXT"
        click.echo(f"  {query.query_id} [{source}] {query.query_text}")
    needs_text = draft.needs_text
    if needs_text:
        click.echo(
            f"{len(needs_text)} quer"
            f"{'y' if len(needs_text) == 1 else 'ies'} captured no text; "
            "write the query each one asks before this set will load.",
            err=True,
        )
    for skipped in draft.skipped:
        click.echo(
            f"skipped {skipped.query_fingerprint[:12]}: {skipped.reason}", err=True
        )
    if not write:
        click.echo("Re-run with --write to draft the file.")


@cli.group()
def share() -> None:
    """Propose notes and agent sessions from a personal project to a group.

    A share is one file that you hand over. `propose` shows exactly what it
    would hold, `propose --accept` starts a 24-hour hold, and `send` checks
    everything again and writes the file. Nothing is sent by stel itself.

    A session is shared with --session, as its findings (a note you wrote
    about it) or with --transcript as the conversation itself. stel calls no
    model for either.
    """


_SESSION_OPTION = click.option(
    "--session",
    type=click.Path(path_type=Path),
    default=None,
    metavar="LANDED",
    help="Share an agent session: LANDED is its landed transcript, a JSON file that "
    "`stel transcripts sync` wrote into one of this project's sources. Every group "
    "record the session used is read from it and travels with the share.",
)

_TRANSCRIPT_OPTION = click.option(
    "--transcript",
    is_flag=True,
    help="With --session, share the conversation itself and not your findings. "
    "Sharing findings is not consent to this.",
)


_ORG_POLICY_OPTION = click.option(
    "--org-policy",
    type=click.Path(path_type=Path),
    default=None,
    help="The group's `sharing.yml`, such as one in a checkout of its repo. Read "
    "afresh each time, and used instead of the group's server. Without it, the "
    "server that `mcp-upstream` names in profiles.yml is asked.",
)


_NOT_A_CREDENTIAL_OPTION = click.option(
    "--not-a-credential",
    default=None,
    metavar="HASH",
    help="Go on although the text looks like it holds a credential, because you know it does "
    "not. HASH is the one the refusal printed, and covers that exact text only.",
)


@share.command("propose")
@click.argument("note", type=click.Path(path_type=Path), required=False)
@_SESSION_OPTION
@_TRANSCRIPT_OPTION
@click.option(
    "--access-group",
    "access_groups",
    multiple=True,
    required=True,
    help="A group that may read it. Repeat for more than one.",
)
@click.option(
    "--source",
    "source_context_ids",
    multiple=True,
    help="The context id of a group record you used. Repeat for more than one. The "
    "group checks these when the share arrives.",
)
@click.option("--title", default=None, help="Use this title, not the first `# ` heading.")
@_ORG_POLICY_OPTION
@click.option(
    "--accept",
    default=None,
    metavar="HASH",
    help="Start the hold for the content with this hash, as the dry run printed it.",
)
@_NOT_A_CREDENTIAL_OPTION
@_project_context_options
@click.pass_context
def share_propose(
    ctx: click.Context,
    note: Path | None,
    session: Path | None,
    transcript: bool,
    access_groups: tuple[str, ...],
    source_context_ids: tuple[str, ...],
    title: str | None,
    org_policy: Path | None,
    accept: str | None,
    not_a_credential: str | None,
) -> None:
    """Show what sharing NOTE would send, and start the hold with --accept.

    Without --accept this is a dry run: it writes nothing.

    With --session, NOTE is your findings file about that session: one `## `
    section per finding, each opening with a line like `Exchanges: 4, 7` that
    names the exchanges it rests on. With --session --transcript there is no
    NOTE, and --title names the share.
    """
    from .cli_services.share import (
        HOLD,
        format_time,
        preview_session_share,
        preview_share,
        propose_share,
    )

    _check_share_subject(note, session, transcript)
    if session is not None and source_context_ids:
        raise click.UsageError(
            "--source is for a note. A session's sources are read from its landed transcript"
        )
    project_dir: Path = ctx.obj["project_dir"]
    now = datetime.now(UTC)
    with _share_errors():
        if session is not None:
            preview = preview_session_share(
                project_dir,
                session=session,
                findings=note,
                access_groups=access_groups,
                title=title,
                org_policy=_org_policy_options(ctx, org_policy),
                not_a_credential=not_a_credential,
                now=now,
            )
        else:
            assert note is not None
            preview = preview_share(
                project_dir,
                note=note,
                access_groups=access_groups,
                source_context_ids=source_context_ids,
                title=title,
                org_policy=_org_policy_options(ctx, org_policy),
                not_a_credential=not_a_credential,
                now=now,
            )
        _echo_share_preview(preview)
        if preview.refusals:
            click.echo("\nThis cannot be shared:", err=True)
            for reason in preview.refusals:
                click.echo(f"  {reason}", err=True)
            ctx.exit(1)
        if accept is None:
            click.echo(
                "\nDry run: nothing was saved. To share exactly this, run the same command "
                f"with:\n{_cleared_flag(preview)}  --accept {preview.content_hash}"
            )
            return
        record = propose_share(
            project_dir, preview, title=title, accept=accept, now=now
        )
    assert record.pending is not None
    click.echo(
        f"\nProposed. It is on hold until {format_time(record.pending.proposed_at + HOLD)}, and "
        "nothing has left this machine.\nstel does not send it for you. After that, run "
        "`stel share send`. To cancel, run `stel share withdraw`."
    )
    if preview.cleared:
        click.echo(f"`stel share send` will need this again:\n{_cleared_flag(preview)}", nl=False)


def _check_share_subject(note: Path | None, session: Path | None, transcript: bool) -> None:
    """Which of a note, a session's findings or its transcript is meant."""
    if transcript and session is None:
        raise click.UsageError("--transcript needs --session")
    if transcript and note is not None:
        raise click.UsageError(
            "--transcript shares the conversation itself, so it takes no NOTE. Leave "
            "--transcript out to share your findings"
        )
    if note is None and not transcript:
        raise click.UsageError(
            "Missing argument 'NOTE'."
            if session is None
            else "--session needs NOTE, your findings file, or --transcript to share the "
            "conversation itself"
        )


@share.command("send")
@click.argument("note", type=click.Path(path_type=Path), required=False)
@_SESSION_OPTION
@_TRANSCRIPT_OPTION
@click.option(
    "--output",
    required=True,
    type=click.Path(path_type=Path),
    help="The submission file to create. An existing file is refused.",
)
@_ORG_POLICY_OPTION
@click.option(
    "--release-hold",
    is_flag=True,
    help="Send it although a `hold` rule applies. The 24 hours still have to pass.",
)
@_NOT_A_CREDENTIAL_OPTION
@_project_context_options
@click.pass_context
def share_send(
    ctx: click.Context,
    note: Path | None,
    session: Path | None,
    transcript: bool,
    output: Path,
    org_policy: Path | None,
    release_hold: bool,
    not_a_credential: str | None,
) -> None:
    """Write the submission file for NOTE, once its hold is over.

    The note and both policies are checked again first. If the note was edited
    or deleted, or a policy now refuses it, nothing is written.

    For a session, pass --session and no NOTE: its findings file is the one
    you proposed. What the session read is worked out again, and if that
    changed you have to propose it again.
    """
    from .cli_services.share import send_session_share, send_share

    if session is not None and note is not None:
        raise click.UsageError(
            "with --session, leave NOTE out: the findings file is the one you proposed"
        )
    if session is None:
        _check_share_subject(note, session, transcript)
    with _share_errors():
        if session is not None:
            sent = send_session_share(
                ctx.obj["project_dir"],
                session=session,
                content="transcript" if transcript else "findings",
                org_policy=_org_policy_options(ctx, org_policy),
                output=output,
                release_hold=release_hold,
                not_a_credential=not_a_credential,
                now=datetime.now(UTC),
            )
        else:
            assert note is not None
            sent = send_share(
                ctx.obj["project_dir"],
                note=note,
                org_policy=_org_policy_options(ctx, org_policy),
                output=output,
                release_hold=release_hold,
                not_a_credential=not_a_credential,
                now=datetime.now(UTC),
            )
    _echo_share_preview(sent.preview)
    click.echo(
        f"\nWrote {output}. Give it to whoever runs the group's project, then delete it: it is "
        "a copy of the text above, and withdrawing the share cannot reach it."
    )


@share.command("draft")
@click.option(
    "--session",
    "session",
    required=True,
    type=click.Path(path_type=Path, dir_okay=False),
    help="The session's landed transcript, a file in one of this project's local sources.",
)
@click.option(
    "--output",
    required=True,
    type=click.Path(path_type=Path, dir_okay=False),
    help="The note to create. A file that is already there is never replaced.",
)
@click.option(
    "--model",
    default="findings_draft",
    show_default=True,
    help="The `llm:` model that wrote the draft.",
)
@_project_context_options
@click.pass_context
def share_draft(ctx: click.Context, session: Path, output: Path, model: str) -> None:
    """Write a session's drafted findings to a new note for you to edit.

    Calls no model. The draft was written by this project's own `llm:` model
    on a `stel run`, if you turned it on; this copies it out of the warehouse.
    Read and correct it before you propose it: it is a model's guess at what
    the session found, and from here on it is your note."""
    from .cli_services.share import write_findings_draft

    with _share_errors():
        written = write_findings_draft(
            ctx.obj["project_dir"],
            session=session,
            model=model,
            output=output,
            target=ctx.obj["target"],
            profiles_dir=ctx.obj["profiles_dir"],
        )
    click.echo(f"Wrote a draft of session {written.session_id} to {output}")
    click.echo("A model wrote it. Read it against the session and correct it before sharing.")
    if written.problem is not None:
        click.echo(f"As written, `stel share propose` would refuse it: {written.problem}")


@share.command("status")
@_project_context_options
@click.pass_context
def share_status(ctx: click.Context) -> None:
    """List what you have proposed and shared, and whether each note changed."""
    from .cli_services.share import format_time
    from .cli_services.share import share_status as read_status

    with _share_errors():
        statuses = read_status(ctx.obj["project_dir"])
    if not statuses:
        click.echo("Nothing has been proposed or shared from this project.")
        return
    now = datetime.now(UTC)
    for status in statuses:
        record = status.record
        name, _ = _visible_on_stdout(status.name)
        click.echo(f"{name}  [{status.origin_id}]")
        if record.sent is not None:
            audience, _ = _visible_on_stdout(", ".join(record.sent.proposal.access_groups))
            click.echo(f"  file written {format_time(record.sent.sent_at)} for {audience}")
            if record.sent.withdrawn_at is not None:
                click.echo(
                    f"  withdrawal written {format_time(record.sent.withdrawn_at)}"
                )
        if status.ready_at is not None:
            state = "ready to send since" if now >= status.ready_at else "on hold until"
            click.echo(f"  proposal {state} {format_time(status.ready_at)}")
        withdrawn = record.sent is not None and record.sent.withdrawn_at is not None
        if status.original == "unchanged" or (withdrawn and record.pending is None):
            continue
        described = {
            "changed": "the note has changed since",
            "gone": "the note is gone or was moved",
            "unreadable": "the note can no longer be read as one to share",
        }[status.original]
        click.echo(
            f"  {described}: propose it again, or withdraw it with `stel share withdraw`"
        )


@share.command("withdraw")
@click.argument("note")
@click.option(
    "--output",
    type=click.Path(path_type=Path),
    default=None,
    help="The withdrawal file to create. Needed once a share was written.",
)
@_project_context_options
@click.pass_context
def share_withdraw(ctx: click.Context, note: str, output: Path | None) -> None:
    """Cancel the proposal for NOTE, or take back what you shared.

    NOTE is the note's path, or the id `stel share status` shows. During the
    hold nothing has left this machine, and cancelling is all there is to do.
    After that, --output writes a withdrawal file for the group.

    For a session, NOTE is the session id that `stel share status` shows. One
    withdrawal takes back its findings and its transcript, whichever were sent.
    """
    from .cli_services.share import withdraw_share

    with _share_errors():
        result = withdraw_share(
            ctx.obj["project_dir"], share=note, output=output, now=datetime.now(UTC)
        )
    if result.cancelled_proposal:
        click.echo("Cancelled the proposal. It was never written to a file.")
    if result.output is not None:
        click.echo(
            f"Wrote {result.output}. Give it to whoever runs the group's project. The group "
            "keeps its copy until they process it and the group's next build finishes.\n"
            "If you still have the submission file, delete it."
        )
    elif result.still_shared:
        click.echo(
            "An earlier version is still shared. To take it back, run this again with --output."
        )


def _org_policy_options(ctx: click.Context, path: Path | None) -> OrgPolicyOptions:
    from .cli_services.share import OrgPolicyOptions

    return OrgPolicyOptions(
        path=path, target=ctx.obj["target"], profiles_dir=ctx.obj["profiles_dir"]
    )


@contextmanager
def _share_errors() -> Iterator[None]:
    from .cli_services.context import ConfigClickError
    from .config import ConfigError

    try:
        yield
    except ConfigError as error:
        raise ConfigClickError(str(error)) from error


def _visible_on_stdout(text: str) -> tuple[str, int]:
    from .sharing.submission import visible_text

    # `sys.stdout` itself: it is what `click.echo` writes to, and Click's own
    # stream wrapper can report another encoding for the same pipe.
    return visible_text(text, encoding=sys.stdout.encoding or "ascii")


def _cleared_flag(preview: SharePreview) -> str:
    return f"  --not-a-credential {preview.content_hash}\n" if preview.cleared else ""


def _echo_cleared(
    cleared: tuple[CredentialFinding, ...], *, body_name: str, lines_before_body: int
) -> None:
    from .sharing.credentials import describe

    if not cleared:
        # Never "none": the check misses things.
        click.echo("Credentials: nothing was found")
        return
    click.echo("Credentials: you said these are NOT credentials:")
    for line in describe(cleared, body_name=body_name, lines_before_body=lines_before_body):
        click.echo(f"  {line}")


def _echo_share_preview(preview: SharePreview) -> None:
    """Everything the file holds about the note, with nothing hidden in it."""
    title, title_escapes = _visible_on_stdout(preview.title)
    body, body_escapes = _visible_on_stdout(preview.body)
    audience, _ = _visible_on_stdout(", ".join(preview.access_groups))
    verdict = preview.verdict
    click.echo(f"Title:      {title}")
    click.echo(f"Audience:   {audience}")
    _echo_share_sources(preview)
    if preview.session is not None:
        _echo_session_facts(preview.session.facts, preview.stated)
    for label, side in (("You:", verdict.person), ("Org:", verdict.org)):
        refs = f" ({', '.join(side.policy_refs)})" if side.policy_refs else ""
        version = f", policy {side.policy_version}" if side.policy_version else ""
        click.echo(f"{label:<12}{side.outcome.replace('_', ' ')}{refs}{version}")
    policy_source, _ = _visible_on_stdout(preview.org_policy_source)
    click.echo(f"Org policy: {policy_source}")
    _echo_rules(verdict)
    replaced = ", ".join(f"{count} {kind}" for kind, count in preview.replaced.items())
    click.echo(f"Redacted:   {replaced or 'nothing was found'}")
    _echo_cleared(
        preview.cleared,
        body_name=preview.body_name,
        lines_before_body=preview.note.lines_before_body,
    )
    if verdict.notify:
        click.echo(f"Tell:       {', '.join(verdict.notify)} (a rule asks for it; stel does not)")
    _echo_share_body(body)
    if title_escapes + body_escapes:
        click.echo(
            f"{title_escapes + body_escapes} hidden or unprintable character(s) are shown as "
            "backslash escapes; the file holds the characters themselves."
        )
    click.echo(f"Hash:       {preview.content_hash}")


def _echo_share_sources(preview: SharePreview) -> None:
    session = preview.session
    ids = preview.source_context_ids
    if session is None:
        if ids is None:
            click.echo("Sources:    none declared, so nothing checks the audience against them")
        else:
            click.echo(f"Sources:    {', '.join(ids)} (checked by the group on arrival)")
        return
    click.echo(f"Session:    {session.session_id} ({session.content})")
    if session.gap is not None:
        click.echo("Sources:    not known, so this session cannot be shared")
        return
    read_from = f"the session's {session.documents} landed document(s)"
    if not ids:
        click.echo(f"Sources:    none: {read_from} used no group record")
        return
    click.echo(
        f"Sources:    {', '.join(ids)} (every group record in {read_from}; checked by the "
        "group on arrival)"
    )


def _echo_session_facts(facts: SessionFacts, stated: StatedFacts | None) -> None:
    for label, values, gap, sent in (
        (
            "Repository:",
            facts.repositories,
            facts.repository_gap,
            stated is not None and stated.repositories is not None,
        ),
        (
            "Workflows:",
            facts.workflows,
            facts.workflow_gap,
            stated is not None and stated.workflows is not None,
        ),
    ):
        if values is None:
            click.echo(f"{label:<12}not known: {gap}")
            continue
        where = "sent, because an org rule matches on it" if sent else "not sent"
        click.echo(f"{label:<12}{', '.join(values) or 'none'} ({where})")


def _echo_rules(verdict: ShareVerdict) -> None:
    for number, rule in enumerate(verdict.rules):
        label = "" if number else "Rules:"
        click.echo(f"{label:<12}{rule.policy_ref} ({rule.action}) {rule.message}")


def _echo_share_body(visible: str) -> None:
    # A bar on every line, so no line of the note can pass for one of stel's.
    click.echo("Body:")
    for line in visible.split("\n"):
        click.echo(f"  | {line}")


@cli.command("intake")
@click.argument("file", type=click.Path(path_type=Path))
@click.option(
    "--from",
    "sender",
    required=True,
    metavar="SUBJECT",
    help="Who sent you the file, as their subject in the group's grants. You vouch for this: "
    "it becomes the owner, and nothing in the file can.",
)
@click.option(
    "--accept",
    default=None,
    metavar="HASH",
    help="Act on the review with this hash, as the first run printed it. Needs --target.",
)
@_NOT_A_CREDENTIAL_OPTION
@_project_context_options
@click.pass_context
def intake(
    ctx: click.Context,
    file: Path,
    sender: str,
    accept: str | None,
    not_a_credential: str | None,
) -> None:
    """Review a share someone sent the group, and land it with --accept.

    FILE is what `stel share send` or `stel share withdraw` wrote. Without
    --accept this writes nothing: it checks the file, redacts it again and shows
    exactly what would land. Read that as untrusted text, whoever sent it.
    """
    from .cli_services.intake import intake as run_intake
    from .sharing.intake import SessionWithdrawalReview, SubmissionReview

    with _share_errors():
        report = run_intake(
            ctx.obj["project_dir"],
            profiles_dir=ctx.obj["profiles_dir"],
            target=ctx.obj["target"],
            file=file,
            sender=sender,
            accept=accept,
            not_a_credential=not_a_credential,
            now=datetime.now(UTC),
        )
    review = report.review
    click.echo(f"Target:     {report.target} ({report.warehouse})")
    if isinstance(review, SubmissionReview):
        _echo_submission_review(review)
    elif isinstance(review, SessionWithdrawalReview):
        _echo_session_withdrawal_review(review)
    else:
        _echo_withdrawal_review(review)
    if review.refusals:
        click.echo("\nRefused. Nothing was written:", err=True)
        for reason in review.refusals:
            click.echo(f"  {reason}", err=True)
        ctx.exit(1)
    cleared_flag = (
        f"  --not-a-credential {review.row.submitted_content_hash}\n"
        if isinstance(review, SubmissionReview) and review.cleared
        else ""
    )
    is_share = isinstance(review, SubmissionReview)
    done = {
        "reviewed": "\nNothing was written. To accept exactly this, run the same command with:\n"
        f"{cleared_flag}  --accept {review.review_hash}",
        "unchanged": "\nThis has already landed. Nothing was written."
        if is_share
        else "\nThis was already taken back. Nothing was written.",
        "landed": "\nLanded. It becomes visible when the group's next build succeeds.\nDelete "
        "the file: it is a copy of the text, and a withdrawal cannot reach it.",
        "removed": "\nRemoved from `stel_shares`, and blocked: the same share cannot be accepted "
        "again.\nSearch no longer returns it. A server that is already running stops within 5 "
        "seconds.\nIts text is still in the warehouse until everything built from it is "
        "deleted. Do that now:\n"
        f"  stel revoke --target {report.target}\nDelete the submission file too.",
    }
    click.echo(done[review.outcome])


def _echo_submission_review(review: SubmissionReview) -> None:
    """Everything that would land, with nothing hidden in it."""
    from .cli_services.share import format_time

    row = review.row
    org = review.verdict.org
    title, title_escapes = _visible_on_stdout(row.title)
    body, body_escapes = _visible_on_stdout(row.body)
    audience, _ = _visible_on_stdout(", ".join(row.access_groups))
    owner, _ = _visible_on_stdout(row.owner_subject)
    click.echo(f"Title:      {title}")
    click.echo(f"Owner:      {owner} (you vouch for this)")
    click.echo(f"Audience:   {audience}")
    if row.kind in ("findings", "transcript"):
        click.echo(f"Session:    {row.origin_id} ({row.kind})")
        # The list is the sender's. Each id on it was checked; that nothing is
        # missing from it was not, and cannot be from here.
        listed = ", ".join(row.source_context_ids or ()) or "none"
        click.echo(
            f"Sources:    {listed} (as the sender's stel read them from the session's "
            "transcript)"
        )
        _echo_stated_facts(review.stated)
    elif row.source_context_ids is None:
        click.echo("Sources:    not recorded, so nothing checked the audience against them")
    else:
        click.echo(f"Sources:    {', '.join(row.source_context_ids)}")
    click.echo(f"Allowed by: {row.policy_ref or 'no rule'}")
    click.echo(f"Policy:     {row.policy_version or 'none'}")
    _echo_rules(review.verdict)
    if org.outcome == "hold":
        click.echo(f"On hold:    {', '.join(org.policy_refs)}. Accepting it releases the hold")
    replaced = ", ".join(f"{count} {kind}" for kind, count in review.replaced.items())
    click.echo(f"Redacted:   {replaced or 'nothing more was found'}")
    _echo_cleared(review.cleared, body_name="body", lines_before_body=0)
    if review.cleared_by_sender is not None:
        _echo_sender_claim(review.cleared_by_sender)
    if review.verdict.notify:
        click.echo(
            f"Tell:       {', '.join(review.verdict.notify)} (a rule asks for it; stel does not)"
        )
    click.echo("Revoked:    no. Nobody has taken this share or this content back")
    click.echo(f"Prepared:   {format_time(row.prepared_at)}")
    if review.previous is not None:
        click.echo(
            f"Replaces:   what landed {format_time(review.previous.accepted_at)}, "
            f"content {review.previous.content_hash}"
        )
    _echo_share_body(body)
    if title_escapes + body_escapes:
        click.echo(
            f"{title_escapes + body_escapes} hidden or unprintable character(s) are shown as "
            "backslash escapes; the row would hold the characters themselves."
        )
    click.echo(f"Share:      {row.share_id} ({row.kind} {row.origin_id})")
    click.echo(f"Submitted:  content {row.submitted_content_hash}")
    click.echo(f"Lands as:   content {row.content_hash}")


def _echo_stated_facts(stated: StatedFacts | None) -> None:
    for label, values in (
        ("Repository:", None if stated is None else stated.repositories),
        ("Workflows:", None if stated is None else stated.workflows),
    ):
        if values is None:
            click.echo(f"{label:<12}not stated")
        else:
            said = ", ".join(sorted(set(values))) or "none"
            click.echo(f"{label:<12}{said} (the sender says so; nothing here can check it)")


def _echo_sender_claim(claim: ClearedFindings) -> None:
    lines = claim.body_lines[:10]
    places = [
        *(["the title"] if claim.title else []),
        *([f"line {', '.join(map(str, lines))} of the body"] if lines else []),
        *(["more"] if len(claim.body_lines) > len(lines) else []),
    ]
    click.echo(
        f"Sender says: their stel found what looks like a credential in {' and '.join(places)}, "
        "and they\n  say it is not one. That is their claim. Read it yourself before accepting."
    )


def _echo_withdrawal_review(review: WithdrawalReview) -> None:
    from .cli_services.share import format_time

    owner, _ = _visible_on_stdout(review.owner_subject)
    click.echo("Withdrawal: removes one share, and needs no approval of its content")
    click.echo(f"Owner:      {owner} (you vouch for this)")
    click.echo(f"Share:      {review.share_id} ({review.origin_id})")
    if review.previous is not None:
        click.echo(
            f"Removes:    what landed {format_time(review.previous.accepted_at)}, "
            f"content {review.previous.content_hash}"
        )


def _echo_session_withdrawal_review(review: SessionWithdrawalReview) -> None:
    from .cli_services.share import format_time

    owner, _ = _visible_on_stdout(review.owner_subject)
    click.echo(
        "Withdrawal: removes every share of one agent session, and needs no approval of "
        "its content"
    )
    click.echo(f"Owner:      {owner} (you vouch for this)")
    click.echo(f"Session:    {review.origin_id}")
    for form in review.forms:
        click.echo(
            f"Removes:    its {form.kind}, share {form.share_id}, landed "
            f"{format_time(form.landed.accepted_at)}, content {form.landed.content_hash}"
        )


def _empty_revoke(_flags: frozenset[str]) -> dict[str, Any]:
    from .cli_services.revoke import empty_payload

    return empty_payload()


@cli.command("revoke", cls=ResultCommand, empty_result=_empty_revoke)
@click.option("--json", "json_output", is_flag=True, help=_JSON_RESULT_HELP)
@_verbose_option
@_project_context_options
@click.pass_context
def revoke(
    ctx: click.Context, json_output: bool, verbose: int, diagnostics_file: Path | None
) -> None:
    """Delete everything built from shares that people have taken back.

    Run it in the group's project after `stel intake` accepts a withdrawal, or on
    a schedule: stel knows what is due, and with nothing due it exits 0 and
    changes nothing. It builds every model that reads the shares, then searches
    for what was taken back and finishes only when it finds nothing. If it is
    stopped, run it again.
    """
    from .adapters import AdapterError
    from .cli_services.context import CONFIG_ERRORS as _CONFIG_ERRORS
    from .cli_services.context import ConfigClickError
    from .cli_services.revoke import RevokeRun
    from .cli_services.revoke import revoke as run_revoke
    from .retrieval import RetrievalError
    from .runner import RunError
    from .sharing.landing import LandingError
    from .sharing.warehouse_access import ShareWarehouseError

    session = result_session(ctx)
    run = RevokeRun(session.invocation_id)
    session.on_failure = run.payload
    _configure_output(verbose, diagnostics_file=diagnostics_file, json_output=json_output)
    try:
        verdict = run_revoke(
            ctx.obj["project_dir"],
            target=ctx.obj["target"],
            profiles_dir=ctx.obj["profiles_dir"],
            run=run,
            now=datetime.now(UTC),
        )
    except _CONFIG_ERRORS as error:
        raise ConfigClickError(str(error)) from error
    except (RunError, AdapterError) as error:
        raise _run_failure(error) from error
    except (LandingError, RetrievalError, ShareWarehouseError) as error:
        raise click.ClickException(str(error)) from error
    _note_diagnostics()
    exit_code = 0 if verdict.error is None else 1
    session.finish(run.payload(verdict), exit_code=exit_code)
    if not json_output:
        _echo_revoke(run, verdict)
    if exit_code:
        ctx.exit(exit_code)


def _echo_revoke(run: RevokeRun, verdict: Verdict) -> None:
    from .cli_services.revoke import LIMITS, describe

    if not run.shares:
        click.echo("Nothing to delete: every share that was taken back is finished.")
        return
    for share in run.shares:
        revocation = share.revocation
        owner, _ = _visible_on_stdout(revocation.owner_subject)
        click.echo(f"{share.status.upper()}  {revocation.kind} {revocation.origin_id} from {owner}")
        click.echo(f"  share {revocation.share_id}")
        for relation, count in revocation.found.items():
            click.echo(f"  held by {count} row(s) of {relation}")
        for relation, count in (share.left or {}).items():
            click.echo(f"  STILL in {relation}: {count}", err=True)
        for item in share.derived:
            click.echo(f"  look at: {_visible_on_stdout(describe(item))[0]}")
    for entry in run.downstream():
        click.echo(f"May hold a copy: {entry['name']} ({entry['type']})")
    for path in run.notices:
        click.echo(f"Notice for the person: {path}. stel sends it to nobody; hand it over")
    click.echo("stel cannot reach:")
    for limit in LIMITS:
        click.echo(f"  {limit}")
    if verdict.error is not None:
        click.echo(f"\nNot finished: {verdict.error.message}\n{verdict.error.action}", err=True)


@cli.group()
def suggest() -> None:
    """Propose context improvements from how agents use it (#361)."""


@suggest.command("dbt")
@click.option(
    "--from",
    "relation",
    required=True,
    help="Relation holding candidate suggestions, produced by the analysis project.",
)
@click.option(
    "--dbt-project",
    "dbt_project",
    required=True,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="dbt project directory to patch. Only models/**/*.yml is ever touched.",
)
@click.option(
    "--min-evidence",
    default=_DEFAULT_MIN_EVIDENCE,
    show_default=True,
    help="Distinct sessions required before a gap is worth proposing a change for.",
)
@click.option(
    "--write",
    is_flag=True,
    help="Apply the patch. Without this the diff is printed and nothing changes.",
)
@_project_context_options
@click.pass_context
def suggest_dbt(
    ctx: click.Context,
    relation: str,
    dbt_project: Path,
    min_evidence: int,
    write: bool,
) -> None:
    """Propose `description:` for dbt models agents keep having to read.

    Only absent descriptions are filled and only `description:` is touched, so
    a suggestion can add context but never overwrite it. Review the diff and
    merge it like any other change; stel does not commit.
    """
    from .adapters import AdapterError
    from .cli_services.context import ConfigClickError
    from .cli_services.suggest import suggest_dbt as _suggest_dbt
    from .config import ConfigError
    from .profile import ProfileError

    try:
        diff, outcomes = _suggest_dbt(
            ctx.obj["project_dir"],
            profiles_dir=ctx.obj["profiles_dir"],
            target=ctx.obj["target"],
            relation=relation,
            dbt_project_dir=dbt_project,
            min_evidence=min_evidence,
            write=write,
        )
    except (ConfigError, ProfileError) as e:
        raise ConfigClickError(str(e)) from e
    except AdapterError as e:
        raise click.ClickException(str(e)) from e

    applied = [outcome for outcome in outcomes if outcome.applied]
    if not applied:
        click.echo("No suggestions to apply.")
    else:
        click.echo(diff, nl=False)
        click.echo(
            f"{len(applied)} suggestion(s) "
            f"{'applied' if write else 'proposed'}."
        )
        if not write:
            click.echo("Re-run with --write to apply.")
    skipped = [outcome for outcome in outcomes if not outcome.applied]
    for outcome in skipped:
        click.echo(f"skipped {outcome.target}: {outcome.reason}", err=True)


@suggest.command("opportunities")
@click.option(
    "--since",
    type=click.DateTime(formats=["%Y-%m-%d"]),
    default=None,
    help="First day to read, in UTC. Default: 30 days, ending with --until.",
)
@click.option(
    "--until",
    type=click.DateTime(formats=["%Y-%m-%d"]),
    default=None,
    help="Last day to read, in UTC. Default: today.",
)
@click.option(
    "--min-people",
    type=click.IntRange(min=_DEFAULT_MIN_PEOPLE),
    default=_DEFAULT_MIN_PEOPLE,
    show_default=True,
    help="Different people a question must have failed before a group report shows it.",
)
@click.option(
    "--personal",
    is_flag=True,
    help=(
        "You are the only person using this project: show your own signals, marked "
        "personal. Ignored when the log names anyone else."
    ),
)
@click.option(
    "--include-query-text",
    is_flag=True,
    help="Put the question's text in the file, if the log has it. Needs --output.",
)
@click.option(
    "--output",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Write the report here, inside the project. Without this it is printed.",
)
@click.option(
    "--force", is_flag=True, help="Overwrite an existing report, discarding its review."
)
@_project_context_options
@click.pass_context
def suggest_opportunities(
    ctx: click.Context,
    since: datetime | None,
    until: datetime | None,
    min_people: int,
    personal: bool,
    include_query_text: bool,
    output: Path | None,
    force: bool,
) -> None:
    """Propose sources and processing from searches that found nothing (#1129).

    Reads the MCP query log and ranks the questions that came back empty, each
    with its evidence, its alternatives and a review date. The report is a file
    for a person to decide on: stel changes nothing and files nothing.
    """
    from .adapters import AdapterError
    from .cli_services.context import ConfigClickError
    from .cli_services.opportunities import find_opportunities
    from .config import ConfigError
    from .profile import ProfileError

    if include_query_text and output is None:
        raise click.UsageError(
            "--include-query-text needs --output: people's questions are written "
            "to a file you choose, never printed."
        )
    try:
        rendered, report = find_opportunities(
            ctx.obj["project_dir"],
            profiles_dir=ctx.obj["profiles_dir"],
            target=ctx.obj["target"],
            since=None if since is None else since.date(),
            until=None if until is None else until.date(),
            min_people=min_people,
            personal=personal,
            include_query_text=include_query_text,
            output=output,
            force=force,
            today=datetime.now(UTC).date(),
        )
    except (ConfigError, ProfileError) as e:
        raise ConfigClickError(str(e)) from e
    except AdapterError as e:
        raise click.ClickException(str(e)) from e

    if output is None:
        click.echo(rendered, nl=False)
        return
    click.echo(report.summary)
    for note in report.notes:
        click.echo(note, err=True)
    click.echo(f"Wrote {len(report.proposals)} proposal(s) to {output}.")


@cli.group()
def prompts() -> None:
    """Manage versioned prompt artifacts (issue #303)."""


@prompts.command("lock")
@click.option(
    "--force",
    is_flag=True,
    help="Re-lock released versions whose contents changed. Deliberate only.",
)
@_project_context_options
@click.pass_context
def prompts_lock(ctx: click.Context, force: bool) -> None:
    """Record every prompt version's contents in `prompts/lock.json`.

    Commit the lock: its diff is what makes a changed prompt visible in review,
    and `stel prompts check` is what makes it fail a build.
    """
    from .cli_services.context import ConfigClickError
    from .prompts import PromptLockError, lock_path, read_lock, write_lock
    project_dir: Path = ctx.obj["project_dir"]
    try:
        added, rewritten = write_lock(project_dir, force=force)
    except PromptLockError as error:
        raise ConfigClickError(str(error)) from error
    total = len(read_lock(project_dir))
    click.echo(
        f"Locked {total} prompt version(s) in "
        f"{lock_path(project_dir).relative_to(project_dir).as_posix()} "
        f"({added} added"
        + (f", {rewritten} re-locked" if rewritten else "")
        + ")."
    )


@prompts.command("check")
@_project_context_options
@click.pass_context
def prompts_check(ctx: click.Context) -> None:
    """Fail if a released prompt version changed, or the lock is stale.

    The CI gate for prompt immutability: editing a released version should be
    a failed build, not a silent reprocess. The fix is to add the next version.
    """
    from .cli_services.context import ConfigClickError
    from .prompts import PromptLockError, check_lock, read_lock
    project_dir: Path = ctx.obj["project_dir"]
    try:
        drift = check_lock(project_dir)
    except PromptLockError as error:
        raise ConfigClickError(str(error)) from error
    if not drift:
        click.echo(f"{len(read_lock(project_dir))} prompt version(s) unchanged.")
        return
    lines = "\n".join(item.describe() for item in drift)
    raise ConfigClickError(f"Prompt lock check failed:\n{lines}")


@cli.group()
def providers() -> None:
    """Inspect registered and discovered inference/embedding providers."""


@providers.command("list")
@click.option(
    "--output",
    type=click.Choice(["table", "json"]),
    default="table",
    show_default=True,
)
def providers_list(output: str) -> None:
    """List built-in and entry-point-discovered providers.

    Separately packaged providers load from the versioned entry-point groups
    (issue #71); plugins built against another provider contract version are
    shown as incompatible instead of being silently ignored.
    """
    from .providers import ProviderRegistrationError, provider_inventory

    try:
        entries = provider_inventory()
    except ProviderRegistrationError as e:
        raise click.ClickException(f"Provider plugin discovery failed: {e}") from e
    if output == "json":
        click.echo(
            json.dumps(
                [
                    {
                        "capability": entry.capability,
                        "name": entry.name,
                        "distribution": entry.distribution,
                        "status": entry.status,
                        "detail": entry.detail,
                    }
                    for entry in entries
                ],
                indent=2,
            )
        )
        return
    header = f"{'capability':<12}{'name':<20}{'distribution':<28}{'status':<14}detail"
    click.echo(header)
    click.echo("-" * 110)
    for entry in entries:
        click.echo(
            f"{entry.capability:<12}{entry.name:<20}{entry.distribution:<28}"
            f"{entry.status:<14}{entry.detail}"
        )


@cli.group(cls=ResultGroup)
def transcripts() -> None:
    """Convert agent-session transcripts into transcript/v1 landing files.

    Claude Code and Codex sessions become one reduced, exchange-structured
    JSON document each, ready to consume as an ordinary local json source
    (issue #360). Prose is kept; tool exhaust is reduced to name, argument
    fingerprint, outcome, and byte count.
    """


@transcripts.command("convert")
@click.argument(
    "paths",
    nargs=-1,
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
)
@click.option(
    "--out",
    "out_dir",
    required=True,
    type=click.Path(file_okay=False, path_type=Path),
    help="Landing directory for transcript/v1 documents.",
)
@click.option(
    "--capture-context-queries",
    is_flag=True,
    default=False,
    help="Record the query text of stel search_context calls, not just its "
    "fingerprint. Off by default, mirroring the query log's separate "
    "capture_query_text opt-in.",
)
@click.option(
    "--include-subagents",
    is_flag=True,
    default=False,
    help="Accept Claude Code subagent files (<session>/subagents/agent-*.jsonl), "
    "each landed as its own document. "
    "Off by default: every model reading the landing directory gains them.",
)
def transcripts_convert(
    paths: tuple[Path, ...],
    out_dir: Path,
    capture_context_queries: bool,
    include_subagents: bool,
) -> None:
    """Convert specific transcript files (assumed final, e.g. from a
    SessionEnd hook). The harness is detected per file."""
    from .transcripts import CopiedSubagentError, InvalidSessionIdError, convert_file
    from .transcripts.claude_code import is_subagent_file
    from .transcripts.reading import TranscriptReadError

    for path in paths:
        try:
            landed = convert_file(
                path,
                out_dir,
                capture_query=capture_context_queries,
                include_subagents=include_subagents,
            )
        except (
            InvalidSessionIdError,
            CopiedSubagentError,
            TranscriptReadError,
            OptionalDependencyError,
        ) as error:
            raise click.ClickException(str(error)) from error
        if landed is None and not include_subagents and is_subagent_file(path):
            raise click.ClickException(
                f"{path} is a Claude Code subagent's transcript. Pass "
                "--include-subagents to land it as its own document."
            )
        if landed is None:
            raise click.ClickException(
                f"Not a recognized agent transcript with conversation: {path}"
            )
        click.echo(f"wrote {landed}")


def _empty_sync(_flags: frozenset[str]) -> dict[str, Any]:
    from .cli_services.check_payloads import sync_payload

    return sync_payload(None)


@transcripts.command("sync", cls=ResultCommand, empty_result=_empty_sync)
@click.option(
    "--out",
    "out_dir",
    required=True,
    type=click.Path(file_okay=False, path_type=Path),
    help="Landing directory for transcript/v1 documents.",
)
@click.option(
    "--claude-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Claude Code projects directory [default: ~/.claude/projects].",
)
@click.option(
    "--codex-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Codex sessions directory [default: ~/.codex/sessions].",
)
@click.option(
    "--min-idle-seconds",
    type=click.FloatRange(min=0),
    default=None,
    help="Skip transcripts modified more recently than this — the live "
    "session rule [default: 300].",
)
@click.option(
    "--capture-context-queries",
    is_flag=True,
    default=False,
    help="Record the query text of stel search_context calls, not just its "
    "fingerprint. Off by default, mirroring the query log's separate "
    "capture_query_text opt-in.",
)
@click.option(
    "--include-subagents",
    is_flag=True,
    default=False,
    help="Also land each Claude Code subagent as its own document. "
    "Off by default: every model reading the landing directory gains them.",
)
@click.option(
    "--json",
    "json_output",
    is_flag=True,
    help="Print one JSON result to stdout on every exit: counts only, no path, "
    "title or text.",
)
@click.pass_context
def transcripts_sync(
    ctx: click.Context,
    out_dir: Path,
    claude_dir: Path | None,
    codex_dir: Path | None,
    min_idle_seconds: float | None,
    capture_context_queries: bool,
    include_subagents: bool,
    json_output: bool,
) -> None:
    """Scan the harness directories and convert every settled transcript.

    Reads Claude Code's `*.jsonl` and Codex's `*.jsonl` and `*.jsonl.zst`
    rollouts (compressed ones need the `zstd` extra before Python 3.14),
    following no symlink.

    Exits 1 when a transcript could not be landed, or when a folder named by
    --claude-dir or --codex-dir (or both default folders) does not exist."""
    from .cli_services.check_payloads import missing_dirs_verdict, sync_payload, sync_verdict
    from .transcripts import (
        DEFAULT_MIN_IDLE_SECONDS,
        default_claude_dir,
        default_codex_dir,
        sync_transcripts,
    )

    session = result_session(ctx)
    scan_claude = claude_dir if claude_dir is not None else default_claude_dir()
    scan_codex = codex_dir if codex_dir is not None else default_codex_dir()
    # A harness nobody uses has no default folder, and that is not a failure.
    # A folder someone named is: a drive that is not mounted must not pass for
    # "no sessions" (ADR-0096).
    named_missing = [
        option
        for option, named in (("--claude-dir", claude_dir), ("--codex-dir", codex_dir))
        if named is not None and not named.is_dir()
    ]
    if named_missing or not (scan_claude.is_dir() or scan_codex.is_dir()):
        verdict = missing_dirs_verdict(named_missing)
        session.finish(
            with_envelope(
                sync_payload(None), invocation_id=session.invocation_id, verdict=verdict
            ),
            exit_code=1,
        )
        assert verdict.error is not None
        click.echo(f"Error: {verdict.error.message}", err=True)
        ctx.exit(1)

    result = sync_transcripts(
        out_dir=out_dir,
        claude_dir=scan_claude,
        codex_dir=scan_codex,
        min_idle_seconds=(
            min_idle_seconds
            if min_idle_seconds is not None
            else DEFAULT_MIN_IDLE_SECONDS
        ),
        capture_query=capture_context_queries,
        include_subagents=include_subagents,
    )
    verdict = sync_verdict(result)
    exit_code = 0 if verdict.error is None else 1
    session.finish(
        with_envelope(sync_payload(result), invocation_id=session.invocation_id, verdict=verdict),
        exit_code=exit_code,
    )
    if not json_output:
        click.echo(f"wrote {len(result.written)} transcript document(s) to {out_dir}")
    if result.rejected:
        click.echo(
            f"skipped {len(result.rejected)} transcript(s) whose session id is not "
            "a plain identifier:",
            err=True,
        )
        for path in result.rejected:
            click.echo(f"  {path}", err=True)
    if result.copied:
        click.echo(
            f"skipped {len(result.copied)} subagent transcript(s) copied from another "
            "session; each is read under the session it ran in",
            err=True,
        )
    if result.unreadable:
        click.echo(
            f"could not read {len(result.unreadable)} transcript(s):", err=True
        )
        for error in result.unreadable:
            click.echo(f"  {error}", err=True)
    if result.needs_zstd:
        click.echo(
            f"left {len(result.needs_zstd)} compressed Codex rollout(s) (.jsonl.zst) "
            "unread: reading them needs the optional zstd module. Install it with: "
            "pip install 'stel[zstd]'",
            err=True,
        )
    if exit_code:
        ctx.exit(exit_code)


@cli.command()
@_project_context_options
@click.pass_context
def clean(ctx: click.Context) -> None:
    """Remove generated files under the project's target path.

    Known local artifacts are removed without invoking a warehouse-level reset.
    Configured databases and unknown files under target-path are preserved.
    """
    from .cli_services.context import ConfigClickError
    from .config import ConfigError
    from .runner import RunError, clean_project
    project_dir: Path = ctx.obj["project_dir"]
    try:
        path = clean_project(project_dir)
    except (ConfigError, RunError) as e:
        raise ConfigClickError(str(e)) from e
    click.echo(f"Cleaned generated artifacts under {path}")


@cli.command()
@click.option(
    "--dry-run",
    is_flag=True,
    help="Print the renames without performing them.",
)
@_project_context_options
@click.pass_context
def migrate(ctx: click.Context, dry_run: bool) -> None:
    """Rename stel's internal warehouse tables to their current names.

    Needed once per target built before the #313 rename, which moved every
    internal table from `dbt_ml_*` to `stel_*`. Those tables hold incremental
    state and live publication claims, so until they are carried over every
    other command refuses to run rather than treat the project as new and
    reprocess its corpus at provider cost.

    Only tables stel owns are touched, and only inside the schema the target
    already points at. Moving a whole schema is not done here: pin `schema:`
    in the profile to keep using a pre-rename one.
    """
    from .adapters import AdapterError, apply_name_migration, create_adapter, plan_name_migration
    from .cli_services.context import ConfigClickError
    from .cli_services.context import load_project_or_click as _load
    from .profile import ProfileError, resolve_profile
    project_dir: Path = ctx.obj["project_dir"]
    profiles_dir = ctx.obj["profiles_dir"]
    target = ctx.obj["target"]
    project, _, _ = _load(project_dir)
    try:
        resolved = resolve_profile(
            project, project_dir, target=target, profiles_dir=profiles_dir
        )
    except ProfileError as e:
        raise ConfigClickError(str(e)) from e

    adapter = create_adapter(resolved.warehouse, project_dir=project_dir)
    # The one caller allowed past the legacy-name guards: they exist to stop
    # everything else from running against the objects this is here to rename.
    adapter.migration_mode = True
    try:
        with adapter:
            renames = plan_name_migration(adapter)
            if not renames:
                click.echo(
                    f"Nothing to migrate: schema '{adapter.schema}' in the "
                    f"{adapter.adapter_type()} target already uses the current "
                    "internal table names."
                )
                return
            for rename in renames:
                click.echo(f"  {rename.old} -> {rename.new}")
            if dry_run:
                click.echo(f"{len(renames)} table(s) would be renamed. (--dry-run)")
                return
            applied = apply_name_migration(adapter, renames)
    except AdapterError as e:
        raise click.ClickException(str(e)) from e
    click.echo(f"Renamed {len(applied)} table(s) in schema '{adapter.schema}'.")


def _backend_for_source(source: SourceConfig, models: list[ModelConfig]) -> str:
    """Find the backend name of the (first) extraction model consuming this source."""
    from .dag import parse_ref
    for model in models:
        if (
            model.extraction is not None
            and model.source
            and parse_ref(model.source) == source.name
        ):
            return model.extraction.backend or "json"
    return "json"


def _is_remote_source_path(path: str) -> bool:
    return path.startswith(("gs://", "gdrive://"))


def _pick_source(sources: list[SourceConfig], name: str | None) -> SourceConfig:
    if name:
        match = next((s for s in sources if s.name == name), None)
        if match is None:
            raise click.ClickException(
                f"Source '{name}' not found. Available: {[s.name for s in sources]}"
            )
        return match
    if len(sources) == 1:
        return sources[0]
    if not sources:
        raise click.ClickException("Project has no sources defined.")
    raise click.ClickException(
        f"Project has multiple sources; pass --source. Available: {[s.name for s in sources]}"
    )


def main() -> None:
    cli(obj={})


if __name__ == "__main__":
    main()
