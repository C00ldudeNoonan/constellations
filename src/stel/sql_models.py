"""Compilation for warehouse-native SQL transform models (issues #143, #142).

See docs/architecture/sql-models.md for the accepted design. A SQL transform is
`transform.type: sql` with an external `.sql` file whose only template surface is
`ref('literal')`, a read-only `target`, and — for `materialization: incremental`
models only — `is_incremental()` and `this`. Compilation is two-phase:

1. discover — statically read the `ref('…')` calls (AST, no execution) so the DAG
   can be built and validated before any warehouse access;
2. compile — render each ref into its adapter-quoted target relation.

The rendered statement must be a single `SELECT`; stel owns target creation and
replacement via the adapter (never core-assembled CTAS).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jinja2 import StrictUndefined, TemplateError, UndefinedError, nodes
from jinja2.sandbox import SandboxedEnvironment

# Bump when the template contract or compiled-SQL shape changes in a way that
# should re-select existing SQL models under --state.
SQL_COMPILER_CONTRACT_VERSION = "sql/v1"

_SQL_SUFFIX = ".sql"

# Zero-arg template calls that are not refs but are still recognized by
# discover_refs; presence/absence of their runtime value is enforced by
# compile_sql's StrictUndefined rendering, not here.
_INCREMENTAL_CALLS = frozenset({"is_incremental"})


class SqlModelError(Exception):
    """Raised for invalid SQL-model source, refs, or statement shape.

    Carries no file/line context itself; the compiler wraps it into a
    ConfigError with the model's YAML location.
    """


def _sandbox() -> SandboxedEnvironment:
    # A sandboxed env blocks underscore/internal attribute access and unsafe
    # callables; we additionally clear the default globals and filters so a
    # template can reach nothing but the names we inject explicitly.
    env = SandboxedEnvironment(undefined=StrictUndefined, autoescape=False)
    env.globals.clear()
    env.filters.clear()
    env.tests.clear()
    return env


class _Target:
    """Frozen, string-only `target` exposed to templates (no methods/paths)."""

    __slots__ = ("name", "type")

    def __init__(self, name: str, type_: str) -> None:
        self.name = name
        self.type = type_


def discover_refs(sql_text: str, *, model_name: str) -> list[str]:
    """Return the deduplicated, order-preserving list of model names referenced
    by literal `ref('name')` calls. Rejects dynamic/non-literal refs by parsing
    the template AST rather than executing it."""
    env = _sandbox()
    try:
        ast = env.parse(sql_text)
    except Exception as e:  # jinja2.TemplateSyntaxError and friends
        raise SqlModelError(
            f"SQL model '{model_name}' has invalid template syntax: {e}"
        ) from e

    refs: list[str] = []
    seen: set[str] = set()
    for call in ast.find_all(nodes.Call):
        func = call.node
        if isinstance(func, nodes.Name) and func.name in _INCREMENTAL_CALLS:
            if call.args or call.kwargs or call.dyn_args or call.dyn_kwargs:
                raise SqlModelError(
                    f"SQL model '{model_name}' calls '{func.name}(...)' with "
                    "arguments; it takes none."
                )
            continue
        if not (isinstance(func, nodes.Name) and func.name == "ref"):
            # Any other callable in the template is unsupported (no macros/
            # filters/functions beyond ref/is_incremental); flag it rather than
            # ignoring it.
            name = getattr(func, "name", None)
            if isinstance(func, nodes.Name) and name not in {"ref"}:
                raise SqlModelError(
                    f"SQL model '{model_name}' calls unsupported '{name}(...)'; "
                    "only ref('model') and is_incremental() are available."
                )
            continue
        if (
            len(call.args) != 1
            or call.kwargs
            or call.dyn_args is not None
            or call.dyn_kwargs is not None
            or not isinstance(call.args[0], nodes.Const)
            or not isinstance(call.args[0].value, str)
        ):
            raise SqlModelError(
                f"SQL model '{model_name}' has a non-literal ref(); ref() takes a "
                "single quoted model name (dynamic refs are unsupported)."
            )
        target = call.args[0].value
        if target not in seen:
            seen.add(target)
            refs.append(target)
    return refs


def read_sql_source(path: Path, *, model_name: str) -> str:
    """Read a resolved (already confined) `.sql` file, validating extension and
    existence. Path confinement is the caller's responsibility."""
    if path.suffix.lower() != _SQL_SUFFIX:
        raise SqlModelError(
            f"SQL model '{model_name}' path must end in .sql, got '{path.name}'"
        )
    if not path.is_file():
        raise SqlModelError(
            f"SQL model '{model_name}' SQL file not found: {path}"
        )
    return path.read_text(encoding="utf-8")


@dataclass(frozen=True)
class LexicalRules:
    """The lexical conventions the generic statement guard needs per dialect.

    Where a lexer disagrees with the engine, the engine wins: an adapter whose
    engine ships a parser (DuckDB) overrides `validate_select_statement` and
    never reaches this scanner (issue #866, ALE-884).
    """

    backslash_escapes: bool
    hash_comments: bool
    triple_quotes: bool


STANDARD_RULES = LexicalRules(
    backslash_escapes=False, hash_comments=False, triple_quotes=False
)
BIGQUERY_RULES = LexicalRules(
    backslash_escapes=True, hash_comments=True, triple_quotes=True
)

_QUOTES = "'\"`"
_LEADING_WORD = re.compile(r"[(\s]*([A-Za-z_]+)")


def _skip_quoted(sql: str, start: int, rules: LexicalRules) -> int:
    """Index just past the quoted run opening at `start`; raises if unterminated."""
    quote = sql[start]
    delimiter = quote
    begin = start + 1
    if rules.triple_quotes and quote != "`" and sql.startswith(quote * 3, start):
        delimiter = quote * 3
        begin = start + 3
    i = begin
    while i < len(sql):
        ch = sql[i]
        if rules.backslash_escapes and ch == "\\" and quote != "`":
            i += 2
        elif sql.startswith(delimiter, i):
            if len(delimiter) == 1 and sql.startswith(quote, i + 1):
                i += 2  # a doubled quote is an escaped quote
            else:
                return i + len(delimiter)
        else:
            i += 1
    raise SqlModelError("unterminated quoted string or identifier")


def _split_statements(sql_text: str, rules: LexicalRules) -> list[str]:
    """Split on top-level `;`, ignoring those inside quotes and comments.
    Comments are dropped and empty statements discarded."""
    statements: list[str] = []
    current: list[str] = []

    def flush() -> None:
        text = "".join(current).strip()
        current.clear()
        if text:
            statements.append(text)

    i = 0
    while i < len(sql_text):
        ch = sql_text[i]
        if ch in _QUOTES:
            end = _skip_quoted(sql_text, i, rules)
            current.append(sql_text[i:end])
            i = end
        elif sql_text.startswith("--", i) or (rules.hash_comments and ch == "#"):
            newline = sql_text.find(chr(10), i)
            i = len(sql_text) if newline < 0 else newline
            current.append(" ")
        elif sql_text.startswith("/*", i):
            close = sql_text.find("*/", i + 2)
            if close < 0:
                raise SqlModelError("unterminated block comment")
            i = close + 2
            current.append(" ")
        elif ch == ";":
            flush()
            i += 1
        else:
            current.append(ch)
            i += 1
    flush()
    return statements


def validate_single_select(sql_text: str, *, rules: LexicalRules) -> None:
    """Generic fallback guard: the text must hold exactly one statement and it
    must start `SELECT` or `WITH`. Quotes and comments are tokenised, so a `;`
    or `--` inside a string literal is not a statement boundary. This is a
    lexer, not a parser: adapters with an engine parser use that instead."""
    try:
        statements = _split_statements(sql_text, rules)
    except SqlModelError as e:
        raise SqlModelError(f"SQL model is malformed: {e}") from e
    if not statements:
        raise SqlModelError("SQL model is empty")
    if len(statements) > 1:
        raise SqlModelError(
            "SQL model must be a single statement; found "
            f"{len(statements)} ';'-separated statements."
        )
    match = _LEADING_WORD.match(statements[0])
    first = match.group(1).lower() if match else ""
    if first not in {"select", "with"}:
        raise SqlModelError(
            "SQL model must be a single SELECT (or WITH … SELECT); "
            f"found a statement starting with '{first.upper() or statements[0][:1]}'."
        )


def compile_sql(
    sql_text: str,
    *,
    model_name: str,
    relations: dict[str, str],
    target_name: str,
    target_type: str,
    this: str | None = None,
    is_incremental: bool | None = None,
) -> str:
    """Render the SQL with `ref('m')` → `relations['m']` (an adapter-quoted
    relation) and a read-only `target`. `relations` must cover every discovered
    ref. Returns the compiled SELECT text; whether it is exactly one
    SELECT is the adapter's call (`validate_select_statement`).

    `this` (the target's own quoted relation) and `is_incremental` are only
    meaningful for `materialization: incremental` SQL models — pass both or
    neither. Left `None`, referencing either in the template raises (a `full`
    model has no incremental branch to compile)."""

    def ref(name: str) -> str:
        try:
            return relations[name]
        except KeyError:  # pragma: no cover - guarded by discover_refs upstream
            raise SqlModelError(
                f"SQL model '{model_name}' references unresolved model '{name}'"
            ) from None

    env = _sandbox()
    template = env.from_string(sql_text)
    render_kwargs: dict[str, Any] = {
        "ref": ref,
        "target": _Target(target_name, target_type),
    }
    if this is not None:
        render_kwargs["this"] = this
    if is_incremental is not None:
        render_kwargs["is_incremental"] = lambda: is_incremental
    try:
        compiled = template.render(**render_kwargs)
    except UndefinedError as e:
        raise SqlModelError(
            f"SQL model '{model_name}' cannot be rendered: {e}"
        ) from e
    return compiled.strip()


def build_key_check_sql(select_sql: str, key_column: str) -> str:
    """A portable, read-only diagnostic query: counts null and duplicate values
    of `key_column` in `select_sql`'s result without materializing or returning
    any row payload. `key_column` must already be adapter-quoted by the caller.
    Used by adapters to validate the unique key before mutating the target."""
    return (
        "select "
        f"sum(case when {key_column} is null then 1 else 0 end) as null_count, "
        f"count(*) - count(distinct {key_column}) as duplicate_count "
        f"from ({select_sql}) as _stel_key_check"
    )


def preview_sql(
    sql_text: str,
    *,
    model_name: str,
    refs: list[str],
    target_name: str,
    target_type: str,
    incremental: bool | None,
) -> str:
    """Render the template with placeholder relations and no warehouse access,
    so a name the template cannot resolve (`{{ target.nmae }}`, `{{ this }}` in
    a full model) fails at preflight instead of mid-run. `incremental` is
    `None` for a full model, else the value `is_incremental()` should return."""
    return compile_sql(
        sql_text,
        model_name=model_name,
        relations={name: f"_stel_preview_ref_{i}" for i, name in enumerate(refs)},
        target_name=target_name,
        target_type=target_type,
        this=None if incremental is None else "_stel_preview_this",
        is_incremental=incremental,
    )


def preview_variants(materialization: str) -> tuple[bool | None, ...]:
    """The `is_incremental()` values a model can compile under: an incremental
    model renders both its first-run and its incremental branch."""
    return (False, True) if materialization == "incremental" else (None,)


PREVIEW_RENDER_ERRORS = (SqlModelError, TemplateError)
