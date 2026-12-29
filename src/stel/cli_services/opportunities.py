"""`stel suggest opportunities` operations (issue #1129, ADR-0105).

Reads a window of the target's MCP query log and hands it to
`stel.opportunities`, which decides what may be shown. The command edge formats
and nothing here changes anything but the file it is asked to write.

Adapter imports stay lazy so importing this module never pulls a warehouse
driver.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from ..config import load_project
from ..opportunities import (
    DEFAULT_WINDOW_DAYS,
    LoggedSearch,
    OpportunityReport,
    Window,
    build_report,
    normalize_person,
    parse_log_row,
)
from ..profile import resolve_profile
from .context import ConfigClickError
from .promote import writable_output

if TYPE_CHECKING:
    from ..adapters.base import WarehouseAdapter

REQUIRED_COLUMNS = (
    "logged_at",
    "principal_id",
    "model_name",
    "query_fingerprint",
    "result_count",
    "zero_results",
)
# Added to the log after its first release, so a log no newer server has
# written to lacks them. `parse_log_row` reads an absent one as null.
LATER_COLUMNS = (
    "tool",
    "mode",
    "filters",
    "served_degraded",
    "error_code",
    "scope",
    "group_result_count",
    "group_error_code",
)
TEXT_COLUMN = "query_text"

_HEADER = """\
# Proposals from searches that found nothing. PROPOSED, NOT DECIDED.
#
# {audience}
#
# `stel suggest opportunities` drafted this from the MCP query log. It changed
# nothing and filed nothing. For each proposal, read the explanations, look the
# query_fingerprint up in the log, then fill in `decision` (an option's id) and
# `useful` (true or false). `kind` is a starting guess from how the searches
# were made.
#
# Order: most people, then most days, then most searches, then most recent.
"""
_PERSONAL = "PERSONAL: these are one person's own searches. Do not share this file."
_GROUP = (
    "GROUP: only what at least {floor} different people had come back empty. What\n"
    "# fewer people had is left out, and nothing here says whether there was any."
)


def _query(adapter: WarehouseAdapter, sql: str, relation: str) -> list[dict[str, Any]]:
    from ..adapters import AdapterError

    try:
        return adapter.query_df(sql).to_dicts()
    except AdapterError:
        raise
    except Exception as error:
        # A driver's own message can carry row values, and rows here can hold
        # what someone typed. The class name locates the failure.
        raise AdapterError(
            f"Could not read the query log '{relation}' [{type(error).__name__}]"
        ) from None


def _read_window(
    adapter: WarehouseAdapter, relation: str, window: Window, *, include_text: bool
) -> list[LoggedSearch]:
    present = set(adapter.read_table_schema(relation).columns)
    missing = [name for name in REQUIRED_COLUMNS if name not in present]
    if missing:
        raise ConfigClickError(
            f"'{relation}' is not an MCP query log: it has no {', '.join(missing)}"
        )
    # The text is not selected unless asked for, so it never leaves the warehouse.
    wanted = (*REQUIRED_COLUMNS, *LATER_COLUMNS, *((TEXT_COLUMN,) if include_text else ()))
    columns = ", ".join(adapter.quote_ident(name) for name in wanted if name in present)
    logged_at = adapter.quote_ident("logged_at")
    # `logged_at` is an ISO-8601 UTC string, so its order is time order.
    rows = _query(
        adapter,
        f"SELECT {columns} FROM {adapter.table_ref(relation)} "
        f"WHERE {logged_at} >= '{window.since.isoformat()}' "
        f"AND {logged_at} < '{(window.until + timedelta(days=1)).isoformat()}'",
        relation,
    )
    return [search for row in rows if (search := parse_log_row(row)) is not None]


def _names_one_person_at_most(adapter: WarehouseAdapter, relation: str) -> bool:
    """Whether the whole log, not only the window, names at most one person."""
    column = adapter.quote_ident("principal_id")
    rows = _query(
        adapter, f"SELECT DISTINCT {column} FROM {adapter.table_ref(relation)}", relation
    )
    return len({normalize_person(value) for row in rows for value in row.values()} - {None}) <= 1


def _window(since: date | None, until: date | None, today: date) -> Window:
    last = until or today
    first = since or last - timedelta(days=DEFAULT_WINDOW_DAYS - 1)
    if last > today:
        raise ConfigClickError(f"--until {last} is in the future")
    if first > last:
        raise ConfigClickError(f"--since {first} is after --until {last}")
    return Window(since=first, until=last)


def render_report(report: OpportunityReport) -> str:
    """The YAML a reviewer reads, header comment included."""
    audience = (
        _PERSONAL
        if report.visibility == "personal"
        else _GROUP.format(floor=report.min_people)
    )
    body = yaml.safe_dump(
        report.model_dump(mode="json"), sort_keys=False, allow_unicode=True, width=88
    )
    return _HEADER.format(audience=audience) + body


def find_opportunities(
    project_dir: Path,
    *,
    profiles_dir: Path | None,
    target: str | None,
    since: date | None,
    until: date | None,
    min_people: int,
    personal: bool,
    include_query_text: bool,
    output: Path | None,
    force: bool,
    today: date,
) -> tuple[str, OpportunityReport]:
    """Return the rendered report, writing it only when given an `output`."""
    from ..adapters import create_adapter

    window = _window(since, until, today)
    project, _sources, _models = load_project(project_dir)
    destination = None
    if output is not None:
        destination = writable_output(output, project_dir, what="An opportunity report")
        if destination.exists() and not force:
            raise ConfigClickError(
                f"{output} already exists, and may hold a review. Choose another "
                "name, or pass --force to overwrite it."
            )
    resolved = resolve_profile(
        project, project_dir, target=target, profiles_dir=profiles_dir
    )
    config = resolved.mcp_query_log
    if config is None:
        raise ConfigClickError(
            f"Target '{resolved.target_name}' has no `mcp_query_log`, so there are no "
            "searches to read. Enable it, serve the project, and run this again later."
        )
    notes: list[str] = []
    if not config.enabled:
        notes.append(
            "The query log is turned off on this target, so recent searches may be missing."
        )
    alone = personal or project.personal
    with create_adapter(resolved.warehouse, project_dir=project_dir) as adapter:
        if not adapter.relation_exists(config.relation):
            raise ConfigClickError(
                f"The query log '{config.relation}' does not exist on target "
                f"'{resolved.target_name}': no call has been logged there yet."
            )
        if alone and not _names_one_person_at_most(adapter, config.relation):
            alone = False
            notes.append(
                "The log names more than one person, so this is a group report and not "
                "a personal one."
            )
        searches = _read_window(
            adapter, config.relation, window, include_text=include_query_text
        )
    report = build_report(
        searches,
        window=window,
        created_on=today,
        relation=config.relation,
        personal=alone,
        min_people=min_people,
        notes=tuple(notes),
    )
    if include_query_text and any(each.question is None for each in report.proposals):
        report = report.model_copy(
            update={
                "notes": (
                    *report.notes,
                    "Some questions have no text: the log holds it only while "
                    "`capture_query_text` is on.",
                )
            }
        )
    rendered = render_report(report)
    if destination is not None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(rendered, encoding="utf-8", newline="\n")
    return rendered, report
