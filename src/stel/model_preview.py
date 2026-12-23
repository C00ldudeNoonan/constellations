"""Sample output rows on a `stel ui` model page, behind `--previews` (issue #1036, ADR-0086).

The one place the operator UI reads the warehouse for a model: a zero-row
schema probe and then one bounded, projected SELECT, both through the active
adapter (`read_table_schema`, `read_table_sample`), with a connection opened
for the read and closed after it (`preflight_reads`, so no schema or state is
created). Nothing here builds SQL.

Rows are untrusted and may be sensitive. A column the model declares raw or
dropped is left out of the projection, so its values never leave the
warehouse; rows, columns and each cell's text are capped; the page renders
them through Jinja's autoescape and no script touches them. Row values are
never logged and never written to an artifact: a failure is reported by its
type, or by an adapter's own sanitized message.

The adapter, profile and dataframe imports are lazy: `stel ui` without
`--previews` must not pay for them, and opens no warehouse (ADR-0076).
"""
from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path

    from .adapters.base import WarehouseAdapter
    from .config.model import ModelConfig
    from .config.project import ProjectConfig

log = logging.getLogger(__name__)

#: Rows the page shows, at most.
PREVIEW_ROW_LIMIT = 20
#: Columns the page shows, at most; the rest are named and not read.
PREVIEW_COLUMN_LIMIT = 50
#: Characters of one cell's text the page shows, at most.
PREVIEW_CELL_CHARS = 200

# The module whose options say which output columns hold raw input.
_REDACT_PII_MODULE = "stel.text.transforms.redact_pii"


@dataclass(frozen=True)
class PreviewCell:
    text: str
    truncated: bool
    null: bool


@dataclass(frozen=True)
class PreviewColumn:
    name: str
    data_type: str


@dataclass(frozen=True)
class ModelPreview:
    """What a model page shows. `message` says why there are no rows, when there are none."""

    columns: tuple[PreviewColumn, ...]
    withheld: tuple[str, ...]
    over_cap: tuple[str, ...]
    rows: tuple[tuple[PreviewCell, ...], ...]
    message: str | None

    @classmethod
    def note(cls, message: str) -> ModelPreview:
        return cls(columns=(), withheld=(), over_cap=(), rows=(), message=message)


@dataclass(frozen=True)
class ColumnWithholding:
    """Which output columns a preview may read: `allowed` (None for any) minus `denied`.

    Names are compared case-folded, since a warehouse may fold them; that can
    only withhold more.
    """

    allowed: frozenset[str] | None
    denied: frozenset[str]

    def permits(self, column: str) -> bool:
        folded = column.casefold()
        if folded in self.denied:
            return False
        return self.allowed is None or folded in self.allowed


def withheld_columns(model: ModelConfig) -> ColumnWithholding:
    """The columns `model` declares a reader must not see.

    Today only `redact_pii` declares any, and this mirrors its `run`: the
    `keep_fields` allow-list; the raw `text_field` beside a redacted copy
    (dropped unless `retain_input_text`, and withheld either way, since
    redaction is no protection while the original is beside it); an
    `entities_field` holding raw matches (`include_raw_text`); and
    `drop_fields`. Read here rather than from that module, whose package
    import loads the NLP stack.
    """
    transform = model.transform
    if transform is None or transform.module != _REDACT_PII_MODULE:
        return ColumnWithholding(allowed=None, denied=frozenset())
    options = transform.options
    text_field = options.get("text_field", "text")
    output_field = options.get("output_field", text_field)
    denied: set[str] = set()
    if isinstance(text_field, str) and output_field != text_field:
        denied.add(text_field)
    entities_field = options.get("entities_field")
    if isinstance(entities_field, str) and options.get("include_raw_text") is True:
        denied.add(entities_field)
    drop_fields = options.get("drop_fields")
    if isinstance(drop_fields, list):
        denied.update(field for field in drop_fields if isinstance(field, str))
    keep_fields = options.get("keep_fields")
    allowed = (
        frozenset(field.casefold() for field in keep_fields if isinstance(field, str))
        if isinstance(keep_fields, list)
        else None
    )
    return ColumnWithholding(
        allowed=allowed, denied=frozenset(field.casefold() for field in denied)
    )


def preview_cell(value: Any) -> PreviewCell:
    """One cell as capped text. Never raises on a value's type."""
    if value is None:
        return PreviewCell(text="null", truncated=False, null=True)
    if isinstance(value, bytes | bytearray | memoryview):
        return PreviewCell(text=f"<{len(value)} bytes>", truncated=False, null=False)
    text = value if isinstance(value, str) else str(value)
    if len(text) <= PREVIEW_CELL_CHARS:
        return PreviewCell(text=text, truncated=False, null=False)
    return PreviewCell(text=text[:PREVIEW_CELL_CHARS], truncated=True, null=False)


def read_preview(
    adapter: WarehouseAdapter, table: str, withholding: ColumnWithholding
) -> ModelPreview:
    """Probe `table`'s schema, then read at most `PREVIEW_ROW_LIMIT` rows of the
    columns `withholding` permits, up to `PREVIEW_COLUMN_LIMIT` of them."""
    if not adapter.relation_exists(table):
        return ModelPreview.note(
            f"The warehouse has no table `{table}` yet; run `stel run` to build it."
        )
    schema = adapter.read_table_schema(table)
    permitted = [name for name in schema.columns if withholding.permits(name)]
    withheld = tuple(name for name in schema.columns if not withholding.permits(name))
    shown, over_cap = permitted[:PREVIEW_COLUMN_LIMIT], tuple(permitted[PREVIEW_COLUMN_LIMIT:])
    columns = tuple(PreviewColumn(name, str(schema.schema[name])) for name in shown)
    if not shown:
        return ModelPreview(
            columns=(), withheld=withheld, over_cap=over_cap, rows=(),
            message="Every column of this model is withheld, so no rows are read.",
        )
    sample = adapter.read_table_sample(table, columns=shown, limit=PREVIEW_ROW_LIMIT)
    # The adapter bounds the query; this bounds what is kept if one did not.
    rows = tuple(
        tuple(preview_cell(value) for value in row)
        for row in sample.head(PREVIEW_ROW_LIMIT).select(shown).iter_rows()
    )
    return ModelPreview(
        columns=columns, withheld=withheld, over_cap=over_cap, rows=rows,
        message=None if rows else "The table has no rows.",
    )


OpenAdapter = Callable[[], AbstractContextManager["WarehouseAdapter"]]


class PreviewReader:
    """Reads one model's preview per page view, cached until `target/` moves.

    A poll reloads a model page whenever an artifact changes; without the cache
    each reload during a run would be another warehouse query. Reads are
    serialized: one connection at a time, opened and closed around the read,
    because a DuckDB file held open would block the operator's next `stel run`.
    """

    def __init__(
        self,
        *,
        adapter_type: str,
        supports_reads: bool,
        open_adapter: OpenAdapter,
        models: Mapping[str, ModelConfig],
    ) -> None:
        self._adapter_type = adapter_type
        self._supports_reads = supports_reads
        self._open = open_adapter
        self._models = models
        self._lock = threading.Lock()
        self._cache: dict[str, tuple[str, ModelPreview]] = {}

    def preview(self, name: str, token: str) -> ModelPreview:
        """The preview of model `name`; `token` is the artifacts' status digest."""
        with self._lock:
            cached = self._cache.get(name)
            if cached is not None and cached[0] == token:
                return cached[1]
            found = self._read(name)
            self._cache[name] = (token, found)
            return found

    def _read(self, name: str) -> ModelPreview:
        model = self._models.get(name)
        if model is None:
            return ModelPreview.note(
                "This model is not in the project's configuration, so it is not previewed."
            )
        if model.search is not None:
            return ModelPreview.note(
                "A search index has no warehouse table to preview; query it with `stel search`."
            )
        if not self._supports_reads:
            return ModelPreview.note(
                f"Previews are not supported on warehouse.type '{self._adapter_type}': "
                "its adapter does not declare table reads."
            )
        return self._guarded(lambda: self._sample(name, model))

    def _sample(self, name: str, model: ModelConfig) -> ModelPreview:
        with self._open() as adapter:
            return read_preview(adapter, name, withheld_columns(model))

    @staticmethod
    def _guarded(read: Callable[[], ModelPreview]) -> ModelPreview:
        from .adapters.base import AdapterError

        try:
            return read()
        except AdapterError as error:
            # stel's own message, already free of native text (sanitized_adapter_cause).
            return ModelPreview.note(f"The preview could not be read: {error}")
        except Exception as error:
            # Native warehouse text can quote values or name the database, so the
            # page and the log carry the type only.
            log.warning("stel ui could not read a model preview: %s", type(error).__name__)
            return ModelPreview.note(
                f"The preview could not be read ({type(error).__name__})."
            )


def preview_reader(
    project_dir: Path,
    project: ProjectConfig,
    models: Sequence[ModelConfig],
    *,
    target: str | None,
    profiles_dir: Path | None,
) -> PreviewReader:
    """Resolve the profile now, so a bad target fails at startup, not on a click.

    Nothing connects here; each read opens its own connection.
    """
    from .adapters.base import WarehouseCapability
    from .adapters.registry import adapter_capabilities, create_adapter
    from .profile import resolve_profile

    resolved = resolve_profile(project, project_dir, target=target, profiles_dir=profiles_dir)
    warehouse = resolved.warehouse

    def opened() -> AbstractContextManager[WarehouseAdapter]:
        return create_adapter(warehouse, project_dir=project_dir).preflight_reads()

    return PreviewReader(
        adapter_type=warehouse.type,
        supports_reads=WarehouseCapability.TABULAR_READS in adapter_capabilities(warehouse.type),
        open_adapter=opened,
        models={model.name: model for model in models},
    )
