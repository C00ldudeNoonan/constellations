"""Where a landed share went inside the group's project, and whether any of it is
still there (issue #1127, ADR-0103).

A share's id is on its landed row. The models downstream give what they build
from it ids of their own, and pass those on. `scan` follows them: a row that
holds a known id in a plain text column was built from the share, so the ids
that row is known by are the share's too.

Nothing is deleted by what is found here. The group's own build does that. The
ids are how `stel revoke` checks afterwards that it did, and how every read of
the project leaves the share out until then (ADR-0106).
"""
from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ..adapters.base import RETRIEVAL_PUBLISH_STAGE, StateScope, owning_relation
from ..config.source import WAREHOUSE_SOURCE_SCHEME
from ..dag import ProjectDAG
from ..promotion import golden_set
from ..retrieval import RetrievalConfigError, ServingCoordinator, StoreRole, create_store
from ..retrieval.retention import superseded_generations
from .landing import LANDING_RELATION

if TYPE_CHECKING:
    import polars as pl
    import pyarrow as pa

    from ..adapters.base import WarehouseAdapter
    from ..config.model import ModelConfig
    from ..config.project import ProjectConfig
    from ..config.source import SourceConfig
    from ..profile import ResolvedProfile
    from ..retrieval import RetrievalStore

GOLDEN_SET_MODULE = golden_set.__name__

# The columns stel's own models name a row by.
_ID_COLUMNS = ("document_id", "document_version_id", "chunk_id", "context_id")
# What a share says it used. A row that cites the revoked share is another
# person's work: it is listed for a person to read, and never counted as a copy.
SOURCES_COLUMN = "source_context_ids"
# A shorter value is a name or a number that other rows can hold too.
_SHORTEST_ID = 16
_IDS_IN_ONE_QUERY = 500


@dataclass(frozen=True)
class Reach:
    """Every model that is built from the landed shares, in build order."""

    tables: tuple[str, ...]
    indexes: tuple[ModelConfig, ...]
    # The id columns the project's own `embed:` and `search:` blocks name.
    id_columns: frozenset[str]

    @property
    def models(self) -> tuple[str, ...]:
        return (*self.tables, *(model.name for model in self.indexes))


def reach_of(sources: Sequence[SourceConfig], models: Sequence[ModelConfig]) -> Reach:
    dag = ProjectDAG(list(sources), list(models))
    built: set[str] = set()
    for source in sources:
        relation = source.path.removeprefix(WAREHOUSE_SOURCE_SCHEME)
        if source.path != relation and relation.rsplit(".", 1)[-1] == LANDING_RELATION:
            built |= dag.descendants(source.name)
    by_name = {model.name: model for model in models}
    # A golden set's rows are a file that a person reviewed, and depend on the
    # shares only for their order. `derived` lists the queries for a person: as a
    # leftover, one would keep every revoke unfinished until the file is edited.
    ordered = [
        by_name[name]
        for name in dag.execution_order()
        if name in built and not _is_golden_set(by_name[name])
    ]
    named: set[str | None] = set(_ID_COLUMNS)
    for model in ordered:
        if model.embed is not None:
            named.add(model.embed.id_field)
        if model.search is not None:
            search = model.search
            named |= {search.id_field, search.document_id_field, search.chunk_id_field}
    return Reach(
        tables=tuple(model.name for model in ordered if model.search is None),
        indexes=tuple(model for model in ordered if model.search is not None),
        id_columns=frozenset(name for name in named if name is not None),
    )


def _is_golden_set(model: ModelConfig) -> bool:
    return model.transform is not None and model.transform.module == GOLDEN_SET_MODULE


@dataclass
class Found:
    """What one share left: the ids it is known by, and rows by relation."""

    ids: set[str]
    rows: dict[str, int] = field(default_factory=dict)
    # The ids of what was built from this share and others, such as a summary, and
    # of what was built from that. They can stay when it is built again without the
    # share, so they are hidden until then and are never a leftover.
    mixed: set[str] = field(default_factory=set)


def trace(adapter: WarehouseAdapter, reach: Reach, shares: Mapping[str, Found]) -> None:
    """Follow every share through the project's tables, adding to `shares`."""
    for table in reach.tables:
        if adapter.relation_exists(table):
            _scan(adapter, table, shares, collect=reach.id_columns)


def leftovers(
    adapter: WarehouseAdapter, reach: Reach, shares: Mapping[str, Iterable[str]]
) -> dict[str, dict[str, int]]:
    """Rows that still hold one of a share's ids, by share and relation.

    Looks in the landing relation, in every table of the models that are built
    from it, and in what stel keeps beside those: staging tables and stored test
    failures.
    """
    found = {share_id: Found(set(ids)) for share_id, ids in shares.items()}
    schemas = (adapter.schema, *adapter.placed_schemas())
    names = {
        name
        for schema in schemas
        for name in adapter.list_all_tables(None if schema == adapter.schema else schema)
        # A copy that an earlier profile left in another schema cannot be read by name.
        if owning_relation(name, reach.tables) is not None and adapter.schema_for(name) == schema
    }
    if adapter.relation_exists(LANDING_RELATION):
        names.add(LANDING_RELATION)
    for name in sorted(names):
        _scan(adapter, name, found, collect=frozenset())
    return {share_id: share.rows for share_id, share in found.items()}


def index_leftovers(
    adapter: WarehouseAdapter,
    reach: Reach,
    shares: Mapping[str, Iterable[str]],
    *,
    project: ProjectConfig,
    resolved: ResolvedProfile,
) -> dict[str, dict[str, int]]:
    """Entries of a share still in a search index, by share and model.

    Every collection of the index is asked, the one being served and any left
    behind by a build that did not finish.
    """
    found: dict[str, dict[str, int]] = {share_id: {} for share_id in shares}
    for model in reach.indexes:
        search = model.search
        assert search is not None
        retrieval = resolved.retrieval
        alias = None if retrieval is None else search.store or retrieval.default
        config = None if retrieval is None or alias is None else retrieval.stores.get(alias)
        if config is None or alias is None:
            raise RetrievalConfigError("Search publication requires a configured retrieval target")
        store = create_store(
            config,
            project_name=project.name,
            target_name=resolved.target_name,
            alias=alias,
            role=StoreRole.INSPECT,
        )
        with store:
            collections = _collections(adapter, store, model.name, search.collection or model.name)
            for share_id, ids in shares.items():
                present = sum(
                    store.count_present(collection, some, id_field=search.id_field)
                    for collection in collections
                    for some in _portions(sorted(set(ids)))
                )
                if present:
                    found[share_id][model.name] = present
    return found


def _collections(
    adapter: WarehouseAdapter, store: RetrievalStore, model_name: str, logical: str
) -> list[str]:
    scope = StateScope.for_target_descriptor(
        model_name,
        stage=RETRIEVAL_PUBLISH_STAGE,
        descriptor=store.state_descriptor(logical).descriptor(),
    )
    active = ServingCoordinator(adapter, ensure_schema=True).status(scope).active_collection
    names = {store.physical_collection(logical)}
    if active is not None:
        names.add(active)
    names.update(superseded_generations(store, logical_collection=logical, active_collection=None))
    return sorted(name for name in names if store.inspect_collection(name) is not None)


def names_any(row: Mapping[str, Any], ids: frozenset[str]) -> bool:
    """Whether a row holds one of `ids`, by the same rule `_scan` follows."""
    return any(
        (isinstance(value, str) and value in ids) or any(item in ids for item in _listed(value))
        for name, value in row.items()
        if name != SOURCES_COLUMN
    )


def _portions(ids: Sequence[str]) -> Iterator[Sequence[str]]:
    for start in range(0, len(ids), _IDS_IN_ONE_QUERY):
        yield ids[start : start + _IDS_IN_ONE_QUERY]


def _scan(
    adapter: WarehouseAdapter,
    table: str,
    shares: Mapping[str, Found],
    *,
    collect: frozenset[str],
) -> None:
    """Count each share's rows in `table`, and add the ids in `collect` of the
    rows that are the share's own.

    A row that names a share only inside a list was built from several, like a
    summary. It is counted, and its ids are kept apart, in `Found.mixed`, with
    those of any row that names it: they stay when it is rebuilt without the share.
    """
    columns = _text_columns(adapter.read_table_schema(table))
    if not columns:
        return
    # A value can be known for two shares: the same content, shared twice.
    owners = _by_id({share_id: share.ids for share_id, share in shares.items()})
    mixed = _by_id({share_id: share.mixed for share_id, share in shares.items()})
    counted: dict[str, int] = {}
    with adapter.table_snapshot(table, columns=columns) as snapshot:
        for batch in snapshot:
            for row in _rows_naming(batch, owners.keys() | mixed.keys()):
                plain = {value for value in row.values() if isinstance(value, str)}
                inside = {item for value in row.values() for item in _listed(value)}
                own = _named(owners, plain)
                listed = _named(owners, inside)
                row_ids = {
                    value
                    for name in collect & row.keys()
                    if isinstance(value := row[name], str) and len(value) >= _SHORTEST_ID
                }
                for share_id in own:
                    shares[share_id].ids |= row_ids
                for share_id in (listed | _named(mixed, plain | inside)) - own:
                    shares[share_id].mixed |= row_ids
                for share_id in own | listed:
                    counted[share_id] = counted.get(share_id, 0) + 1
    for share_id, count in counted.items():
        shares[share_id].rows[table] = count


def _by_id(ids: Mapping[str, Iterable[str]]) -> dict[str, set[str]]:
    shares: dict[str, set[str]] = {}
    for share_id, values in ids.items():
        for value in values:
            shares.setdefault(value, set()).add(share_id)
    return shares


def _named(shares: Mapping[str, set[str]], values: Iterable[str]) -> set[str]:
    return {share_id for value in values for share_id in shares.get(value, ())}


def _text_columns(empty: pl.DataFrame) -> tuple[str, ...]:
    import polars as pl

    return tuple(
        name
        for name, dtype in empty.schema.items()
        if name != SOURCES_COLUMN and dtype in (pl.String, pl.List(pl.String))
    )


def _rows_naming(batch: pa.RecordBatch, known: Iterable[str]) -> Iterator[dict[str, Any]]:
    """The rows that could name a share. Most name none, and are not converted."""
    import polars as pl

    frame = pl.from_arrow(batch)
    assert isinstance(frame, pl.DataFrame)
    ids = list(known)
    could = [
        pl.col(name).is_in(ids) | pl.col(name).str.contains(r"^\s*[\[{]")
        if dtype == pl.String
        else pl.col(name).is_not_null()
        for name, dtype in frame.schema.items()
    ]
    yield from frame.filter(pl.any_horizontal(could)).iter_rows(named=True)


def _listed(value: Any) -> Iterator[str]:
    """Every string inside a list, or inside text that is a JSON list or object:
    extraction stores a list as its JSON text."""
    if isinstance(value, str):
        if not value.lstrip().startswith(("[", "{")):
            return
        try:
            value = json.loads(value)
        except (ValueError, RecursionError):
            return
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, dict):
            # The same citation, one level down.
            pending.extend(part for key, part in item.items() if key != SOURCES_COLUMN)
        elif isinstance(item, list):
            pending.extend(item)
        elif isinstance(item, str):
            yield item
