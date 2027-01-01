from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from datetime import date, datetime
from enum import StrEnum
from math import isfinite
from pathlib import Path
from types import MappingProxyType, TracebackType
from typing import TYPE_CHECKING, Any, Literal, Self

from pydantic import BaseModel, ConfigDict, field_validator

from ..hashing import canonical_fingerprint

if TYPE_CHECKING:
    # Annotations only: validating a project must not import pyarrow
    # (issue #823, ALE-791).
    import pyarrow as pa


class RetrievalError(Exception):
    """Artifact-safe retrieval failure."""


def sanitized_retrieval_cause(error: Exception) -> RetrievalError:
    """Retain only a native exception's type in a diagnostic-safe cause chain.

    Mirrors `adapters.base.sanitized_adapter_cause`: the type name is enough
    to tell a transient object-store error from a configuration problem, and
    the native message — which may quote URIs, SQL, or response bodies — is
    left behind with the traceback.
    """
    return RetrievalError(f"Native retrieval error type: {type(error).__name__}")


class RetrievalBusyError(RetrievalError):
    """Another process holds the store's file, so the same work may succeed later."""


class RetrievalConfigError(RetrievalError):
    pass


class RetrievalCapabilityError(RetrievalError):
    pass


# A label, not a location: no separators, no whitespace, nothing that invites
# pasting a URI (which is what the field exists to stop being the identity).
_STORE_IDENTITY_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}")


class RetrievalStoreConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    type: str
    # The store's logical identity, when the operator declares one. Unset means
    # "derive it from where the store physically is", which is what every
    # existing profile gets and what keeps its published collections reachable.
    # Declaring one is what lets a store live in more than one place over its
    # life -- a local primary now, a copy restored onto a fresh host later --
    # without the move reading as a different store that was never published
    # (issue #666).
    identity: str | None = None

    @field_validator("identity")
    @classmethod
    def _validate_identity(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not _STORE_IDENTITY_RE.fullmatch(value):
            raise ValueError(
                "identity must be a stable label: 1-128 characters from "
                "[A-Za-z0-9._:-] starting with a letter or digit. It is "
                "deliberately not a path -- it names the store across "
                "locations, so a location is the one thing it cannot be -- and "
                "it must carry no secret, because it is fingerprinted into "
                "every state scope and serving-ledger row the store owns"
            )
        return value

    def absolutize(self, project_dir: Path) -> RetrievalStoreConfig:
        return self

    def is_local(self) -> bool:
        """True only when every byte this store writes stays on this machine.

        A project declared `personal: true` refuses any store that is not
        (issue #1037). False by default, so a store type that has not said
        where it keeps its data is treated as shared: a personal project
        fails closed rather than publishing notes somewhere it cannot see.
        """
        return False

    def mirror_location(self) -> str | None:
        """Where this store keeps its mirror, canonicalized, or None.

        Only a store type that can copy a generation byte for byte has a
        mirror to configure (issue #666); every other one answers None.
        """
        return None

    def storage_location(self) -> str:
        """Where this store physically is, for output that has to name it.

        Diagnostics only, never identity -- `safe_descriptor()` owns that and
        reports a fingerprint, which is the right answer for an artifact and
        useless to an operator asking which store a command just recovered
        (issue #511).

        Safe to print by construction: credential-bearing settings are held as
        environment references and resolved only at the native SDK boundary,
        so nothing secret is reachable from a config field.

        Named to match `WarehouseConfig.storage_location()`, which is the
        same question asked of the other config family.
        """
        return "-"


# The distances a `search.vector.metric` can name. A query passes the one its
# model declares; see `RetrievalStore.vector_search` for why the store cannot
# be left to remember it (issue #700).
DistanceMetric = Literal["cosine", "euclidean", "dot"]


class RetrievalFeature(StrEnum):
    EXACT_VECTOR_SEARCH = "exact_vector_search"
    APPROXIMATE_VECTOR_SEARCH = "approximate_vector_search"
    METADATA_FILTERING = "metadata_filtering"
    FULL_TEXT_SEARCH = "full_text_search"
    KEYED_UPSERT = "keyed_upsert"
    KEYED_DELETE = "keyed_delete"
    INDEX_READINESS = "index_readiness"
    DURABLE_WRITE_ACK = "durable_write_ack"
    ATOMIC_BATCH_MUTATION = "atomic_batch_mutation"
    # The other half of the receipt contract, which
    # `docs/architecture/semantic-retrieval.md` has always specified and the
    # enum never carried: "a store must provide exact per-ID durable outcomes
    # *or* prove ATOMIC_BATCH_MUTATION and return an all-success atomic
    # receipt."
    #
    # A store proves this by confirming, after the write, that every id it was
    # handed is durably present -- and by raising rather than returning a
    # receipt when any is not. That is what makes a receipt trustworthy
    # without the whole batch being one transaction, which is the case a store
    # that has to split an oversized payload is in (issue #592).
    EXACT_MUTATION_RECEIPTS = "exact_mutation_receipts"
    # Store-side publisher fencing proofs (issue #152). A warehouse fencing
    # token cannot stop a partitioned process from calling an independent
    # store SDK, so publication requires the store to advertise exactly how
    # stale writers are excluded: an OS-enforced single-host lock, provider
    # conditional writes, or immutable generations with conditional
    # activation. The latter two are reserved for distributed adapters.
    # Filtering an array-valued column by overlap with a set (issue #397).
    # Declared separately from METADATA_FILTERING because a store can filter
    # scalars perfectly well and have no way to express array overlap. A store
    # that cannot must fail closed: silently dropping a policy filter turns an
    # unusable governed model into an unfiltered one, which is far worse.
    ARRAY_CONTAINMENT_FILTERS = "array_containment_filters"
    SINGLE_HOST_PUBLISHER_LOCK = "single_host_publisher_lock"
    PROVIDER_ENFORCED_FENCING = "provider_enforced_fencing"
    IMMUTABLE_GENERATION_ACTIVATION = "immutable_generation_activation"
    # Private generation build (issue #355). The store can create a collection
    # under a caller-chosen physical name that receives no production queries,
    # and drop one later. Deliberately weaker than
    # IMMUTABLE_GENERATION_ACTIVATION: with the active generation resolved
    # through the warehouse-owned serving ledger, the store is never asked to
    # swap anything, so it needs no alias primitive and no conditional write.
    # The swap is a fenced warehouse row update; the store only builds and
    # drops. A store with a fixed collection namespace cannot do even this,
    # which is what the flag exists to catch.
    PRIVATE_GENERATION_BUILD = "private_generation_build"
    # Seed a private generation from a collection the store already holds
    # (issue #495). Building an ANN index over unchanged vectors still needs a
    # generation to build away from readers, but it does not need the rows to
    # come from the warehouse again: re-reading and rewriting 3.6M rows to
    # index vectors already sitting in the store cost 4.2h. A store that can
    # copy a collection internally skips the warehouse round trip entirely; one
    # that cannot keeps the warehouse path, which is always correct, only
    # slower.
    COLLECTION_SEEDING = "collection_seeding"
    # An in-place mutation that stops at any point -- an error, or the process
    # dying mid-write or mid-index-build -- leaves the collection readable,
    # with every row either wholly as it was or wholly as the write intended
    # (issue #617). Weaker than ATOMIC_BATCH_MUTATION, which promises the whole
    # batch lands or none of it; this promises only that no row is ever torn
    # and that readers can still open the collection. That is the property the
    # serving ledger needs to keep serving a generation an in-place publish was
    # writing into when the publish failed: without it, a failed in-place
    # publish has to be assumed to have corrupted what was live, and the
    # ledger fails closed (ADR-0001). A store earns this by committing each
    # write as one transaction over an immutable prior version, and by never
    # discarding a prior version while publishing. A store that overwrites in
    # place, or whose index build rewrites the data it indexes, must not
    # declare it.
    INTERRUPTION_SAFE_MUTATION = "interruption_safe_mutation"
    # The approximate index is partitioned, and a query can be told how many
    # partitions to search (`search.vector.nprobes`, issue #684). Required only
    # when a model declares `nprobes`: a store whose approximate index is a
    # graph (DuckDB's HNSW) has no partitions to choose among, and accepting
    # the key there would be a tuning that looks operative and does nothing
    # (Codex review, #686).
    PARTITION_PROBES = "partition_probes"


PUBLISHER_FENCING_FEATURES = frozenset(
    {
        RetrievalFeature.SINGLE_HOST_PUBLISHER_LOCK,
        RetrievalFeature.PROVIDER_ENFORCED_FENCING,
        RetrievalFeature.IMMUTABLE_GENERATION_ACTIVATION,
    }
)


class RetrievalPredicateOperator(StrEnum):
    EQUAL = "eq"
    NOT_EQUAL = "ne"
    LESS_THAN = "lt"
    LESS_THAN_OR_EQUAL = "le"
    GREATER_THAN = "gt"
    GREATER_THAN_OR_EQUAL = "ge"
    IN = "in"
    # Keeps a row whose column is null, where SQL's own NOT IN drops it.
    NOT_IN = "not_in"
    # "this array column shares at least one element with these values"
    # (issue #397). Distinct from IN, which asks whether a *scalar* column is
    # one of several values -- the inverse relation, and not expressible for
    # an array-valued attribute.
    ARRAY_CONTAINS_ANY = "array_contains_any"


RetrievalScalar = str | int | float | bool | date | datetime

# The range both stores can compare. LanceDB's filter parser cannot read
# INT64_MIN or anything past INT64_MAX as a literal; DuckDB can, so without a
# shared bound the same filter ran on one store and raised on the other
# (issue #922).
_INT64_MIN = -(2**63)
_INT64_MAX = 2**63 - 1


def predicate_value_problem(value: Any) -> str | None:
    """Why no retrieval store may be handed `value`, or None when it is fine.

    The one place the stores' disagreements about literals are settled, so a
    value the search layer accepts runs on every store or is refused with the
    same words on all of them (issue #922). Messages never echo the value.
    """
    if isinstance(value, str) and "\x00" in value:
        # DuckDB rejects a NUL in a string literal; LanceDB accepts it and
        # matches nothing.
        return "Search filter value must not contain a NUL character"
    if isinstance(value, int) and not isinstance(value, bool):
        if not _INT64_MIN <= value <= _INT64_MAX:
            return "Search filter integer is outside the 64-bit range"
    return None


def canonical_predicate_value(value: Any) -> Any:
    """`-0.0` becomes `0.0`: the stores order signed zeros differently.

    DuckDB treats `-0.0 = 0.0`; LanceDB orders floats by IEEE total order, so
    `-0.0 < 0.0`. Spelling the filter value as `0.0` is half of making them
    agree; the LanceDB compiler normalises the stored side (issue #922).
    """
    if isinstance(value, float) and value == 0.0:
        return 0.0
    return value


@dataclass(frozen=True, repr=False)
class RetrievalPredicate:
    field: str
    operator: RetrievalPredicateOperator
    value: RetrievalScalar | tuple[RetrievalScalar, ...]

    def __post_init__(self) -> None:
        if not self.field:
            raise RetrievalError("Retrieval predicate field must not be empty")
        if not isinstance(self.operator, RetrievalPredicateOperator):
            raise RetrievalError("Retrieval predicate operator is invalid")
        if self.operator in _TUPLE_VALUED_OPERATORS:
            if not isinstance(self.value, tuple) or not self.value:
                # An empty set would mean "matches nothing", but an operator
                # that silently matches nothing is indistinguishable from a
                # dropped filter to everything downstream. Callers must decide
                # explicitly rather than encode it as an empty tuple.
                raise RetrievalError(
                    f"Retrieval {self.operator.value} predicates require a "
                    "non-empty tuple"
                )
            first = type(self.value[0])
            if any(type(item) is not first for item in self.value):
                raise RetrievalError(
                    f"Retrieval {self.operator.value} values must share one type"
                )
            values = self.value
        else:
            if isinstance(self.value, tuple):
                raise RetrievalError("Retrieval scalar predicate received a tuple")
            values = (self.value,)
        if any(not _is_retrieval_scalar(value) for value in values):
            raise RetrievalError("Retrieval predicate contains an unsupported value")
        for value in values:
            problem = predicate_value_problem(value)
            if problem is not None:
                raise RetrievalError(problem)
        if isinstance(self.value, tuple):
            canonical = tuple(canonical_predicate_value(item) for item in self.value)
            object.__setattr__(self, "value", canonical)
        else:
            object.__setattr__(self, "value", canonical_predicate_value(self.value))

    def __repr__(self) -> str:
        return (
            f"RetrievalPredicate(field={self.field!r}, "
            f"operator={self.operator.value!r}, value=<redacted>)"
        )


_TUPLE_VALUED_OPERATORS = frozenset(
    {
        RetrievalPredicateOperator.IN,
        RetrievalPredicateOperator.NOT_IN,
        RetrievalPredicateOperator.ARRAY_CONTAINS_ANY,
    }
)


def _is_retrieval_scalar(value: Any) -> bool:
    if not isinstance(value, str | int | float | bool | date | datetime):
        return False
    return not isinstance(value, float) or isfinite(value)


@dataclass(frozen=True)
class RetrievalCapabilities:
    features: frozenset[RetrievalFeature]
    distance_metrics: frozenset[str]
    consistency_modes: frozenset[str]
    max_batch_size: int
    max_id_bytes: int | None
    max_dimensions: int | None

    def __post_init__(self) -> None:
        if self.max_batch_size <= 0:
            raise ValueError("Retrieval max_batch_size must be positive")
        if self.max_id_bytes is not None and self.max_id_bytes <= 0:
            raise ValueError("Retrieval max_id_bytes must be positive")
        if self.max_dimensions is not None and self.max_dimensions <= 0:
            raise ValueError("Retrieval max_dimensions must be positive")

    def require(self, required: Mapping[RetrievalFeature, str], *, store_type: str) -> None:
        missing = sorted(set(required) - self.features, key=lambda item: item.value)
        if not missing:
            return
        detail = ", ".join(f"{feature.value} ({required[feature]})" for feature in missing)
        raise RetrievalCapabilityError(
            f"Retrieval store '{store_type}' is missing capabilities: {detail}"
        )


_GENERATION_RE = re.compile(r"^[a-z0-9]{1,16}$")

# Collections built for a generation are named `<base>__g<token>` by
# `physical_collection(..., generation=...)`. The marker plus the exact token
# shape is what a retirement sweep matches against, so the shape is reserved:
# no *base* collection name may end this way (see
# `reject_generation_shaped_collection_name`).
GENERATION_MARKER = "__g"
_GENERATION_SUFFIX_RE = re.compile(rf"{GENERATION_MARKER}[a-z0-9]{{1,16}}$")


def validate_generation_token(value: str) -> str:
    """Validate a generation token before it is rendered into a collection name.

    Deliberately narrow: the token crosses into a physical collection name, so
    it is restricted to lowercase alphanumerics rather than merely escaped.
    """
    if not _GENERATION_RE.fullmatch(value):
        raise RetrievalError(
            "Retrieval generation token must be 1-16 lowercase alphanumeric "
            "characters"
        )
    return value


def reject_generation_shaped_collection_name(physical: str) -> str:
    """Refuse a base collection name that looks like a generation collection.

    The generation retirement sweep (issue #355) classifies any collection
    named `<base>__g<token>` as a retired generation of `<base>` and deletes
    it. A *logical* collection whose resolved base name ends the same way —
    say logical `ctx__garchive` next to logical `ctx` — would be
    indistinguishable from a generation of its sibling and swept with it, so
    the shape is reserved at name-resolution time. Every store must route its
    unsuffixed base names through this check before appending a generation
    suffix.
    """
    if _GENERATION_SUFFIX_RE.search(physical):
        raise RetrievalError(
            f"Retrieval collection name '{physical}' ends with the reserved "
            f"generation suffix `{GENERATION_MARKER}<token>`; rename the "
            "logical collection so it cannot be mistaken for a retired "
            "generation of a sibling collection"
        )
    return physical


@dataclass(frozen=True)
class SafeRetrievalTarget:
    store_type: str
    safe_target_identity: str


def safe_retrieval_target(
    store_type: str,
    *,
    declared_identity: str | None,
    derived_location: str,
    routing: Mapping[str, str],
) -> SafeRetrievalTarget:
    """Fingerprint one store's identity, declared or derived (issue #666).

    A declared identity *replaces* the location, routing included. That is the
    whole point of declaring one: the bytes may move -- a gs:// store copied
    onto local disk to stop paying egress on every read, a generation restored
    onto a fresh host -- while the collections the store published stay
    reachable. Folding the location in anyway would make every such move a
    different store with no ledger row and no publication state, which reads as
    "never published" and re-embeds the corpus.

    A declared identity is keyed under `identity` rather than `path`, so it can
    never collide with the fingerprint another store derives from a location of
    the same text.

    With nothing declared the payload is byte-identical to the pre-#666 shape
    -- including omitting `routing` when empty -- so every existing profile
    keeps the state scope and ledger row it already has.
    """
    if declared_identity is not None:
        payload: dict[str, Any] = {
            "store_type": store_type,
            "identity": declared_identity,
        }
    else:
        payload = {"store_type": store_type, "path": derived_location}
        if routing:
            payload["routing"] = dict(routing)
    return SafeRetrievalTarget(
        store_type,
        canonical_fingerprint(payload, domain="dbt-ml-safe-retrieval-target"),
    )


def mirror_fingerprint(location: str) -> str:
    """Fingerprint of a canonical mirror location, for the serving ledger.

    The ledger records which mirror holds a generation so that changing the
    `mirror:` URI reads as "never synced to this one" rather than as a sync
    that happened to a different bucket. A fingerprint and not the URI: the
    ledger holds identities, never locations (ADR-0029).
    """
    return canonical_fingerprint({"mirror": location}, domain="stel.retrieval-mirror")


@dataclass(frozen=True)
class MirrorCopy:
    """What one copy of a collection to or from a store's mirror did."""

    files_copied: int
    bytes_copied: int
    # Removed from the mirror because the primary no longer has them --
    # versions it pruned, or a file an interrupted copy left half-written.
    # Always zero for a restore, which never removes anything.
    files_deleted: int


@dataclass(frozen=True)
class StateRetrievalTarget:
    """Identity of the serving scope for one logical collection (issue #355).

    `descriptor()` keys on the *logical* collection, not the physical one.
    That is what lets the serving ledger row stay reachable while the physical
    collection behind it is replaced: a reader resolves the scope from the
    logical name alone, then follows `active_generation` to the physical
    collection. Keying on the physical name instead would make the ledger
    unreadable the moment generations exist — you would have to know the
    active generation to compute the scope that names it.

    `physical_collection` is retained for artifact reporting only; it is
    deliberately excluded from the descriptor.
    """

    store_type: str
    routing_identity_fingerprint: str
    physical_collection: str
    logical_collection: str

    def descriptor(self) -> dict[str, str]:
        return {
            "store_type": self.store_type,
            "routing_identity_fingerprint": self.routing_identity_fingerprint,
            "logical_collection": self.logical_collection,
        }

    def legacy_descriptor(self) -> dict[str, str]:
        """The pre-#355 physical-keyed descriptor.

        Only `serving migrate-scope` uses this, to locate rows written under
        the old identity so they can be rewritten under the new one.
        """
        return {
            "store_type": self.store_type,
            "routing_identity_fingerprint": self.routing_identity_fingerprint,
            "physical_collection": self.physical_collection,
        }


@dataclass(frozen=True)
class CollectionSpec:
    logical_name: str
    physical_name: str
    id_field: str
    text_fields: tuple[str, ...]
    full_text_fields: tuple[str, ...]
    attribute_fields: tuple[str, ...]
    scalar_index_fields: tuple[str, ...]
    display_fields: tuple[str, ...]
    vector_field: str | None
    vector_dimensions: int | None
    distance_metric: str | None
    vector_search: str | None
    # Which ANN structure `approximate` builds (issue #476); None without a
    # vector. Stores that build one kind refuse the others at compile time via
    # `index_config_refusal`.
    vector_index: str | None
    config_fingerprint: str
    # Canonical JSON of the semantic descriptor (issue #344). Persisted with
    # the collection so a later publish can name which field changed rather
    # than only observing that the digest moved.
    descriptor: str
    # The pre-#344 digest for this same config, used only to recognize a
    # collection stamped before the descriptor existed and prove it unchanged.
    # Removable with the rest of the legacy path (#321 category 1).
    legacy_config_fingerprint: str
    # The digest to fingerprint this publish's rows under, which is *not*
    # always `config_fingerprint`. An index-only change leaves every stored row
    # byte-identical, so advancing it would declare all of them changed and
    # rewrite a corpus to build an index over vectors nothing touched
    # (issue #495). Resolved against the stored stamp once the collection has
    # been inspected; equal to `config_fingerprint` for a new collection.
    row_fingerprint: str
    arrow_schema: pa.Schema
    # The upstream generation this collection's rows were last complete for,
    # and how many rows that was (issue #508). Set by the publish once every
    # page has been reconciled and before the index build, which is where
    # #492's incident died; a resume that finds the upstream generation
    # unchanged and the row count intact skips the read entirely. None is the
    # correct value for every construction but that one — it means "not known
    # complete for any generation" — so these default, against the usual rule,
    # and sit last so the dataclass stays valid.
    source_generation: str | None = None
    source_rows: int | None = None
    # How far a segmented warehouse read got before its attempt stopped, as a
    # `SnapshotResumePoint` stamp (issue #614). Set only while the row loop is
    # running and cleared once the generation is stamped complete, so a stamp
    # present here means a read that can be continued, not one that finished.
    source_progress: str | None = None


@dataclass(frozen=True, repr=False)
class IndexedRow:
    record_id: str
    values: Mapping[str, Any]
    input_fingerprint: str

    def __post_init__(self) -> None:
        if not self.record_id:
            raise RetrievalError("Indexed row ID must not be empty")
        if not self.input_fingerprint:
            raise RetrievalError("Indexed row fingerprint must not be empty")
        object.__setattr__(self, "values", MappingProxyType(dict(self.values)))


@dataclass(frozen=True)
class MutationOutcome:
    status: str
    safe_error_code: str | None = None


@dataclass(frozen=True)
class MutationReceipt:
    """What a store durably applied for one mutation call.

    `atomic` asserts that this receipt is **complete and trustworthy**: every
    outcome in it is durable, and none of the call's records is unaccounted
    for. A store establishes that either by the batch being one transaction
    (`ATOMIC_BATCH_MUTATION`) or by confirming each record landed before
    returning (`EXACT_MUTATION_RECEIPTS`) — the two proofs the receipt
    contract accepts. A store that can do neither raises instead of returning
    a receipt, so core advances no state and the retry replays the batch.

    It is deliberately not "the backend ran one transaction": a store may
    have to split a payload its backend cannot take whole (issue #592), and
    the question this field answers for the publish loop is whether the
    receipt may be trusted, not how many transactions produced it.
    """

    mutation_digest: str
    atomic: bool
    outcomes: tuple[MutationOutcome, ...]

    @property
    def acknowledged(self) -> bool:
        return self.atomic and all(
            outcome.status in {"applied", "deleted", "absent"} for outcome in self.outcomes
        )


@dataclass(frozen=True)
class CollectionMetadata:
    physical_name: str
    config_fingerprint: str | None
    # None for a collection published before #344, which carries only the
    # legacy digest. Such a collection is re-stamped in place once its
    # configuration is proven unchanged; it is never rebuilt for this.
    descriptor: str | None
    physical_generation: str
    row_count: int
    schema: pa.Schema
    # The config digest the stored rows were fingerprinted under (issue #495).
    # None on a collection stamped before this existed, where that digest was
    # necessarily `config_fingerprint` — so the fallback is not a guess, it is
    # what those rows were actually written with.
    row_fingerprint: str | None = None
    # The upstream generation the rows were last complete for, and the count
    # then (issue #508). Absent on a generation that never finished its row
    # loop, or was stamped before this existed.
    source_generation: str | None = None
    source_rows: int | None = None
    source_progress: str | None = None
    # What the approximate vector index was trained on, and how many vectors
    # extension has placed into it since (issue #683). None where the store
    # does not train an index, or has not recorded one yet.
    vector_index_trained_rows: int | None = None
    vector_index_extended_rows: int | None = None


class StoreRole(StrEnum):
    """What the process holding a store is doing with it (issue #479).

    A store's cache budget is the one setting where publishing and serving want
    opposite things, and both reach the store through `create_store`:

    - `PUBLISH` is writing. It competes with the merge and the index build for
      one container ceiling, and caching an index it is in the middle of
      replacing buys it nothing.
    - `SERVE` is querying. ANN latency depends on the index staying resident,
      so shrinking its cache trades away the thing the index exists to provide.
    - `INSPECT` reads descriptors and row counts — compile, manifest, ledger
      admin. It never touches an index.

    The role is what a *default* is chosen from; it is not a permission. An
    explicit setting in the profile wins in every role.

    Required of every caller rather than defaulted, deliberately: the right
    value depends on what the caller is about to do, so a default would hand a
    publisher or a query process the wrong budget silently — cache churn with
    nothing saying why (Codex review, #479). A new caller has to choose.
    """

    PUBLISH = "publish"
    SERVE = "serve"
    INSPECT = "inspect"


class RetrievalStore(ABC):
    def __init__(
        self,
        config: RetrievalStoreConfig,
        *,
        project_name: str,
        target_name: str,
        alias: str,
        role: StoreRole,
    ) -> None:
        self.config = config
        self.project_name = project_name
        self.target_name = target_name
        self.alias = alias
        self.role = role

    @classmethod
    @abstractmethod
    def store_type(cls) -> str: ...

    @classmethod
    @abstractmethod
    def config_model(cls) -> type[RetrievalStoreConfig]: ...

    @classmethod
    @abstractmethod
    def capabilities(cls) -> RetrievalCapabilities: ...

    @classmethod
    @abstractmethod
    def implementation_identity(cls) -> str: ...

    @abstractmethod
    def __enter__(self) -> Self: ...

    @abstractmethod
    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None: ...

    @abstractmethod
    def safe_descriptor(self) -> SafeRetrievalTarget: ...

    def publisher_fence(self, collection: str) -> AbstractContextManager[None]:
        """Store-enforced exclusive publisher fence for one collection.

        Adapters advertising SINGLE_HOST_PUBLISHER_LOCK must return a context
        manager that excludes every other publisher process for the fence's
        lifetime and raises RetrievalError when the fence is already held.
        Adapters relying on PROVIDER_ENFORCED_FENCING or
        IMMUTABLE_GENERATION_ACTIVATION enforce their proof inside mutation
        and activation instead and may keep this default."""
        del collection
        capabilities = self.capabilities()
        if RetrievalFeature.SINGLE_HOST_PUBLISHER_LOCK in capabilities.features:
            raise RetrievalError(
                "Retrieval store advertises single_host_publisher_lock but does "
                "not implement publisher_fence()"
            )
        return nullcontext()

    @abstractmethod
    def state_descriptor(self, collection: str) -> StateRetrievalTarget: ...

    @abstractmethod
    def physical_collection(
        self, logical_name: str, *, generation: str | None = None
    ) -> str:
        """The physical collection backing `logical_name`.

        With `generation=None` this must return the name used before issue
        #355 existed, unchanged — that is the collection every already
        published index still lives in, and renaming it would strand the data.
        A generation token names a distinct, privately built collection that
        activation may later point the logical name at.
        """

    def list_collections(self) -> tuple[str, ...]:
        """Every physical collection name visible in this store's namespace.

        Used to find generations the serving ledger no longer points at. The
        names are unfiltered by ownership: `drop_collection` is what refuses a
        collection stel does not own, and it should stay the single place that
        decides that.
        """
        capabilities = self.capabilities()
        if RetrievalFeature.PRIVATE_GENERATION_BUILD in capabilities.features:
            raise RetrievalError(
                "Retrieval store advertises private_generation_build but does "
                "not implement list_collections()"
            )
        raise RetrievalCapabilityError(
            f"Retrieval store '{self.store_type()}' cannot list collections"
        )

    def drop_collection(self, name: str) -> bool:
        """Remove a physical collection, returning whether one was removed.

        Used to retire a superseded generation and to clean up a private build
        that failed before activation. Never called on the active generation;
        the caller resolves that through the serving ledger first.
        """
        del name
        capabilities = self.capabilities()
        if RetrievalFeature.PRIVATE_GENERATION_BUILD in capabilities.features:
            raise RetrievalError(
                "Retrieval store advertises private_generation_build but does "
                "not implement drop_collection()"
            )
        raise RetrievalCapabilityError(
            f"Retrieval store '{self.store_type()}' cannot drop collections"
        )

    def sync_to_mirror(self, collection: str) -> MirrorCopy:
        """Make the mirror hold `collection` exactly as the primary does.

        A byte copy, never a re-write: the mirror holds the same versions and
        the same indices, so a restore serves without rebuilding anything
        (issue #666). The caller holds a query lease on the generation being
        copied, which is what keeps an in-place publisher and a retirement
        sweep off it for the duration. Idempotent: an interrupted copy is
        finished by the next one.
        """
        del collection
        raise RetrievalCapabilityError(
            f"Retrieval store '{self.store_type()}' cannot keep a mirror"
        )

    def restore_from_mirror(self, collection: str) -> MirrorCopy:
        """Copy `collection` from the mirror into the primary.

        Copies only what the primary lacks and never replaces or removes a
        file there, so a primary that has diverged from the mirror is refused
        rather than overwritten. Idempotent, like the sync.
        """
        del collection
        raise RetrievalCapabilityError(
            f"Retrieval store '{self.store_type()}' cannot keep a mirror"
        )

    def mirror_collections(self) -> tuple[str, ...]:
        """Every collection the mirror holds, by physical name."""
        raise RetrievalCapabilityError(
            f"Retrieval store '{self.store_type()}' cannot keep a mirror"
        )

    def drop_mirror_collection(self, name: str) -> None:
        """Remove one collection from the mirror. Never touches the primary."""
        del name
        raise RetrievalCapabilityError(
            f"Retrieval store '{self.store_type()}' cannot keep a mirror"
        )

    def index_config_refusal(
        self, *, vector_search: str | None, vector_index: str | None
    ) -> str | None:
        """Why this store instance cannot build the declared index, if it cannot.

        Returns None when it can. `capabilities()` is a classmethod and answers
        for the store *type*; some refusals depend on the resolved store
        *config*, and those still have to be findable before any mutation.
        DuckDB is the live case: it will not build a persistent HNSW index
        without `hnsw_experimental_persistence`, which its capability set
        cannot express.

        This exists because the refusal used to surface only from
        `ensure_indexes`, at the very end of a publish. That was survivable
        while a vector-search change forced a rebuild into a private
        generation. Once such a change became compatible (issue #461), an
        in-place evolution could restamp the live collection, republish every
        row, and only then discover the store would not build the index — with
        the serving pointer already cleared by the in-place claim (Codex
        review, #461).
        """
        del vector_search, vector_index
        return None

    @abstractmethod
    def inspect_collection(self, name: str) -> CollectionMetadata | None: ...

    @abstractmethod
    def create_collection(self, spec: CollectionSpec) -> CollectionMetadata: ...

    def seed_collection(self, spec: CollectionSpec, *, source: str) -> int:
        """Fill `spec`'s collection with `source`'s rows, returning the count.

        Called only for a change that leaves every stored row byte-identical,
        so this is a copy and never a transformation — the caller has already
        established that the source rows satisfy the target's contract. The
        target must exist and be empty.

        Implementations must copy in bounded memory. The corpus that motivated
        this is ~11GB of vectors, and materializing it to move it would trade
        one resource failure for another (issues #473, #495).
        """
        del spec, source
        capabilities = self.capabilities()
        if RetrievalFeature.COLLECTION_SEEDING in capabilities.features:
            raise RetrievalError(
                "Retrieval store advertises collection_seeding but does not "
                "implement seed_collection()"
            )
        raise RetrievalCapabilityError(
            f"Retrieval store '{self.store_type()}' cannot seed a collection"
        )

    @abstractmethod
    def restamp_collection(self, spec: CollectionSpec) -> None:
        """Rewrite a collection's stored descriptor, leaving its rows alone.

        Called only after the caller has proven the configuration is unchanged
        and the stamp is merely in an older format (issue #344). Stores that
        cannot rewrite a stamp in place should raise rather than silently
        succeed: a caller that believes a collection was re-stamped will not
        try again.
        """

    @abstractmethod
    def upsert(
        self,
        collection: str,
        rows: Sequence[IndexedRow],
        *,
        id_field: str,
        mutation_digest: str,
    ) -> MutationReceipt: ...

    def append(
        self,
        collection: str,
        rows: Sequence[IndexedRow],
        *,
        id_field: str,
        mutation_digest: str,
    ) -> MutationReceipt:
        """Publish disjoint, validated batches into a fresh private generation.

        The caller guarantees a unique-key snapshot and never retries a batch
        into this generation. Failure abandons it. Stores may avoid merge
        planning against all previously written rows; keyed upsert is the
        compatible fallback. Receipts retain the same durable-write contract.
        """
        return self.upsert(
            collection, rows, id_field=id_field, mutation_digest=mutation_digest
        )

    @abstractmethod
    def delete(
        self,
        collection: str,
        record_ids: Sequence[str],
        *,
        id_field: str,
        mutation_digest: str,
    ) -> MutationReceipt: ...

    @abstractmethod
    def count_present(
        self, collection: str, record_ids: Sequence[str], *, id_field: str
    ) -> int:
        """How many of `record_ids` the collection holds a row for.

        A membership probe for activating a generation from its publication
        state (issue #615): state that vouches for a row the store does not
        hold would make reconciliation skip that row forever, so before the
        state is trusted a sample of its keys is checked here. Bounded by the
        caller's sample size, never by the collection."""

    @abstractmethod
    def iter_record_ids(
        self, collection: str, *, id_field: str, page_size: int
    ) -> Iterator[Sequence[str]]:
        """Stream every id the collection holds, `page_size` at a time.

        The complement of `count_present`, for the same command (issue #615):
        a row the publication state does not describe is invisible to stale
        discovery, which enumerates state keys, so activation has to find such
        rows from the collection's side and record them. Ids only, never rows,
        and in pages, so residency is bounded by `page_size` and not by the
        corpus. No order is promised; each id appears exactly once."""

    @abstractmethod
    def ensure_indexes(self, spec: CollectionSpec) -> CollectionMetadata: ...

    @abstractmethod
    def drop_indexes(self, collection: str) -> int:
        """Remove every index from `collection`, returning how many went.

        For a *private generation about to be written*, and nothing else.
        `ensure_indexes` rebuilds whatever this removes once the writes are
        done, which is the order a fresh build already follows: the page loop
        runs against an unindexed table and the indices are built once at the
        end (`execution/search.py`).

        Resuming broke that order. An adopted generation arrives carrying the
        indices its earlier attempt built, so every page then paid to maintain
        them — measured at 3.6-4.1x per-page growth over 29 pages against a
        flat 1.1x unindexed, and 37% slower overall than dropping and
        rebuilding once (issue #616). This is how a resume gets the fresh
        path's shape back.

        Must be idempotent, and a collection with no indices is not an error:
        the caller cannot know what an earlier attempt got as far as building.

        Never call this on a collection serving reads. It is safe where it is
        used because a resumable generation is always private and never the
        active one, which `resumable_generation` guarantees by excluding the
        active collection from its candidates.
        """

    @abstractmethod
    def vector_search(
        self,
        collection: str,
        vector: Sequence[float],
        *,
        vector_field: str,
        metric: DistanceMetric,
        limit: int,
        columns: Sequence[str] | None = None,
        predicates: Sequence[RetrievalPredicate] = (),
        refine_factor: int | None = None,
        nprobes: int | None = None,
    ) -> pa.Table:
        """Rank rows by distance to `vector`, under `metric`.

        `metric` is required and the store must rank by it. Under
        `search: exact` there is no index to remember a metric, so the query
        is the only thing that can carry the one the model declared; left to
        their own defaults, LanceDB ranked by L2 and DuckDB by cosine
        whatever the config said (issue #700). The caller has already checked
        that the collection was published under the same configuration
        fingerprint, so the declared metric is the collection's metric.

        `refine_factor` asks a store that answers from a *compressed* index to
        re-rank its candidates against the stored vectors before returning
        them, trading `limit * refine_factor` vector reads for an exact
        ordering and an exact score (issue #520). `nprobes` asks a store that
        answers from a *partitioned* index how many partitions to search
        before it re-ranks anything, trading scan time for candidates the
        re-rank can see at all (issue #684). `refine_factor` is advisory: a
        store that computes true distances ignores it, because there is
        nothing to re-rank. `nprobes` is not: preflight refuses it for a store
        that does not declare `PARTITION_PROBES`, so a store receives a value
        only if it can honor one.
        """

    @abstractmethod
    def text_search(
        self,
        collection: str,
        query: str,
        *,
        text_field: str,
        limit: int,
        columns: Sequence[str] | None = None,
        predicates: Sequence[RetrievalPredicate] = (),
    ) -> pa.Table:
        """Rank rows by BM25 over `text_field`.

        `query` is literal text, never the store's query syntax: quotes,
        operators and punctuation are tokenized as they are in a document, so
        no query string is malformed (issue #1157).
        """

    @abstractmethod
    def has_searchable_terms(
        self, collection: str, query: str, *, text_field: str
    ) -> bool | None:
        """Whether the published text index keeps any word of `query`.

        Must be answered with that index's own tokenizer, stop words included,
        never a separate guess at them: False tells a reader that no document
        could have matched. None is "this store cannot tell". Asked only after
        a text search found nothing.
        """
