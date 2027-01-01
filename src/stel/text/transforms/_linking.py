"""Shared execution for the built-in entity-linking child-table transform.

The driver here owns mention identity, the passthrough/include projection,
ambiguity policy, and row shaping. The per-resolver matching (alias-table text
matching or vector similarity) is delegated to the resolver selected by the
``resolver`` option; see ``stel.text.linking``.
"""
from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import polars as pl

from ...entity_link_options import (
    AliasTableResolverOptions,
    parse_entity_link_options,
    parse_vocabulary_alias_source,
)
from ...ordinary_words import FlagReason, OrdinaryWords, load_ordinary_words
from ...transforms import IncrementalContract, ReferenceDep, TransformContext
from ..linking import (
    EntityResolver,
    LinkStatus,
    NamespaceResolution,
    entity_link_id,
    get_resolver,
    vocabulary_alias_rows,
)
from ._ordinary_word_guard import (
    ORDINARY_WORD_GUARD_VERSION,
    GuardedMention,
    OrdinaryWordGuardPass,
)

log = logging.getLogger(__name__)

# Aliases a run's warning names; the rest are counted.
_NAMED_ALIASES = 10

_LINK_SCHEMA: dict[str, pl.DataType] = {
    "entity_link_id": pl.String(),
    "document_id": pl.String(),
    "mention_id": pl.String(),
    "entity_namespace": pl.String(),
    "canonical_id": pl.String(),
    "match_method": pl.String(),
    # Reserved for score-producing resolvers; the deterministic alias-table
    # resolver always emits null rather than implying a calibrated confidence.
    "match_score": pl.Float64(),
    "status": pl.String(),
    "resolver": pl.String(),
    "resolver_version": pl.String(),
    "alias_set_version": pl.String(),
}

# Added only under `ordinary_word_guard: require_context`, so a table built
# without the guard keeps its columns.
_GUARD_SCHEMA: dict[str, pl.DataType] = {
    "status_reason": pl.String(),
    "held_canonical_id": pl.String(),
}


@dataclass(frozen=True)
class _Mention:
    mention_id: str
    document_id: str
    text: Any
    signal: Any
    passthrough: dict[str, Any] = field(default_factory=dict)
    included: dict[str, Any] = field(default_factory=dict)


def validate_link_options(options: Mapping[str, Any]) -> None:
    parsed = parse_entity_link_options(options)
    vocab_name = parse_vocabulary_alias_source(parsed.aliases)
    if vocab_name is not None and not isinstance(parsed, AliasTableResolverOptions):
        raise ValueError(
            f"`aliases: vocab.{vocab_name}` is only supported for "
            f"`resolver: alias_table`; `resolver: {parsed.resolver}` requires "
            "`aliases` to name an upstream model"
        )


def _vocab_aliases(options: Any) -> str | None:
    """The vocabulary name when `options.aliases` is `vocab.<name>` and the
    resolver is `alias_table` — the only resolver issue #627 covers — else
    `None`. `validate_link_options` has already rejected the syntax on any
    other resolver, so this only needs to recognize the one case that matters
    here."""
    if not isinstance(options, AliasTableResolverOptions):
        return None
    return parse_vocabulary_alias_source(options.aliases)


def declared_link_dependencies(options: Mapping[str, Any]) -> tuple[str, ...]:
    """The mentions model, and the alias model when `aliases` names one — a
    declared vocabulary (issue #627) is project config, not a DAG dependency.
    `_dep_frames` enforces the same set at runtime; declaring it lets the
    compiler reject a misspelled or stale `depends_on` before any model is
    materialized."""
    return _dependencies(parse_entity_link_options(options))


def _dependencies(options: Any) -> tuple[str, ...]:
    documents = _documents_model(options)
    return (
        options.mentions,
        *(() if _vocab_aliases(options) is not None else (options.aliases,)),
        *(() if documents is None else (documents,)),
    )


def _documents_model(options: Any) -> str | None:
    """The model the guard reads the text around a mention from, if any."""
    if not isinstance(options, AliasTableResolverOptions) or options.context_markers is None:
        return None
    return options.context_markers.documents


def declared_link_code_version_identity(
    options: Mapping[str, Any], project_dir: Path
) -> dict[str, str]:
    """The active resolver's name and version.

    A built-in transform module has no project-local file, so
    `compute_model_code_version`'s file hash cannot see which internal
    resolver implementation it selected, or that resolver's own version
    constant — reported here instead (issue #627 review), so e.g. an
    `ALIAS_RESOLVER_VERSION` bump invalidates an already-materialized
    incremental model's rows the same way a project-local transform file
    edit would.

    The word list and the guard's rules join it only where they decide a link,
    so a release that edits the bundled list leaves every other model alone.
    """
    parsed = parse_entity_link_options(options)
    resolver = get_resolver(parsed.resolver)
    identity = {"resolver": resolver.name, "resolver_version": resolver.version}
    if isinstance(parsed, AliasTableResolverOptions) and parsed.requires_context:
        words = load_ordinary_words(parsed.ordinary_words, project_dir)
        identity["ordinary_word_guard_version"] = ORDINARY_WORD_GUARD_VERSION
        identity["ordinary_words"] = words.fingerprint()
    return identity


def declared_link_incremental_contract(options: Mapping[str, Any]) -> IncrementalContract:
    """Parents are documents in the `mentions` model. The `aliases` model, when
    `aliases` names one, is a whole-table reference input, so an alias/reference
    edit re-links every document (issue #218); a declared vocabulary is
    project config instead, with no reference table to track, so an edit to it
    requires `--full-refresh` like any other config change (issue #627). Child
    rows are keyed by `entity_link_id`. This holds for every resolver, since
    the shared driver fixes those output columns."""
    parsed = parse_entity_link_options(options)
    reference_deps: list[str | ReferenceDep] = []
    if _vocab_aliases(parsed) is None:
        reference_deps.append(parsed.aliases)
    if isinstance(parsed, AliasTableResolverOptions) and parsed.context_markers is not None:
        markers = parsed.context_markers
        if markers.documents is not None:
            # A mention only reads its own document's text, so an edited
            # document re-links that document and no other.
            reference_deps.append(
                ReferenceDep(markers.documents, join_key=markers.documents_id_field)
            )
    return IncrementalContract(
        parent_key="document_id",
        child_key="entity_link_id",
        parent_source=parsed.mentions,
        parent_source_key=parsed.document_id_field,
        reference_deps=tuple(reference_deps),
    )


def run_links(
    deps: dict[str, pl.DataFrame],
    ctx: TransformContext,
) -> pl.DataFrame:
    options = parse_entity_link_options(ctx.options)
    resolver = get_resolver(options.resolver)
    mentions_frame, aliases_frame = _dep_frames(deps, options, ctx)
    resolver.validate_frames(mentions_frame, aliases_frame, options)
    mentions, schema = _input_mentions(mentions_frame, options, resolver)
    if not mentions:
        return pl.DataFrame(schema=schema)

    reference = resolver.build_reference(aliases_frame, options)
    reference_version = reference.fingerprint

    def resolve(signal: Any) -> dict[str, NamespaceResolution]:
        return reference.resolve(signal) if signal is not None else {}

    guard: OrdinaryWordGuardPass | None = None
    if isinstance(options, AliasTableResolverOptions) and options.guard != "off":
        words = load_ordinary_words(options.ordinary_words, ctx.project_dir)
        _warn_of_ordinary_words(aliases_frame, options, words)
        if options.requires_context:
            documents = _documents_model(options)
            guard = OrdinaryWordGuardPass(
                options,
                words,
                resolve=resolve,
                mentions=[
                    GuardedMention(
                        mention_id=mention.mention_id,
                        document_id=mention.document_id,
                        text=mention.signal,
                        start=mention.passthrough.get("start"),
                        end=mention.passthrough.get("end"),
                    )
                    for mention in mentions
                ],
                documents=None if documents is None else deps[documents],
            )

    rows: list[dict[str, Any]] = []
    ambiguous_pairs: list[tuple[str, str]] = []
    for mention in mentions:
        held: dict[str, FlagReason] = {}
        if guard is None:
            resolutions = resolve(mention.signal)
        else:
            resolutions, held = guard.outcome(mention.mention_id)
        if not resolutions:
            rows.append(
                _link_row(
                    mention,
                    options,
                    reference_version,
                    resolver.version,
                    namespace=None,
                    canonical_id=None,
                    method=None,
                    score=None,
                    status="unmatched",
                )
            )
            continue
        for namespace in sorted(resolutions):
            resolution = resolutions[namespace]
            if namespace in held:
                rows.extend(
                    _held_row(
                        mention,
                        options,
                        reference_version,
                        resolver.version,
                        namespace=namespace,
                        canonical_id=candidate.canonical_id,
                        method=resolution.method,
                        reason=f"{held[namespace]}_without_context",
                    )
                    for candidate in resolution.candidates
                )
                continue
            if resolution.status == "ambiguous":
                ambiguous_pairs.append((mention.mention_id, namespace))
            for candidate in resolution.candidates:
                rows.append(
                    _link_row(
                        mention,
                        options,
                        reference_version,
                        resolver.version,
                        namespace=namespace,
                        canonical_id=candidate.canonical_id,
                        method=resolution.method,
                        score=candidate.score,
                        status=resolution.status,
                    )
                )

    if ambiguous_pairs and options.on_ambiguity == "error":
        shown = ", ".join(
            f"(mention {mention_id}, namespace {namespace})"
            for mention_id, namespace in ambiguous_pairs[:5]
        )
        raise ValueError(
            f"{len(ambiguous_pairs)} mention/namespace pairs are ambiguous and "
            f"on_ambiguity is 'error'; first: {shown}"
        )
    return pl.DataFrame(rows, schema=schema, strict=False)


def _warn_of_ordinary_words(
    aliases_frame: pl.DataFrame, options: AliasTableResolverOptions, words: OrdinaryWords
) -> None:
    """Under `warn`, name the aliases in the log. For an alias table this is the
    only place they can be named, since `stel plan` does not read one."""
    flagged: set[str] = set()
    pairs = aliases_frame.select(options.namespace_field, options.alias_text_field).unique()
    for namespace, alias in pairs.iter_rows():
        rule = options.rule_for(namespace)
        if rule.guard == "warn" and words.flag(alias, rule.min_alias_chars) is not None:
            flagged.add(alias)
    if not flagged:
        return
    named = ", ".join(sorted(flagged)[:_NAMED_ALIASES])
    more = len(flagged) - _NAMED_ALIASES
    log.warning(
        "%d aliases in '%s' are ordinary words or too short, and link wherever the "
        "word is used: %s%s. `ordinary_word_guard: require_context` holds them back.",
        len(flagged),
        options.aliases,
        named,
        f" and {more} more" if more > 0 else "",
    )


def _dep_frames(
    deps: dict[str, pl.DataFrame],
    options: Any,
    ctx: TransformContext,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    vocab_name = _vocab_aliases(options)
    expected = set(_dependencies(options))
    if vocab_name is not None:
        if set(deps) != expected:
            raise ValueError(
                "Entity linking expects a dependency named by the `mentions` "
                f"option ({sorted(expected)}); got: {sorted(deps)}"
            )
        # The compiler's preflight (`link_contracts.validate_link_project_contracts`)
        # already rejected an undeclared vocabulary name before any model ran;
        # this is a defensive backstop for a caller that built `ctx` directly.
        vocabulary = ctx.vocabularies.get(vocab_name)
        if vocabulary is None:
            raise ValueError(
                f"`aliases: vocab.{vocab_name}` is not declared under "
                f"`vocabularies:`. Available: {sorted(ctx.vocabularies) or '(none declared)'}"
            )
        # `vocabulary_alias_rows` always uses these three names; rename to
        # whatever `build_reference` is actually configured to read
        # (`alias_text_field`/`namespace_field`/`canonical_id_field`), which
        # may be overridden the same as for a table-backed alias source
        # (#643 review — these were previously silently ignored here).
        aliases_frame = pl.DataFrame(
            vocabulary_alias_rows(vocab_name, vocabulary),
            schema={
                "alias": pl.String,
                "entity_namespace": pl.String,
                "canonical_id": pl.String,
            },
        ).rename(
            {
                "alias": options.alias_text_field,
                "entity_namespace": options.namespace_field,
                "canonical_id": options.canonical_id_field,
            }
        )
        return deps[options.mentions], aliases_frame
    if set(deps) != expected:
        raise ValueError(
            "Entity linking expects dependencies named by the `mentions` and "
            f"`aliases` options ({sorted(expected)}); got: {sorted(deps)}"
        )
    return deps[options.mentions], deps[options.aliases]


def _input_mentions(
    frame: pl.DataFrame,
    options: Any,
    resolver: EntityResolver,
) -> tuple[list[_Mention], dict[str, pl.DataType]]:
    text_needed = resolver.text_required() or options.include_mention_text
    required = {
        options.mention_id_field,
        options.document_id_field,
        *(({options.mention_text_field}) if text_needed else set()),
        *resolver.required_mention_columns(options),
    }
    passthrough_fields = {
        name: field_name
        for name, field_name in (
            ("label", options.label_field),
            ("start", options.start_field),
            ("end", options.end_field),
        )
        if field_name is not None
    }
    missing = sorted(
        {
            field_name
            for field_name in (*required, *passthrough_fields.values())
            if field_name not in frame.columns
        }
    )
    if missing:
        text_hint = (
            " If mention text is absent, the upstream NLP transform may need "
            "`include_text: true`."
            if text_needed and options.mention_text_field in missing
            else ""
        )
        raise ValueError(
            f"Mentions model '{options.mentions}' is missing configured columns "
            f"{missing}; got: {sorted(frame.columns)}.{text_hint}"
        )

    schema = dict(_LINK_SCHEMA)
    if isinstance(options, AliasTableResolverOptions) and options.requires_context:
        schema.update(_GUARD_SCHEMA)
    for output_name, field_name in passthrough_fields.items():
        schema[output_name] = frame.schema[field_name]
    if options.include_mention_text:
        schema["mention_text"] = pl.String()

    missing_fields = sorted(set(options.include_fields) - set(frame.columns))
    if missing_fields:
        raise ValueError(f"include_fields contains unknown columns: {missing_fields}")
    collisions = sorted(set(options.include_fields) & (set(schema) | {"mention_text"}))
    if collisions:
        raise ValueError(
            f"include_fields collides with entity-link output columns: {collisions}"
        )
    schema.update({field_name: frame.schema[field_name] for field_name in options.include_fields})

    has_text_column = options.mention_text_field in frame.columns
    mentions: list[_Mention] = []
    seen_ids: set[str] = set()
    for row in frame.iter_rows(named=True):
        mention_id = _required_id(row, options.mention_id_field, "Mention ID")
        if mention_id in seen_ids:
            raise ValueError(
                f"Mention ID column '{options.mention_id_field}' contains "
                f"duplicate value '{mention_id}'"
            )
        seen_ids.add(mention_id)
        document_id = _required_id(row, options.document_id_field, "Document ID")
        mentions.append(
            _Mention(
                mention_id=mention_id,
                document_id=document_id,
                text=row[options.mention_text_field] if has_text_column else None,
                signal=resolver.mention_signal(row, options),
                passthrough={
                    output_name: row[field_name]
                    for output_name, field_name in passthrough_fields.items()
                },
                included={
                    field_name: row[field_name] for field_name in options.include_fields
                },
            )
        )
    return mentions, schema


def _required_id(row: Mapping[str, Any], field_name: str, description: str) -> str:
    raw = row[field_name]
    if raw is None or not str(raw).strip():
        raise ValueError(
            f"{description} column '{field_name}' contains null or empty values"
        )
    return str(raw)


def _link_row(
    mention: _Mention,
    options: Any,
    reference_version: str,
    resolver_version: str,
    *,
    namespace: str | None,
    canonical_id: str | None,
    method: str | None,
    score: float | None,
    status: LinkStatus,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "entity_link_id": entity_link_id(
            mention_id=mention.mention_id,
            document_id=mention.document_id,
            entity_namespace=namespace,
            canonical_id=canonical_id,
            match_method=method,
            status=status,
        ),
        "document_id": mention.document_id,
        "mention_id": mention.mention_id,
        "entity_namespace": namespace,
        "canonical_id": canonical_id,
        "match_method": method,
        "match_score": score,
        "status": status,
        "resolver": options.resolver,
        "resolver_version": resolver_version,
        "alias_set_version": reference_version,
        **mention.passthrough,
        **mention.included,
    }
    if options.include_mention_text:
        row["mention_text"] = mention.text
    return row


def _held_row(
    mention: _Mention,
    options: Any,
    reference_version: str,
    resolver_version: str,
    *,
    namespace: str,
    canonical_id: str,
    method: str,
    reason: str,
) -> dict[str, Any]:
    """A match the guard did not make a link of.

    `canonical_id` is null, because readers of `ambiguous` rows count and draw
    the entity it names (ADR-0112). `held_canonical_id` says what it would have
    linked to."""
    row = _link_row(
        mention,
        options,
        reference_version,
        resolver_version,
        namespace=namespace,
        canonical_id=None,
        method=method,
        score=None,
        status="ambiguous",
    )
    row["entity_link_id"] = entity_link_id(
        mention_id=mention.mention_id,
        document_id=mention.document_id,
        entity_namespace=namespace,
        canonical_id=canonical_id,
        match_method=method,
        status="ambiguous",
        status_reason=reason,
    )
    row["status_reason"] = reason
    row["held_canonical_id"] = canonical_id
    return row
