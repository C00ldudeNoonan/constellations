"""Entity-link options and their parsing, free of the resolver implementations.

The compiler validates `link_entities` options before any run, and validating a
project is configuration work: it must not import polars or the text-processing
package (issue #823, ALE-791). The option models, the discriminated union and the
parsers live here; the resolvers that act on them stay in `stel.text.linking`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    TypeAdapter,
    field_validator,
    model_validator,
)

from .config.vocabulary import VALUES_FROM_PATTERN

MatchMethod = Literal["exact", "normalized"]
SimilarityMetric = Literal["cosine", "euclidean", "dot"]
FuzzyMetric = Literal["trigram_dice", "jaccard_token"]
OrdinaryWordGuard = Literal["off", "warn", "require_context"]


def _require_non_empty(value: str) -> str:
    normalized = value.strip()
    if not normalized:
        raise ValueError("must not be empty")
    return normalized


def _reject_coerced_number(value: Any) -> Any:
    """Reject a boolean or string before Pydantic's lax coercion turns it into a
    float. Without this, ``threshold: true`` silently becomes ``1.0`` and
    ``threshold: "0.5"`` becomes ``0.5``, quietly changing which links match —
    contrary to the strict preflight-validation contract. ``int`` is still
    accepted (YAML ``0``/``1``) and coerced to ``float`` downstream."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError("must be a number, not a boolean or a string")
    return value


def _guard_from_yaml(value: Any) -> Any:
    """YAML 1.1 reads a bare `off` as false, so the documented spelling arrives
    here as a boolean. `on` has no meaning and stays an error."""
    return "off" if value is False else value


def _ordered_unique_methods(
    values: tuple[MatchMethod, ...],
) -> tuple[MatchMethod, ...]:
    if not values:
        raise ValueError("match_methods must not be empty")
    if len(values) != len(set(values)):
        raise ValueError("match_methods entries must be unique")
    return values


class EntityLinkBaseOptions(BaseModel):
    """Fields shared by every resolver: mention identity, privacy controls, and
    the passthrough/include projection. Resolver-specific matching inputs live on
    the concrete subclasses."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    mentions: str
    aliases: str
    mention_id_field: str = "entity_id"
    document_id_field: str = "document_id"
    mention_text_field: str = "entity_text"
    label_field: str | None = "label"
    start_field: str | None = "start"
    end_field: str | None = "end"
    namespace_field: str = "entity_namespace"
    canonical_id_field: str = "canonical_id"
    on_ambiguity: Literal["keep", "error"] = "keep"
    include_fields: tuple[str, ...] = ()
    include_mention_text: StrictBool = False

    @field_validator(
        "mentions",
        "aliases",
        "mention_id_field",
        "document_id_field",
        "mention_text_field",
        "namespace_field",
        "canonical_id_field",
    )
    @classmethod
    def _non_empty_string(cls, value: str) -> str:
        return _require_non_empty(value)

    @field_validator("label_field", "start_field", "end_field")
    @classmethod
    def _non_empty_optional_string(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip()
        if not normalized:
            raise ValueError("must not be empty; use null to disable")
        return normalized

    @field_validator("include_fields")
    @classmethod
    def _unique_include_fields(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        normalized = tuple(value.strip() for value in values)
        if any(not value for value in normalized):
            raise ValueError("include_fields entries must not be empty")
        if len(normalized) != len(set(normalized)):
            raise ValueError("include_fields entries must be unique")
        return normalized

    @model_validator(mode="after")
    def _consistent_references(self) -> EntityLinkBaseOptions:
        if self.mentions == self.aliases:
            raise ValueError(
                "mentions and aliases must reference two different upstream models"
            )
        forbidden = {
            field
            for field in (
                self.mention_id_field,
                self.document_id_field,
                self.mention_text_field,
            )
            if field in self.include_fields
        }
        if forbidden:
            raise ValueError(
                "include_fields must not repeat the mention ID, document ID, or "
                f"mention text field: {sorted(forbidden)}"
            )
        return self


@dataclass(frozen=True)
class MatchRule:
    """How one alias namespace is matched, with every default filled in."""

    match_methods: tuple[MatchMethod, ...]
    case_sensitive: bool
    guard: OrdinaryWordGuard
    min_alias_chars: int | None


class NamespaceRule(BaseModel):
    """One entry of `namespace_rules:`. A field left out takes the model's value."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    match_methods: tuple[MatchMethod, ...] | None = None
    case_sensitive: StrictBool | None = None
    ordinary_word_guard: OrdinaryWordGuard | None = None
    min_alias_chars: StrictInt | None = Field(default=None, ge=1)

    _guard = field_validator("ordinary_word_guard", mode="before")(_guard_from_yaml)

    @field_validator("match_methods")
    @classmethod
    def _methods(
        cls, values: tuple[MatchMethod, ...] | None
    ) -> tuple[MatchMethod, ...] | None:
        return None if values is None else _ordered_unique_methods(values)

    @model_validator(mode="after")
    def _sets_something(self) -> NamespaceRule:
        if all(value is None for value in self.model_dump().values()):
            raise ValueError("a namespace rule must set at least one option")
        return self


class ContextMarkers(BaseModel):
    """Text beside a mention that shows it is the name and not the word."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    # Compared literally: `NYSE:` does not cover `NYSE: LOW`; declare both.
    prefixes: tuple[str, ...] = ()
    # `(LOW)` directly after another detected mention.
    parentheses: StrictBool = False
    # The model holding the text that `start_field`/`end_field` index into.
    # Without it only a prefix inside the mention's own text can be seen.
    documents: str | None = None
    documents_id_field: str = "document_id"
    documents_text_field: str = "text"

    @field_validator("documents", "documents_id_field", "documents_text_field")
    @classmethod
    def _non_empty(cls, value: str | None) -> str | None:
        return None if value is None else _require_non_empty(value)

    @field_validator("prefixes")
    @classmethod
    def _usable_prefixes(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if any(not value.strip() for value in values):
            raise ValueError("prefixes entries must not be empty")
        if len(values) != len(set(values)):
            raise ValueError("prefixes entries must be unique")
        return values

    @model_validator(mode="after")
    def _declares_a_marker(self) -> ContextMarkers:
        if not self.prefixes and not self.parentheses:
            raise ValueError("context_markers must set `prefixes` or `parentheses`")
        if self.parentheses and self.documents is None:
            raise ValueError(
                "`parentheses: true` needs `documents`, the model that holds the "
                "text around a mention"
            )
        return self


class AliasTableResolverOptions(EntityLinkBaseOptions):
    resolver: Literal["alias_table"] = "alias_table"
    alias_text_field: str = "alias"
    match_methods: tuple[MatchMethod, ...] = ("exact", "normalized")
    # `normalized` without the casefold: width and whitespace still fold.
    case_sensitive: StrictBool = False
    namespace_rules: dict[str, NamespaceRule] = Field(default_factory=dict)
    ordinary_word_guard: OrdinaryWordGuard = "off"
    min_alias_chars: StrictInt | None = Field(default=None, ge=1)
    # A project file that replaces the bundled English list, one entry per line.
    ordinary_words: str | None = None
    context_markers: ContextMarkers | None = None

    _guard = field_validator("ordinary_word_guard", mode="before")(_guard_from_yaml)

    @field_validator("alias_text_field")
    @classmethod
    def _non_empty_alias_field(cls, value: str) -> str:
        return _require_non_empty(value)

    @field_validator("match_methods")
    @classmethod
    def _methods(cls, values: tuple[MatchMethod, ...]) -> tuple[MatchMethod, ...]:
        return _ordered_unique_methods(values)

    @field_validator("ordinary_words")
    @classmethod
    def _non_empty_words_path(cls, value: str | None) -> str | None:
        return None if value is None else _require_non_empty(value)

    @field_validator("namespace_rules")
    @classmethod
    def _non_empty_namespaces(
        cls, values: dict[str, NamespaceRule]
    ) -> dict[str, NamespaceRule]:
        if any(not namespace.strip() for namespace in values):
            raise ValueError("namespace_rules keys must not be empty")
        return values

    @model_validator(mode="after")
    def _guard_options_have_a_guard(self) -> AliasTableResolverOptions:
        """An option that only the guard reads, on a model with no guard, would
        do nothing and say nothing."""
        rules = [self.rule_for(None), *map(self.rule_for, self.namespace_rules)]
        if all(rule.guard == "off" for rule in rules):
            unused = [
                name
                for name, value in (
                    ("ordinary_words", self.ordinary_words),
                    ("context_markers", self.context_markers),
                    ("min_alias_chars", self.min_alias_chars),
                )
                if value is not None
            ]
            if unused:
                raise ValueError(
                    f"{unused} need `ordinary_word_guard: warn` or `require_context`"
                )
        for namespace in self.namespace_rules:
            rule = self.rule_for(namespace)
            if self.namespace_rules[namespace].min_alias_chars and rule.guard == "off":
                raise ValueError(
                    f"namespace_rules '{namespace}' sets min_alias_chars, but its "
                    "ordinary_word_guard is off"
                )
        markers = self.context_markers
        if markers is None:
            return self
        if not self.requires_context:
            raise ValueError(
                "context_markers need `ordinary_word_guard: require_context`; "
                "`warn` changes no link"
            )
        if markers.documents is not None:
            if markers.documents in (self.mentions, self.aliases):
                raise ValueError(
                    "context_markers.documents must name a different model from "
                    "mentions and aliases"
                )
            if self.start_field is None or self.end_field is None:
                raise ValueError(
                    "context_markers.documents needs start_field and end_field, "
                    "which locate a mention in the text"
                )
        return self

    def rule_for(self, namespace: str | None) -> MatchRule:
        """The rule for `namespace`; None gives the model's own values."""
        rule = self.namespace_rules.get(namespace) if namespace is not None else None
        if rule is None:
            rule = NamespaceRule.model_construct()
        return MatchRule(
            match_methods=rule.match_methods or self.match_methods,
            case_sensitive=(
                self.case_sensitive if rule.case_sensitive is None else rule.case_sensitive
            ),
            guard=rule.ordinary_word_guard or self.ordinary_word_guard,
            min_alias_chars=rule.min_alias_chars or self.min_alias_chars,
        )

    @property
    def guard(self) -> OrdinaryWordGuard:
        """The strictest guard any namespace of this model can have."""
        guards = {self.ordinary_word_guard} | {
            rule.ordinary_word_guard for rule in self.namespace_rules.values()
        }
        if "require_context" in guards:
            return "require_context"
        return "warn" if "warn" in guards else "off"

    @property
    def requires_context(self) -> bool:
        return self.guard == "require_context"


class VectorSimilarityResolverOptions(EntityLinkBaseOptions):
    resolver: Literal["vector_similarity"] = "vector_similarity"
    mention_vector_field: str = "embedding"
    alias_vector_field: str = "embedding"
    metric: SimilarityMetric = "cosine"
    # No default: matching by similarity is meaningless without an operator-chosen
    # acceptance bar, so require it explicitly rather than guessing one.
    threshold: float
    # Candidates within this margin of a namespace's top score are ambiguous
    # rather than silently resolved to the arg-max. 0.0 flags only exact ties.
    ambiguity_margin: float = 0.0
    # Guards against comparing vectors from unrelated embedding spaces: when both
    # sides carry this column (the `embed` kind emits `embedding_config_hash`), a
    # mismatch fails the run. Set to null to skip the check for vectors from a
    # source that does not record an embedding identity.
    embedding_config_hash_field: str | None = "embedding_config_hash"

    @field_validator("mention_vector_field", "alias_vector_field")
    @classmethod
    def _non_empty_vector_field(cls, value: str) -> str:
        return _require_non_empty(value)

    @field_validator("embedding_config_hash_field")
    @classmethod
    def _non_empty_optional_hash_field(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip()
        if not normalized:
            raise ValueError("must not be empty; use null to disable")
        return normalized

    _reject_coerced = field_validator(
        "threshold", "ambiguity_margin", mode="before"
    )(_reject_coerced_number)

    @field_validator("threshold")
    @classmethod
    def _finite_threshold(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("threshold must be a finite number")
        return value

    @field_validator("ambiguity_margin")
    @classmethod
    def _non_negative_margin(cls, value: float) -> float:
        if not math.isfinite(value) or value < 0:
            raise ValueError("ambiguity_margin must be a finite, non-negative number")
        return value


class FuzzyResolverOptions(EntityLinkBaseOptions):
    resolver: Literal["fuzzy"] = "fuzzy"
    alias_text_field: str = "alias"
    # `trigram_dice` (character-trigram Dice) is robust to spelling variants,
    # legal suffixes, and typos — the reason to reach past `alias_table`'s
    # exact/normalized matching. `jaccard_token` compares whitespace tokens and
    # suits reordered multi-word names. Both are in [0, 1], higher is better.
    metric: FuzzyMetric = "trigram_dice"
    # NFKC-fold, casefold, and whitespace-collapse both sides before scoring, so
    # fuzzy matching is case- and width-insensitive by default. Disable to score
    # the raw surface forms.
    normalize: StrictBool = True
    # No default: a similarity bar is meaningless without an operator-chosen
    # acceptance threshold, so require it explicitly.
    threshold: float
    # Candidates within this margin of a namespace's top score are ambiguous
    # rather than silently resolved to the arg-max. 0.0 flags only exact ties.
    ambiguity_margin: float = 0.0

    _reject_coerced = field_validator(
        "threshold", "ambiguity_margin", mode="before"
    )(_reject_coerced_number)

    @field_validator("alias_text_field")
    @classmethod
    def _non_empty_alias_field(cls, value: str) -> str:
        return _require_non_empty(value)

    @field_validator("threshold")
    @classmethod
    def _threshold_in_unit_interval(cls, value: float) -> float:
        if not math.isfinite(value) or not 0.0 < value <= 1.0:
            raise ValueError(
                "threshold must be a finite number in (0, 1]; fuzzy similarity is "
                "always in [0, 1]"
            )
        return value

    @field_validator("ambiguity_margin")
    @classmethod
    def _non_negative_margin(cls, value: float) -> float:
        if not math.isfinite(value) or value < 0:
            raise ValueError("ambiguity_margin must be a finite, non-negative number")
        return value


EntityLinkConfig = Annotated[
    AliasTableResolverOptions
    | VectorSimilarityResolverOptions
    | FuzzyResolverOptions,
    Field(discriminator="resolver"),
]

# Back-compat alias: the pre-registry public name resolves to the default
# resolver's options model.
EntityLinkOptions = AliasTableResolverOptions

_ENTITY_LINK_ADAPTER: TypeAdapter[
    AliasTableResolverOptions | VectorSimilarityResolverOptions | FuzzyResolverOptions
] = TypeAdapter(EntityLinkConfig)


def parse_entity_link_options(
    options: Mapping[str, Any],
) -> AliasTableResolverOptions | VectorSimilarityResolverOptions | FuzzyResolverOptions:
    """Validate raw options into the resolver-specific model. ``resolver`` is
    optional and defaults to ``alias_table`` (phase-1 behavior); an unknown value
    fails discriminator validation with the valid tags named."""
    if isinstance(options, Mapping) and "resolver" not in options:
        options = {**options, "resolver": "alias_table"}
    return _ENTITY_LINK_ADAPTER.validate_python(options)


def parse_vocabulary_alias_source(aliases: str) -> str | None:
    """The vocabulary name in an `aliases: vocab.<name>` reference, or `None`
    when `aliases` names an upstream model instead (issue #627). Reuses
    `values_from`'s exact syntax — the two are the same kind of reference, a
    project-declared vocabulary instead of a materialized table."""
    match = VALUES_FROM_PATTERN.match(aliases)
    return match.group(1) if match else None
