"""Project-level vocabulary-alias-source checks (issue #627).

An `alias_table` resolver's `aliases: vocab.<name>` names a project-declared
vocabulary, not an upstream model — nothing in the generic transform-options
validation (`validate_options`, project-agnostic by contract) can check that
the name is actually declared under `vocabularies:`. This does, at compile
time, before source discovery or any provider call.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config.loader import ConfigError
from .config.model import ModelConfig
from .config.project import ProjectConfig
from .entity_link_options import (
    AliasTableResolverOptions,
    OrdinaryWordGuard,
    parse_entity_link_options,
    parse_vocabulary_alias_source,
)
from .ordinary_words import load_ordinary_words
from .paths import resolve_module_file

LINK_TRANSFORM_MODULE = "stel.text.transforms.link_entities"


class LinkContractError(ValueError):
    def __init__(
        self, message: str, *, model_name: str, path: tuple[str | int, ...] = ()
    ) -> None:
        super().__init__(message)
        self.model_name = model_name
        self.path = path


def validate_link_project_contracts(
    models: list[ModelConfig], project: ProjectConfig, project_dir: Path
) -> None:
    # A project file at the same dotted path wins over the built-in module
    # (`_load_transform_module`), so its own `validate_options` owns the options
    # shape and the built-in parser must not be applied to them.
    if resolve_module_file(LINK_TRANSFORM_MODULE, project_dir).exists():
        return
    for model in models:
        if model.transform is None or not _is_link_model(model):
            continue
        # Not a second validation pass: `validate_project_contract` has already
        # run `validate_options` -> `parse_entity_link_options` on this exact
        # `model.transform.options` for every model, earlier in the same
        # preflight, and raised on any that didn't parse. Reaching here with
        # options that fail to parse again would mean the two calls disagree,
        # a bug in this check rather than malformed project input, so it is
        # left to raise, not swallowed (the #642 review finding, same pattern).
        options = parse_entity_link_options(model.transform.options)
        if not isinstance(options, AliasTableResolverOptions):
            continue
        if options.guard != "off":
            try:
                load_ordinary_words(options.ordinary_words, project_dir)
            except ConfigError as error:
                raise LinkContractError(
                    f"Model '{model.name}': {error}",
                    model_name=model.name,
                    path=("transform", "options", "ordinary_words"),
                ) from error
        vocab_name = parse_vocabulary_alias_source(options.aliases)
        if vocab_name is None:
            continue
        if vocab_name not in project.vocabularies:
            raise LinkContractError(
                f"Model '{model.name}' declares `aliases: vocab.{vocab_name}`, "
                "which is not declared under `vocabularies:`. Available: "
                f"{sorted(project.vocabularies) or '(none declared)'}",
                model_name=model.name,
                path=("transform", "options", "aliases"),
            )
        # A vocabulary is one namespace, its own name, so a rule for any other
        # can never apply. An alias table's namespaces are rows, unknown here.
        unused = sorted(set(options.namespace_rules) - {vocab_name})
        if unused:
            raise LinkContractError(
                f"Model '{model.name}' has namespace_rules for {unused}, but every "
                f"alias from `vocab.{vocab_name}` is in the namespace '{vocab_name}'",
                model_name=model.name,
                path=("transform", "options", "namespace_rules"),
            )


# Aliases the terminal line names; the JSON has all of them.
_NAMED_ALIASES = 10


@dataclass(frozen=True)
class AliasGuardCount:
    """What one linking model's ordinary-word guard flags, as a plan can know it."""

    #: The model's `aliases:` value: `vocab.<name>` or a model name.
    vocabulary: str
    guard: OrdinaryWordGuard
    #: None when the aliases are rows of a model, which a plan does not read.
    aliases: int | None
    flagged: tuple[str, ...] | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "vocabulary": self.vocabulary,
            "guard": self.guard,
            "aliases": self.aliases,
            "flagged": None if self.flagged is None else len(self.flagged),
            "flagged_aliases": None if self.flagged is None else list(self.flagged),
        }

    def describe(self) -> str:
        label = f"ordinary-word guard ({self.guard})"
        if self.flagged is None:
            return (
                f"{label}: aliases in {self.vocabulary} not counted, because they are "
                "rows of a model and a plan reads no model table"
            )
        named = ", ".join(self.flagged[:_NAMED_ALIASES])
        more = len(self.flagged) - _NAMED_ALIASES
        return (
            f"{label}: {len(self.flagged)} of {self.aliases} aliases in "
            f"{self.vocabulary} flagged"
            + (f": {named}" if named else "")
            + (f" and {more} more" if more > 0 else "")
        )


def _is_link_model(model: ModelConfig) -> bool:
    return (
        model.transform is not None
        and model.transform.type == "python"
        and model.transform.module == LINK_TRANSFORM_MODULE
    )


def count_guarded_aliases(
    model: ModelConfig, project: ProjectConfig, project_dir: Path
) -> AliasGuardCount | None:
    """The guard's count for `model`, or None when it declares no guard.

    Reads the project's vocabularies and the word list, never the warehouse:
    `stel plan` has already resolved a vocabulary that comes from a relation."""
    if (
        model.transform is None
        or not _is_link_model(model)
        or resolve_module_file(LINK_TRANSFORM_MODULE, project_dir).exists()
    ):
        return None
    options = parse_entity_link_options(model.transform.options)
    if not isinstance(options, AliasTableResolverOptions):
        return None
    vocab_name = parse_vocabulary_alias_source(options.aliases)
    if vocab_name is None:
        if options.guard == "off":
            return None
        return AliasGuardCount(options.aliases, options.guard, aliases=None, flagged=None)
    rule = options.rule_for(vocab_name)
    if rule.guard == "off":
        return None
    aliases = {
        alias
        for term in project.vocabularies[vocab_name].terms
        for alias in (term.label, *term.aliases)
    }
    words = load_ordinary_words(options.ordinary_words, project_dir)
    return AliasGuardCount(
        options.aliases,
        rule.guard,
        aliases=len(aliases),
        flagged=tuple(words.flagged(aliases, rule.min_alias_chars)),
    )
