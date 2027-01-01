"""`ordinary_word_guard: require_context` for the alias-table resolver (issue #1158).

An alias that is also an ordinary word links only with evidence that the
mention is the name. Two kinds count, and nothing else does:

- a marker the project declared beside this mention: a prefix such as `$` or
  `NYSE:`, or parentheses directly after another detected name;
- another mention in the same document that resolves to the same entity through
  an alias that is not itself flagged.

A flagged mention never supports another one, even when a marker let it link.
`LOW` twice in a heading is the word twice, and `$LOW` in one sentence does not
make `new low` in the next one a ticker.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import polars as pl

from ...entity_link_options import AliasTableResolverOptions, ContextMarkers
from ...ordinary_words import FlagReason, OrdinaryWords
from ..linking import NamespaceResolution

log = logging.getLogger(__name__)

# Bumped when the same aliases, words and text would link differently.
ORDINARY_WORD_GUARD_VERSION = "1"

_Entity = tuple[str, str, str]
Resolutions = dict[str, NamespaceResolution]


@dataclass(frozen=True)
class GuardedMention:
    mention_id: str
    document_id: str
    text: str | None
    start: Any
    end: Any


@dataclass(frozen=True)
class _Reading:
    """One mention, resolved. `core` is its text less any declared marker."""

    mention: GuardedMention
    resolutions: Resolutions
    #: Namespaces that matched only once a marker was taken off the text.
    unmarked: Resolutions
    prefixed: bool
    core: str


class OrdinaryWordGuardPass:
    def __init__(
        self,
        options: AliasTableResolverOptions,
        words: OrdinaryWords,
        *,
        resolve: Callable[[Any], Resolutions],
        mentions: Sequence[GuardedMention],
        documents: pl.DataFrame | None,
    ) -> None:
        self._options = options
        self._words = words
        self._resolve = resolve
        self._markers = options.context_markers
        self._readings = {m.mention_id: self._read(m) for m in mentions}
        self._supported = self._supported_entities()
        self._texts = self._document_texts(documents, mentions)
        self._names_ending_at = self._name_ends(mentions) if self._texts else {}
        self._report_offsets()

    def outcome(self, mention_id: str) -> tuple[Resolutions, dict[str, FlagReason]]:
        """The mention's resolutions, and why each held-back namespace is held."""
        reading = self._readings[mention_id]
        resolutions = {**reading.unmarked, **reading.resolutions}
        held: dict[str, FlagReason] = {}
        for namespace, resolution in resolutions.items():
            reason = self._flag(reading, namespace)
            if reason is None:
                continue
            by_name = any(
                (reading.mention.document_id, namespace, candidate.canonical_id)
                in self._supported
                for candidate in resolution.candidates
            )
            if not by_name and not self._has_marker(reading, namespace):
                held[namespace] = reason
        return resolutions, held

    def _read(self, mention: GuardedMention) -> _Reading:
        resolutions = self._resolve(mention.text)
        core, prefixed = _without_markers(mention.text or "", self._markers)
        unmarked: Resolutions = {}
        if core != mention.text:
            unmarked = {
                namespace: resolution
                for namespace, resolution in self._resolve(core).items()
                if namespace not in resolutions
                and self._options.rule_for(namespace).guard == "require_context"
            }
        return _Reading(mention, resolutions, unmarked, prefixed, core)

    def _flag(self, reading: _Reading, namespace: str) -> FlagReason | None:
        rule = self._options.rule_for(namespace)
        if rule.guard != "require_context":
            return None
        matched = reading.core if namespace in reading.unmarked else reading.mention.text
        return self._words.flag(matched or "", rule.min_alias_chars)

    def _supported_entities(self) -> set[_Entity]:
        """(document, namespace, canonical ID) named by an alias that is not
        flagged and has one meaning."""
        return {
            (reading.mention.document_id, namespace, resolution.candidates[0].canonical_id)
            for reading in self._readings.values()
            for namespace, resolution in {**reading.unmarked, **reading.resolutions}.items()
            if resolution.status == "matched" and self._flag(reading, namespace) is None
        }

    def _has_marker(self, reading: _Reading, namespace: str) -> bool:
        markers = self._markers
        if markers is None:
            return False
        if namespace in reading.unmarked and reading.prefixed:
            return True
        around = self._around(reading)
        if around is None:
            return False
        text, start, end = around
        if _prefixed(text, start, markers.prefixes):
            return True
        return markers.parentheses and self._follows_a_name(
            reading, namespace, text=text, start=start, end=end
        )

    def _follows_a_name(
        self, reading: _Reading, namespace: str, *, text: str, start: int, end: int
    ) -> bool:
        opening = _skip_spaces_back(text, start) - 1
        closing = _skip_spaces(text, end)
        if opening < 0 or text[opening] != "(" or text[closing : closing + 1] != ")":
            return False
        name_end = _skip_spaces_back(text, opening)
        limit = self._options.rule_for(namespace).min_alias_chars
        return any(
            self._words.flag(name, limit) is None
            for name in self._names_ending_at.get((reading.mention.document_id, name_end), ())
        )

    def _around(self, reading: _Reading) -> tuple[str, int, int] | None:
        """The document's text and where the name itself starts and ends in it.

        None when the offsets do not land on the mention: evidence read from
        the wrong place would be worse than none."""
        mention = reading.mention
        text = self._texts.get(mention.document_id)
        if text is None or not _located(mention, text) or not mention.text:
            return None
        start = mention.start + mention.text.index(reading.core)
        return text, start, start + len(reading.core)

    def _document_texts(
        self, documents: pl.DataFrame | None, mentions: Sequence[GuardedMention]
    ) -> dict[str, str]:
        if documents is None or self._markers is None:
            return {}
        fields = (self._markers.documents_id_field, self._markers.documents_text_field)
        missing = sorted(set(fields) - set(documents.columns))
        if missing:
            raise ValueError(
                f"Documents model '{self._markers.documents}' is missing configured "
                f"columns {missing}; got: {sorted(documents.columns)}"
            )
        wanted = {mention.document_id for mention in mentions}
        texts: dict[str, str] = {}
        for document_id, text in documents.select(fields).iter_rows():
            key = str(document_id)
            if key not in wanted or text is None:
                continue
            if not isinstance(text, str):
                raise ValueError(
                    f"Documents model '{self._markers.documents}' column "
                    f"'{fields[1]}' must contain strings or nulls"
                )
            if key in texts:
                raise ValueError(
                    f"Documents model '{self._markers.documents}' has more than one "
                    f"row for a '{fields[0]}'; a mention's offsets need one text"
                )
            texts[key] = text
        return texts

    def _name_ends(
        self, mentions: Sequence[GuardedMention]
    ) -> dict[tuple[str, int], list[str]]:
        names: dict[tuple[str, int], list[str]] = {}
        for mention in mentions:
            text = self._texts.get(mention.document_id)
            if text is not None and mention.text and _located(mention, text):
                names.setdefault((mention.document_id, mention.end), []).append(mention.text)
        return names

    def _report_offsets(self) -> None:
        """Offsets into another text would hold every mention back with no sign
        of why, so say how many did not land."""
        checked = [
            (reading.mention, text)
            for reading in self._readings.values()
            if (text := self._texts.get(reading.mention.document_id)) is not None
        ]
        astray = sum(not _located(mention, text) for mention, text in checked)
        if astray and self._markers is not None:
            log.warning(
                "%d of %d mentions are not at their offsets in '%s', so no marker "
                "around them can be read. Check that the mentions were detected in "
                "that text.",
                astray,
                len(checked),
                self._markers.documents,
            )


def _without_markers(text: str, markers: ContextMarkers | None) -> tuple[str, bool]:
    """`text` less the markers a detector left inside it, and whether one of
    them was a declared prefix: `$LOW`, `(LOW)` and `(NYSE: LOW)` all give `LOW`."""
    if markers is None:
        return text, False
    inner = text.strip()
    parenthesized = inner.startswith("(") and inner.endswith(")")
    if parenthesized:
        inner = inner[1:-1].strip()
    # Longest first, so `NYSE: ` is taken off before `NYSE:` leaves a space.
    for prefix in sorted(markers.prefixes, key=len, reverse=True):
        core = inner.removeprefix(prefix)
        if core != inner and core.strip():
            return core, True
    if parenthesized and markers.parentheses and inner:
        return inner, False
    return text, False


def _prefixed(text: str, start: int, prefixes: Sequence[str]) -> bool:
    for prefix in prefixes:
        at = start - len(prefix)
        if at < 0 or not text.startswith(prefix, at):
            continue
        # `ANYSE:LOW` does not carry the prefix `NYSE:`.
        if not (prefix[0].isalnum() and at > 0 and text[at - 1].isalnum()):
            return True
    return False


def _located(mention: GuardedMention, text: str) -> bool:
    start, end = mention.start, mention.end
    return (
        type(start) is int
        and type(end) is int
        and 0 <= start < end
        and text[start:end] == mention.text
    )


def _skip_spaces(text: str, position: int) -> int:
    while text[position : position + 1] in (" ", "\u00a0"):
        position += 1
    return position


def _skip_spaces_back(text: str, position: int) -> int:
    while position > 0 and text[position - 1] in (" ", "\u00a0"):
        position -= 1
    return position
