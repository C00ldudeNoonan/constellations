"""Which aliases are also ordinary words (issue #1158, ADR-0112).

`link_entities` holds such an alias back until something beside it, or another
name in its document, shows that the entity is meant. `stel plan` counts them.
Both ask here, so the count and the links agree. No polars: a plan of a
declared vocabulary reads configuration only.
"""

from __future__ import annotations

import functools
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .config.loader import (
    ConfigError,
    _reject_symlink_directory_components,
    _validate_config_file,
)
from .hashing import canonical_fingerprint
from .paths import resolve_within_project

BUNDLED_WORDS = Path(__file__).parent / "data" / "ordinary_words_en.txt"

ORDINARY_WORDS_FINGERPRINT_DOMAIN = "stel.ordinary-words"

FlagReason = Literal["ordinary_word", "short_alias"]


def normalize_alias_text(value: str) -> str:
    """The alias resolver's ``normalized`` match key: NFKC fold, casefold, and
    whitespace collapse. Deliberately conservative — spelling variants and
    legal-suffix conventions belong in the operator-owned alias table."""
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def fold_alias_text(value: str) -> str:
    """`normalize_alias_text` with case kept, for `case_sensitive: true`."""
    return " ".join(unicodedata.normalize("NFKC", value).split())


@dataclass(frozen=True)
class OrdinaryWords:
    words: frozenset[str]

    def flag(self, alias: str, min_alias_chars: int | None) -> FlagReason | None:
        """Why `alias` needs context, or None. The whole alias is compared, so
        `Now Foods` is not flagged for containing `now`."""
        key = normalize_alias_text(alias)
        if key in self.words:
            return "ordinary_word"
        if min_alias_chars is not None and len(key) < min_alias_chars:
            return "short_alias"
        return None

    def flagged(self, aliases: Iterable[str], min_alias_chars: int | None) -> list[str]:
        return sorted(
            alias for alias in set(aliases) if self.flag(alias, min_alias_chars) is not None
        )

    def fingerprint(self) -> str:
        """Identity of the entries, so an edited comment or a different line
        ending does not re-link anything."""
        return canonical_fingerprint(
            sorted(self.words), domain=ORDINARY_WORDS_FINGERPRINT_DOMAIN
        )


def load_ordinary_words(configured: str | None, project_dir: Path) -> OrdinaryWords:
    """The project's list when `ordinary_words:` names one, else the bundled one."""
    if configured is None:
        return _bundled()
    surface = "`ordinary_words` file"
    path = resolve_within_project(configured, project_dir, surface=surface)
    _reject_symlink_directory_components(
        project_dir / configured, project_dir, description=surface
    )
    _validate_config_file(
        project_dir / configured, allowed_root=project_dir, description=surface
    )
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raise ConfigError(f"{surface} '{configured}' is not UTF-8 text") from None
    words = _parse(text)
    if not words.words:
        raise ConfigError(f"{surface} '{configured}' has no entries")
    return words


@functools.cache
def _bundled() -> OrdinaryWords:
    return _parse(BUNDLED_WORDS.read_text(encoding="utf-8"))


def _parse(text: str) -> OrdinaryWords:
    # A BOM is what Windows editors add, and it would hide the first entry.
    lines = (line.strip() for line in text.removeprefix("\ufeff").splitlines())
    return OrdinaryWords(
        frozenset(
            normalize_alias_text(line) for line in lines if line and not line.startswith("#")
        )
    )
