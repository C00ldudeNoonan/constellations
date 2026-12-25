"""The redaction every share goes through, on both sides (issue #1064, ADR-0083).

The baseline always runs. A policy's `redact` adds entity types to it and can
remove none. If any of it cannot run, the share is refused.
"""
from __future__ import annotations

import functools
from collections import Counter
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..text.pii import PIIError, redact_pii, supported_entity_types

if TYPE_CHECKING:
    from tldextract import TLDExtract

# Contact details and account, government and device numbers. Names, places,
# dates and links are left to a policy's `redact`: they are most of what an
# ordinary note says. Passwords and API keys are `credentials.py`'s.
BASELINE_ENTITIES = (
    "CREDIT_CARD",
    "CRYPTO",
    "EMAIL_ADDRESS",
    "IBAN_CODE",
    "IP_ADDRESS",
    "MEDICAL_LICENSE",
    "PHONE_NUMBER",
    "US_BANK_NUMBER",
    "US_DRIVER_LICENSE",
    "US_ITIN",
    "US_PASSPORT",
    "US_SSN",
)

# The built-in `redact_pii` transform's defaults.
SPACY_MODEL = "en_core_web_sm"
_SCORE_THRESHOLD = 0.4


class ShareRedactionError(Exception):
    """Redaction could not run in full. The message never quotes the text."""


@dataclass(frozen=True)
class RedactedText:
    title: str
    body: str
    # How many spans of each entity type were replaced.
    replaced: Mapping[str, int]


def redact_share(title: str, body: str, *, extra: tuple[str, ...]) -> RedactedText:
    """Replace each detected span with its type, such as `[EMAIL_ADDRESS]`."""
    entities = sorted({*BASELINE_ENTITIES, *extra})
    try:
        # Presidio logs an entity type it has no recognizer for and carries on
        # with the rest, so a misspelled one would redact nothing, silently.
        unknown = sorted(set(entities) - supported_entity_types(SPACY_MODEL))
        if unknown:
            raise ShareRedactionError(
                f"redaction has no recognizer for {', '.join(unknown)}; a policy's "
                "`redact` may name an entity type that does not exist"
            )
        with _bundled_suffix_list():
            redacted_title, in_title = redact_pii(
                title, entities=entities, score_threshold=_SCORE_THRESHOLD, spacy_model=SPACY_MODEL
            )
            redacted_body, in_body = redact_pii(
                body, entities=entities, score_threshold=_SCORE_THRESHOLD, spacy_model=SPACY_MODEL
            )
    except ShareRedactionError:
        raise
    except PIIError as error:
        # stel's own message: which extra or model to install.
        raise ShareRedactionError(f"redaction cannot run: {error}") from None
    except Exception as error:
        # Presidio's and spaCy's own text can quote the note.
        raise ShareRedactionError(f"redaction failed ({type(error).__name__})") from None
    return RedactedText(
        title=redacted_title,
        body=redacted_body,
        replaced=dict(sorted(Counter(found.type for found in (*in_title, *in_body)).items())),
    )


@contextmanager
def _bundled_suffix_list() -> Iterator[None]:
    """Check email domains against the list tldextract ships, and never fetch one.

    Presidio's email recognizer calls `tldextract.extract`, which downloads the
    public suffix list on first use. A share makes no request of its own, and a
    list that changed during the hold would redact the note differently.
    """
    # Lazy, like Presidio itself: both come with the `pii` extra.
    from tldextract import tldextract as module

    shared = module.TLD_EXTRACTOR
    module.TLD_EXTRACTOR = _offline_extractor()
    try:
        yield
    finally:
        module.TLD_EXTRACTOR = shared


@functools.lru_cache(maxsize=1)
def _offline_extractor() -> TLDExtract:
    from tldextract import TLDExtract

    return TLDExtract(cache_dir=None, suffix_list_urls=())
