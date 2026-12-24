"""The redaction every share goes through, on both sides (issue #1064, ADR-0083).

The baseline always runs. A policy's `redact` adds entity types to it and can
remove none. If any of it cannot run, the share is refused.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass

from ..text.pii import PIIError, redact_pii, supported_entity_types

# Contact details and account, government and device numbers. Names, places,
# dates and links are left to a policy's `redact`: they are most of what an
# ordinary note says. Passwords and API keys are not detected at all.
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
