"""The result type of the explicit model preflight, `stel compile --check-models`.

A transform module may expose `check_models(options) -> list[ModelCheck]`,
naming every model its options will load and whether that model is ready
(issue #1030, ALE-801). Plain `stel compile` never calls it: a check may import
an optional extra, and compile stays free of them. The type lives here, apart
from the transform runner, so a check can return it without importing the
execution layer.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

ModelCheckStatus = Literal["ready", "problem", "unchecked"]


@dataclass(frozen=True)
class ModelCheck:
    """One model a transform will load.

    `subject` names it for a person (`route 'de': spacy model 'de_core_news_sm'
    (de)`); `detail` is the fix for a `problem`, or why an `unchecked` model
    could not be checked ahead of loading it."""

    subject: str
    status: ModelCheckStatus
    detail: str
