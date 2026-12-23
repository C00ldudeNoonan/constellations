"""What stel knows about an installed spaCy model without loading it.

PII redaction (issue #1004), the NLP loader and the model preflight (issue
#1030, ALE-801) all ask the same two questions -- is this model installed, and
what do we tell the user when it is not -- so the answer and its wording live
here once. Nothing here installs a model: stel prints the command and the user
runs it.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any


def spacy_download_command(model: str) -> str:
    return f"python -m spacy download {model}"


def missing_spacy_model_message(model: str) -> str:
    """The error a user sees for an absent model, with the command that fixes it."""
    return f"spaCy model '{model}' is not installed. Run: {spacy_download_command(model)}"


def spacy_model_available(spacy_util: Any, model: str) -> bool:
    """Whether `spacy.load(model)` would find the model without downloading it.

    The condition mirrors Presidio's own: an installed package, or a model
    directory. `spacy_util` is the already-imported `spacy.util`, so a caller
    reports a missing extra in its own terms before asking."""
    return bool(spacy_util.is_package(model)) or Path(model).exists()


def spacy_model_language(model: str) -> str | None:
    """The `lang` an installed model's `meta.json` declares, read without
    importing or loading the model; `None` when there is no readable meta.

    A packaged model keeps `meta.json` beside its `__init__.py`, which
    `find_spec` locates without executing; a model directory keeps it at its
    root. spaCy itself cannot load a model whose meta is missing."""
    meta_path = _meta_path(model)
    if meta_path is None or not meta_path.is_file():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(meta, dict):
        return None
    language = meta.get("lang")
    return language if isinstance(language, str) and language else None


def _meta_path(model: str) -> Path | None:
    directory = Path(model)
    if directory.is_dir():
        return directory / "meta.json"
    if not model.isidentifier():
        return None
    spec = importlib.util.find_spec(model)
    if spec is None or not spec.submodule_search_locations:
        return None
    return Path(next(iter(spec.submodule_search_locations))) / "meta.json"
