from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from ..optional_dependencies import (
    import_optional_dependency,
    optional_dependency_version,
)
from .base import BaseBackend, ExtractionResult
from .options import PdfBackendOptions
from .registry import register


class UnreadablePdfError(Exception):
    """pypdf could not parse a document.

    The message names pypdf's exception type and nothing else: pypdf's own
    messages quote the bytes it choked on (``Invalid Elementary Object``
    carries the next 64 bytes of the file), and this text is what lands in
    ``run_results.json`` and the CLI's error line (issue #968). The native
    exception stays on ``__cause__`` for ``--diagnostics-file``.
    """

    def __init__(self, native: BaseException) -> None:
        super().__init__(f"pypdf could not parse the PDF ({type(native).__name__})")


@register(options_model=PdfBackendOptions)
class PdfBackend(BaseBackend):
    """Read .pdf files via pypdf; extract text per page.

    Options:
        text_field:           Name of the text field in the row (default "text").
        include_text:         Whether to emit the full text (default True).
        include_page_count:   Emit page_count field (default True).
        include_metadata:     Emit pdf_metadata dict (title, author, etc.) (default False).
        page_separator:       Joiner between pages (default "\\n\\n").
    """

    def name(self) -> str:
        return "pdf"

    def supported_formats(self) -> list[str]:
        return [".pdf"]

    def version(self) -> str:
        return f"pypdf/{optional_dependency_version('pypdf')}"

    def parser_identity(self) -> str | None:
        return self.version()

    def extract(self, path: Path, options: dict[str, Any]) -> ExtractionResult:
        options = self.parse_options(options)
        text_field = options.get("text_field", "text")
        include_text = options.get("include_text", True)
        include_page_count = options.get("include_page_count", True)
        include_metadata = options.get("include_metadata", False)
        include_pages = options.get("include_pages", False)
        page_separator = options.get("page_separator", "\n\n")

        warnings: list[str] = []
        pypdf = _pypdf()
        try:
            reader = pypdf.PdfReader(str(path))
            page_objects = list(reader.pages)
            metadata = dict(reader.metadata or {}) if include_metadata else {}
        except OSError:
            raise
        except Exception as e:
            raise UnreadablePdfError(e) from e
        pages: list[str] = []
        for i, page in enumerate(page_objects):
            try:
                text = page.extract_text() or ""
            except Exception as e:
                # Type only, for the reason UnreadablePdfError gives.
                warnings.append(f"page {i}: extraction failed ({type(e).__name__})")
                text = ""
            pages.append(text)

        fields: dict[str, Any] = {}
        if include_text:
            full_text = page_separator.join(pages)
            fields[text_field] = full_text
            if not full_text.strip():
                warnings.append(
                    f"{path.name}: no text extracted — the PDF may be scanned "
                    "or image-only. Consider OCR (e.g. ocrmypdf) before stel run."
                )
        if include_pages:
            # Char offsets into the joined text, so downstream parsing
            # (e.g. transcript speaker turns) can attribute any match to a
            # page (#85).
            page_spans: list[dict[str, int]] = []
            offset = 0
            for i, text in enumerate(pages):
                page_spans.append(
                    {"page": i + 1, "char_start": offset, "char_end": offset + len(text)}
                )
                offset += len(text) + len(page_separator)
            fields["pages"] = page_spans
        if include_page_count:
            fields["page_count"] = len(pages)
        if include_metadata:
            fields["pdf_metadata"] = {str(k): str(v) for k, v in metadata.items()}

        return ExtractionResult(fields=fields, warnings=warnings)


def _pypdf() -> Any:
    module = import_optional_dependency(
        "pypdf", extra="pdf", feature="PDF extraction"
    )
    _silence_pypdf_logging()
    return module


def _silence_pypdf_logging() -> None:
    """Drop pypdf's log records rather than let them reach stderr (issue #968).

    pypdf logs what it repaired in a malformed file, and the message quotes the
    file: an unsupported font encoding is reported by the name the document
    gave it. Nothing in stel configures the root logger, so those records fell
    through to Python's last-resort handler and printed on the CLI's stderr.
    A ``NullHandler`` with propagation off discards them whoever else has
    configured logging; idempotent, so every call can make it.
    """
    pypdf_logger = logging.getLogger("pypdf")
    pypdf_logger.propagate = False
    if not any(isinstance(h, logging.NullHandler) for h in pypdf_logger.handlers):
        pypdf_logger.addHandler(logging.NullHandler())
