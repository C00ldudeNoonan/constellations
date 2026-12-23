from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from .base import BaseBackend, ExtractionResult
from .options import MarkdownBackendOptions
from .registry import register


@register(options_model=MarkdownBackendOptions)
class MarkdownBackend(BaseBackend):
    """Reads `.md` files. YAML frontmatter (between `---` fences) becomes fields;
    the rest is the body. Options:

        frontmatter_fields: [a, b, ...]   # optional projection
        include_body: bool (default true)
        compute_word_count: bool (default false)

    With no frontmatter projection, backend-owned `body` and `word_count`
    fields overwrite same-named dynamic frontmatter keys.
    """

    def name(self) -> str:
        return "markdown"

    def supported_formats(self) -> list[str]:
        return [".md", ".markdown"]

    def extract(self, path: Path, options: dict[str, Any]) -> ExtractionResult:
        options = self.parse_options(options)
        content = path.read_text(encoding="utf-8")
        warnings: list[str] = []
        frontmatter, body = self._split_frontmatter(content, warnings)

        fields: dict[str, Any] = {}
        wanted = options.get("frontmatter_fields")
        if wanted:
            for key in wanted:
                if key not in frontmatter:
                    warnings.append(f"Frontmatter key '{key}' missing in {path.name}")
                fields[key] = frontmatter.get(key)
        else:
            fields.update(frontmatter)

        # Dynamic frontmatter is unknowable during compile. Derived fields
        # intentionally win so their documented meaning remains deterministic.
        if options.get("include_body", True):
            fields["body"] = body
        if options.get("compute_word_count", False):
            fields["word_count"] = len(body.split())

        return ExtractionResult(fields=fields, warnings=warnings)

    @staticmethod
    def _split_frontmatter(
        content: str, warnings: list[str]
    ) -> tuple[dict[str, Any], str]:
        lines = content.split("\n")
        if not lines or lines[0].strip() != "---":
            return {}, content

        end_idx: int | None = None
        for i in range(1, len(lines)):
            if lines[i].strip() == "---":
                end_idx = i
                break
        if end_idx is None:
            warnings.append("Frontmatter fence opened but not closed")
            return {}, content

        try:
            fm = yaml.safe_load("\n".join(lines[1:end_idx])) or {}
        except Exception as e:
            # Not only `YAMLError`: a tagged scalar PyYAML cannot build
            # (`!!int`, `!!float`, `!!bool` over text) raises the builtin's
            # own error, whose message quotes the value (issue #968).
            warnings.append(_frontmatter_error(e))
            return {}, "\n".join(lines[end_idx + 1 :]).lstrip("\n")

        if not isinstance(fm, dict):
            warnings.append("Frontmatter must parse as a YAML mapping")
            fm = {}

        body = "\n".join(lines[end_idx + 1 :]).lstrip("\n")
        return fm, body


def _frontmatter_error(error: Exception) -> str:
    """Name a frontmatter parse failure by type and position, never by content.

    PyYAML's message prints the offending line with a caret under it, and its
    ``problem`` text quotes tokens from the document (an undefined alias, an
    unknown tag) -- and warnings reach ``run_results.json`` and the CLI
    (issue #968). The position is enough to find the line in the file.
    """
    kind = type(error).__name__
    mark = getattr(error, "problem_mark", None)
    if mark is None:
        return f"Invalid frontmatter YAML ({kind})"
    # The mark counts from the first line inside the fence; the file's line 1
    # is the opening `---`.
    return f"Invalid frontmatter YAML ({kind}) at line {mark.line + 2}, column {mark.column + 1}"
