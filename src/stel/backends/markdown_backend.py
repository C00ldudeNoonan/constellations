from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from .base import BaseBackend, ExtractionResult
from .options import MarkdownBackendOptions
from .registry import register


class _FrontmatterLoader(yaml.SafeLoader):
    """`yaml.SafeLoader`, with every date and timestamp as ISO 8601 text.

    A column's type is inferred from the documents built together, so one
    typed `date` beside another document's text, quoted date or timestamp
    failed the whole run, and a date mapping key could not be serialised
    (issue #997). Converting as YAML is constructed reaches values and keys at
    any depth, and keeps aliases shared.
    """


def _timestamp_text(loader: _FrontmatterLoader, node: yaml.ScalarNode) -> str:
    return loader.construct_yaml_timestamp(node).isoformat()


_FrontmatterLoader.add_constructor("tag:yaml.org,2002:timestamp", _timestamp_text)


@register(options_model=MarkdownBackendOptions)
class MarkdownBackend(BaseBackend):
    """Reads `.md` files. YAML frontmatter (between `---` fences) becomes fields;
    the rest is the body. An unquoted YAML date or timestamp becomes ISO 8601
    text. Options:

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
        # Checked after the projection, so a cycle under a key the model does
        # not keep leaves the row it published before unchanged (issue #970).
        if _contains_itself(fields):
            warnings.append(
                "Frontmatter YAML is cyclic: an alias refers to a value that contains it"
            )
            fields = dict.fromkeys(wanted) if wanted else {}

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
            fm = yaml.load("\n".join(lines[1:end_idx]), Loader=_FrontmatterLoader) or {}
        except yaml.YAMLError as e:
            warnings.append(f"Invalid frontmatter YAML: {e}")
            return {}, "\n".join(lines[end_idx + 1 :]).lstrip("\n")

        if not isinstance(fm, dict):
            warnings.append("Frontmatter must parse as a YAML mapping")
            fm = {}

        body = "\n".join(lines[end_idx + 1 :]).lstrip("\n")
        return fm, body


def _contains_itself(value: Any) -> bool:
    """Whether a loaded YAML value reaches itself through its own containers.

    YAML anchors let a list or mapping hold an alias to itself (`tags: &t [*t]`),
    and PyYAML builds that as a genuinely cyclic Python object. Nothing
    downstream can serialise one -- `json.dumps` raised `Circular reference
    detected` while the run built its rows, outside the per-document error
    boundary, and failed every model in the run (issue #970) -- so it is
    refused here, where it is still one document's problem.

    A depth-first walk that marks a container finished once every child has
    been walked, so a value shared through many aliases (a DAG, not a cycle)
    is visited once rather than once per path to it.
    """
    on_path: set[int] = set()
    finished: set[int] = set()
    # (container, iterator over its children); a container is on the path
    # from the moment it is pushed until its iterator is exhausted.
    stack: list[tuple[Any, Any]] = []

    def children(container: Any) -> Any:
        return iter(container.values() if isinstance(container, dict) else container)

    if not isinstance(value, dict | list):
        return False
    on_path.add(id(value))
    stack.append((value, children(value)))
    while stack:
        container, pending = stack[-1]
        child = next(pending, _DONE)
        if child is _DONE:
            stack.pop()
            on_path.discard(id(container))
            finished.add(id(container))
            continue
        if not isinstance(child, dict | list) or id(child) in finished:
            continue
        if id(child) in on_path:
            return True
        on_path.add(id(child))
        stack.append((child, children(child)))
    return False


_DONE = object()
