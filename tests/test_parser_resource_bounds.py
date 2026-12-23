"""A few hundred bytes of document cost a bounded amount to parse (issue #1022).

Two inputs a source document controls grew without bound. Frontmatter YAML
expanded through its aliases: nine aliases a level, eight levels deep, is a
482-byte file whose row held about 398M characters, and with merge keys
(`<<: [*a, *a]`) PyYAML copied the pairs while it built, so the load alone
took seconds per 60 bytes. And `include_structure` flattens a nested table
into every table around it, so 800 nested tables (about 30 KB) did not finish
in 25 s. Each is now refused for that document alone, fast, with a message
that names the limit and nothing from the document.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from stel.backends.html_backend import HtmlBackend, HtmlStructureLimitError
from stel.backends.markdown_backend import MarkdownBackend
from stel.execution.values import scalarize

_EXPANSION_WARNING = (
    "Frontmatter YAML aliases expand past the size limit "
    "(10 times the frontmatter, or 100,000 characters) and are dropped"
)


def _list_bomb(levels: int, leaf: str = "secretword") -> list[str]:
    lines = [f'a0: &a0 ["{leaf}"]']
    for i in range(1, levels + 1):
        lines.append(f"a{i}: &a{i} [{', '.join([f'*a{i - 1}'] * 9)}]")
    return [*lines, f"x0: *a{levels}"]


def _merge_bomb(levels: int) -> list[str]:
    lines = ["a0: &a0 {secretword: 1}"]
    for i in range(1, levels + 1):
        lines.append(f"a{i}: &a{i} {{<<: [{', '.join([f'*a{i - 1}'] * 9)}]}}")
    return lines


def _markdown(tmp_path: Path, frontmatter: list[str]) -> Path:
    path = tmp_path / "doc.md"
    path.write_text("---\n" + "\n".join(frontmatter) + "\n---\nbody\n", encoding="utf-8")
    return path


@pytest.mark.parametrize(
    "frontmatter",
    [_list_bomb(8), _merge_bomb(8)],
    ids=["aliases-expand-when-serialised", "merge-keys-expand-while-loading"],
)
def test_frontmatter_that_aliases_past_the_limit_is_dropped_fast(
    tmp_path: Path, frontmatter: list[str]
) -> None:
    """PARSE-05: before #1022 the list bomb returned at once and wrote ~398M
    characters when its row was serialised; the merge bomb took about 50 s in
    `extract` itself. The frontmatter is dropped as invalid YAML is, and the
    body is kept."""
    path = _markdown(tmp_path, frontmatter)

    start = time.perf_counter()
    result = MarkdownBackend().extract(path, {})
    serialised = {key: scalarize(value) for key, value in result.fields.items()}
    elapsed = time.perf_counter() - start

    assert result.warnings == [_EXPANSION_WARNING]
    assert serialised == {"body": "body\n"}
    assert elapsed < 1.0


def test_frontmatter_aliases_within_the_limit_are_kept(tmp_path: Path) -> None:
    """Sharing is not refused: four levels written out twice come to about
    45,000 characters, under the 100,000-character floor, and every copy is
    kept."""
    path = _markdown(tmp_path, _list_bomb(4, leaf="lol"))

    result = MarkdownBackend().extract(path, {})

    assert result.warnings == []
    assert scalarize(result.fields["x0"]).count("lol") == 9**4


def test_a_long_frontmatter_without_aliases_is_never_refused(tmp_path: Path) -> None:
    """The limit grows with the frontmatter, so a document past the floor
    without a single alias loads as before."""
    path = _markdown(tmp_path, [f"k{i}: {'v' * 100}" for i in range(2_000)])

    result = MarkdownBackend().extract(path, {})

    assert result.warnings == []
    assert len(result.fields) == 2_001


def _nested_tables(depth: int, text: str = "secretword") -> str:
    return f"<table><tr><td>{text}" * depth + "</td></tr></table>" * depth


def test_html_tables_nested_past_the_limit_fail_that_document_fast(tmp_path: Path) -> None:
    """PARSE-06: 800 nested tables did not render within 25 s before #1022.
    Sixteen levels still render; the seventeenth is refused before any table
    is rendered."""
    within = tmp_path / "within.html"
    within.write_text(_nested_tables(16), encoding="utf-8")
    bomb = tmp_path / "bomb.html"
    bomb.write_text(_nested_tables(800), encoding="utf-8")

    assert HtmlBackend().extract(within, {"include_structure": True}).fields["tables"]
    start = time.perf_counter()
    with pytest.raises(HtmlStructureLimitError) as raised:
        HtmlBackend().extract(bomb, {"include_structure": True})
    elapsed = time.perf_counter() - start

    assert str(raised.value) == "include_structure refuses tables nested more than 16 deep"
    assert elapsed < 1.0
    # Without the structure the text is one linear pass, and nothing is refused.
    assert HtmlBackend().extract(bomb, {}).fields["text"].count("secretword") == 800


def test_html_table_cell_text_past_the_limit_fails_that_document(tmp_path: Path) -> None:
    """Within the nesting limit, flattening still copies each table's text into
    every cell around it: 16 levels of 5,000 characters write about 4M
    characters of cells from 80 KB, past the 1,000,000-character floor."""
    path = tmp_path / "wide.html"
    path.write_text(_nested_tables(16, "secretword " * 455), encoding="utf-8")

    with pytest.raises(HtmlStructureLimitError) as raised:
        HtmlBackend().extract(path, {"include_structure": True})

    assert str(raised.value) == (
        "include_structure refuses more than 1,000,000 characters "
        "of table cell text for this document"
    )
