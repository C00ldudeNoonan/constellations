"""A document that makes its parser fail never reaches artifacts or the CLI (issue #968).

AGENTS.md: raw documents and sensitive exception text must not enter logs or
artifacts. Parser exceptions are the easy way in, because third-party parsers
quote the input they choke on: pypdf's ``Invalid Elementary Object`` error
carries the next 64 bytes of the file, PyYAML's marked errors print the
offending frontmatter line, and pypdf logs unsupported font encodings by the
name the document gave them. Each case below plants a canary in a document
shaped to trip one of those, runs the project through the CLI, and checks the
canary appears in neither ``run_results.json`` nor anything the CLI printed.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from click.testing import CliRunner

from stel.cli import cli

# Runs a whole project, so it belongs to the `e2e` tier (issue #518).
pytestmark = pytest.mark.e2e

CANARY = "CANARYc4f1e9"


def _pdf(objects: list[bytes]) -> bytes:
    """A well-formed PDF file around the given object bodies."""
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref}\n%%EOF\n"
    ).encode()
    return bytes(out)


def _pdf_with_unreadable_object() -> bytes:
    """pypdf raises ``Invalid Elementary Object`` quoting the bytes after it."""
    return (
        b"%PDF-1.4\n1 0 obj\n" + CANARY.encode() + b"$$$ junk\nendobj\n"
        b"xref\n0 2\n0000000000 65535 f \n0000000009 00000 n \n"
        b"trailer\n<< /Size 2 /Root 1 0 R >>\nstartxref\n0\n%%EOF\n"
    )


def _pdf_with_unknown_font_encoding() -> bytes:
    """pypdf logs a warning naming the encoding the font declares."""
    content = b"BT /F1 12 Tf 72 712 Td (hello) Tj ET"
    return _pdf(
        [
            b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
            b"/Resources << /Font << /F1 << /Type /Font /Subtype /Type1 "
            b"/BaseFont /Helvetica /Encoding /" + CANARY.encode() + b" >> >> >> >>",
            b"<< /Length " + str(len(content)).encode() + b" >>\nstream\n"
            + content
            + b"\nendstream",
        ]
    )


# (case id, extraction backend, file suffix, document bytes, what run_results
# must still say). The last is what keeps the fix honest: a run that reported
# nothing would pass the canary checks too.
CASES = [
    (
        "pdf-unreadable-object",
        "pdf",
        ".pdf",
        _pdf_with_unreadable_object(),
        "UnreadablePdfError: pypdf could not parse the PDF (PdfReadError)",
    ),
    ("pdf-unknown-font-encoding", "pdf", ".pdf", _pdf_with_unknown_font_encoding(), None),
    (
        "markdown-invalid-frontmatter",
        "markdown",
        ".md",
        f"---\ntitle: {CANARY}: [unclosed\n---\nbody\n".encode(),
        "Invalid frontmatter YAML (ScannerError) at line 2, column 20",
    ),
    (
        "markdown-undefined-alias",
        "markdown",
        ".md",
        f"---\ntitle: *{CANARY}\n---\nbody\n".encode(),
        "Invalid frontmatter YAML (ComposerError) at line 2, column 8",
    ),
    # A tagged scalar PyYAML cannot build raises a builtin error, not a
    # `YAMLError`, and the builtin's message quotes the value (issue #968).
    (
        "markdown-int-tag",
        "markdown",
        ".md",
        f"---\ntitle: !!int {CANARY}\n---\nbody\n".encode(),
        "Invalid frontmatter YAML (ValueError)",
    ),
    (
        "markdown-float-tag",
        "markdown",
        ".md",
        f"---\ntitle: !!float {CANARY}\n---\nbody\n".encode(),
        "Invalid frontmatter YAML (ValueError)",
    ),
    (
        "markdown-bool-tag",
        "markdown",
        ".md",
        f"---\ntitle: !!bool {CANARY}\n---\nbody\n".encode(),
        "Invalid frontmatter YAML (KeyError)",
    ),
    (
        "json-invalid",
        "json",
        ".json",
        f'{{"a": "{CANARY}", {CANARY}}}'.encode(),
        "JSONDecodeError",
    ),
    (
        "html-invalid-utf8",
        "html",
        ".html",
        CANARY.encode() + b"\xff\xfe",
        "UnicodeDecodeError",
    ),
    (
        "email-invalid-date",
        "email",
        ".eml",
        f"Date: {CANARY}\nSubject: x\n\nbody".encode(),
        None,
    ),
]


def _project(tmp_path: Path, example_project_dir: Path, backend: str, suffix: str,
             document: bytes) -> Path:
    project = tmp_path / "project"
    shutil.copytree(
        example_project_dir,
        project,
        ignore=shutil.ignore_patterns("data", "target", "__pycache__"),
    )
    docs = project / "data" / "docs"
    docs.mkdir(parents=True)
    (docs / f"doc{suffix}").write_bytes(document)
    (project / "sources" / "docs.yml").write_text(
        "version: 2\n"
        "sources:\n"
        "  - name: docs\n"
        '    path: "./data/docs/"\n'
        f'    file_pattern: "*{suffix}"\n',
        encoding="utf-8",
    )
    (project / "models" / "raw_docs.yml").write_text(
        "version: 2\n"
        "models:\n"
        "  - name: raw_docs\n"
        "    source: ref('docs')\n"
        "    extraction:\n"
        f"      backend: {backend}\n"
        "    materialization: full\n",
        encoding="utf-8",
    )
    return project


@pytest.mark.parametrize(
    ("backend", "suffix", "document", "reported"),
    [case[1:] for case in CASES],
    ids=[case[0] for case in CASES],
)
def test_a_failing_parse_does_not_quote_the_document(
    tmp_path: Path,
    example_project_dir: Path,
    caplog: pytest.LogCaptureFixture,
    backend: str,
    suffix: str,
    document: bytes,
    reported: str | None,
) -> None:
    project = _project(tmp_path, example_project_dir, backend, suffix, document)

    result = CliRunner().invoke(
        cli, ["--project-dir", str(project), "run", "--select", "raw_docs"]
    )

    run_results = (project / "target" / "run_results.json").read_text(encoding="utf-8")
    # Case-folded: PyYAML lowercases a `!!float` or `!!bool` value before the
    # builtin quotes it.
    assert CANARY.lower() not in run_results.lower()
    assert CANARY.lower() not in result.output.lower()
    assert CANARY.lower() not in result.stderr.lower()
    # In a real process a record that no handler takes falls to Python's
    # last-resort handler, i.e. the CLI's stderr; under pytest the capture
    # handler on the root logger takes it instead, so look there.
    assert CANARY.lower() not in caplog.text.lower()
    if reported is not None:
        assert reported in run_results
