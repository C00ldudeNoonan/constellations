"""`stel ui --sessions`: a map of agent sessions from landing documents (#1071, ADR-0092).

Documents are written by the converter's own `write_landing_document` and read
over a real socket. The page's drawing script is not run here: what it can show
is what `/api/sessions` sends, and that is what these pin.
"""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from http.client import HTTPConnection
from pathlib import Path
from typing import Annotated, Any, get_args, get_origin

import pytest
from click.testing import CliRunner
from pydantic import BaseModel

import stel.session_map as session_map
from stel.cli import cli
from stel.session_map import SessionMapError, SessionMapReader
from stel.transcripts.contract import TranscriptDocument
from stel.transcripts.convert import write_landing_document
from stel.ui import UiError, ui_server

MakeJunction = Callable[[Path, Path], None]

_ID = "a" * 32
_OTHER_ID = "b" * 32
_SENTINEL = "SENTINEL do-not-show"


def _call(returned: list[str], cited: list[str] | None = None, **fields: Any) -> dict[str, Any]:
    return {
        "model": "notes_search", "query_fingerprint": None, "query_text": None,
        "returned_context_ids": returned, "returned_chunk_ids": [],
        "cited_context_ids": cited or [], "zero_results": False, **fields,
    }


def _exchange(**fields: Any) -> dict[str, Any]:
    return {
        "ordinal": 0, "heading": "[0] hi", "started_at": None, "ended_at": None,
        "prompt_chars": 2, "prompt_truncated": False, "assistant_chars": 0, "tool_calls": 0,
        "tool_errors": 0, "tools_used": [], "files_touched": [], **fields,
    }


def _land(landing: Path, session_id: str, *, age: int = 0, **fields: Any) -> Path:
    """One landed document; `age` seconds older than the others."""
    calls = fields.pop("calls", [])
    reads = fields.pop("reads", None)
    document = TranscriptDocument.model_validate({
        "harness": "claude-code", "session_id": session_id, "source_path": "/logs/x.jsonl",
        "project_path": "/work/app", "git_branch": None,
        "started_at": "2026-12-20T09:00:00Z", "ended_at": None, "exchange_count": 1,
        "tools_used": [], "files_touched": [], "text": "## [0] hi\n",
        "exchanges": [_exchange(context_calls=calls, context_reads=reads)], **fields,
    })
    path = write_landing_document(document, landing)
    stamp = 1_800_000_000 - age
    os.utime(path, (stamp, stamp))
    return path


def _payload(landing: Path) -> dict[str, Any]:
    return SessionMapReader(landing).payload()


@pytest.fixture
def landing(tmp_path: Path) -> Path:
    path = tmp_path / "landing"
    path.mkdir()
    return path


@pytest.fixture
def project(tmp_path: Path) -> Path:
    path = tmp_path / "project"
    (path / "target").mkdir(parents=True)
    (path / "stel_project.yml").write_text("name: ui_test\n", encoding="utf-8")
    return path


@contextmanager
def _serving(project: Path, sessions: Path | None) -> Iterator[int]:
    httpd = ui_server(project, port=0, sentences=False, previews=False, sessions=sessions)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield httpd.server_port
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


def _get(
    port: int, path: str, *, fetch_site: str | None = "same-origin"
) -> tuple[int, dict[str, str], str]:
    conn = HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        headers = {} if fetch_site is None else {"Sec-Fetch-Site": fetch_site}
        conn.request("GET", path, headers=headers)
        response = conn.getresponse()
        return response.status, dict(response.getheaders()), response.read().decode("utf-8")
    finally:
        conn.close()


# --- what is drawn ----------------------------------------------------------


def test_only_files_more_than_one_session_touched_are_drawn(landing: Path) -> None:
    _land(landing, "one", files_touched=["/work/app/src/a.py", "/work/app/only_one.py"])
    _land(landing, "two", age=1, files_touched=["src/../src/a.py"])
    payload = _payload(landing)
    assert [s["session_id"] for s in payload["sessions"]] == ["one", "two"]
    # The second named the file relative to its project.
    assert payload["files"] == [
        {"label": "src/a.py", "sessions": [0, 1], "edits": ["unrecorded", "unrecorded"]}
    ]


def test_one_relative_path_in_two_projects_is_two_files(landing: Path) -> None:
    _land(landing, "one", project_path="/work/app", files_touched=["README.md"])
    _land(landing, "two", project_path="/work/other", files_touched=["README.md"])
    _land(landing, "three", project_path=None, files_touched=["README.md"])
    _land(landing, "four", project_path=None, files_touched=["README.md"])
    assert _payload(landing)["files"] == []


def test_windows_paths_match_whatever_their_case_and_separator(landing: Path) -> None:
    _land(landing, "one", project_path="C:\\Work\\App",
          files_touched=["C:\\Work\\App\\src\\A.py", "C:\\Users\\someone\\notes\\todo.md"])
    _land(landing, "two", project_path="c:/work/app", age=1,
          files_touched=["c:/work/app/src/a.py", "C:/Users/someone/notes/todo.md"])
    labels = {f["label"] for f in _payload(landing)["files"]}
    # Outside the project: the folder and name, never the absolute path.
    assert labels == {"src/A.py", "…/notes/todo.md"}


def test_cited_context_is_told_apart_from_context_only_returned(landing: Path) -> None:
    _land(landing, "one", calls=[_call([_ID, _OTHER_ID], [_ID])])
    _land(landing, "two", age=1, calls=[_call([_ID, _OTHER_ID])])
    context = {c["id"]: c for c in _payload(landing)["context"]}
    assert context[_ID]["sessions"] == [0, 1] and context[_ID]["cited_by"] == [0]
    assert context[_OTHER_ID]["sessions"] == [0, 1] and context[_OTHER_ID]["cited_by"] == []
    assert context[_ID]["models"] == ["notes_search"]
    assert context[_ID]["scopes"] == ["unknown"]


def test_context_read_without_a_search_counts_as_retrieved(landing: Path) -> None:
    read = {
        "tool": "get_document", "model": "group_notes", "requested_document_id": None,
        "requested_document_version_id": None, "returned_document_ids": [],
        "returned_document_version_ids": [], "returned_context_ids": [_ID],
        "returned_chunk_ids": [], "scope": "group", "ids_status": "complete", "error_code": None,
    }
    _land(landing, "one", reads=[read])
    _land(landing, "two", age=1, calls=[_call([_ID])])
    (context,) = _payload(landing)["context"]
    assert context["models"] == ["group_notes", "notes_search"]
    assert context["scopes"] == ["group", "unknown"]
    assert context["cited_by"] == []


def test_a_merged_searchs_group_hit_is_not_given_the_personal_model(landing: Path) -> None:
    """`model` names the personal side of a merged search (issue #1043)."""
    labelled = {"returned_context_scopes": ["personal", "group"]}
    asked = {"requested_scope": "omitted", "requested_group_model_status": "named",
             "requested_group_model": "group_notes"}
    _land(landing, "one", calls=[_call([_ID, _OTHER_ID], **labelled, **asked)])
    _land(landing, "two", age=1, calls=[_call([_ID, _OTHER_ID], **labelled)])
    models = {c["id"]: c["models"] for c in _payload(landing)["context"]}
    assert models == {_ID: ["notes_search"], _OTHER_ID: ["group_notes"]}


def test_codex_threads_link_to_their_main_thread(landing: Path) -> None:
    codex: dict[str, Any] = {
        "harness": "codex", "session_group_id": "main", "files_touched": ["/work/app/a.py"]
    }
    _land(landing, "main", **codex)
    _land(landing, "sub", age=1, **codex)
    _land(landing, "fork", age=2, **codex)
    payload = _payload(landing)
    assert payload["threads"] == [{"session_group_id": "main", "main": 0, "threads": [1, 2]}]
    # A fork repeats its parent's history, so one session's threads share
    # nothing: it takes a second session.
    assert payload["files"] == []
    _land(landing, "other", age=3, files_touched=["/work/app/a.py"])
    (file,) = _payload(landing)["files"]
    assert file["label"] == "a.py" and file["sessions"] == [0, 1, 2, 3]


def test_a_missing_main_thread_is_reported_missing_not_replaced(landing: Path) -> None:
    _land(landing, "sub", harness="codex", session_group_id="main")
    assert _payload(landing)["threads"] == [
        {"session_group_id": "main", "main": None, "threads": [0]}
    ]


def test_a_claude_subagent_links_to_its_session_and_counts_as_it(landing: Path) -> None:
    """The session's own document names no group (issue #1088)."""
    touched: dict[str, Any] = {"files_touched": ["/work/app/a.py"]}
    _land(landing, "main", **touched)
    _land(landing, "main-agent-1", age=1, session_group_id="main", **touched)
    payload = _payload(landing)
    assert payload["threads"] == [{"session_group_id": "main", "main": 0, "threads": [1]}]
    assert payload["files"] == []


def test_an_older_codex_document_is_not_taken_for_the_main_thread(landing: Path) -> None:
    """Before v1.4 a document named by the shared id held whichever thread was
    converted last."""
    _land(landing, "main", harness="codex")
    _land(landing, "sub", age=1, harness="codex", session_group_id="main")
    assert _payload(landing)["threads"][0]["main"] is None


# --- edits and tokens (issues #1094 and #1095) ---------------------------------


def _edits(landing: Path) -> dict[str, list[str]]:
    return {file["label"]: file["edits"] for file in _payload(landing)["files"]}


def _land_edits(
    landing: Path, session_id: str, *spans: tuple[str | None, str | None], **fields: Any
) -> None:
    """A session that edited `a.py` in one exchange for each start and end."""
    def at(time: str | None) -> str | None:
        return time and f"2026-12-20T{time}"

    edited = [
        _exchange(ordinal=n, started_at=at(start), ended_at=at(end), files_edited=["a.py"])
        for n, (start, end) in enumerate(spans)
    ]
    fields = {"files_touched": ["a.py"], "files_edited": ["a.py"] if spans else [], **fields}
    _land(landing, session_id, exchanges=edited or [_exchange(files_edited=[])], **fields)


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        (("09:00:00Z", "09:30:00Z"), ("09:20:00Z", "09:40:00Z"), "overlap"),
        (("09:00:00Z", "10:00:00Z"), ("09:20:00Z", "09:30:00Z"), "overlap"),
        # The same moments, written with another offset.
        (("09:00:00Z", "09:30:00Z"), ("11:20:00+02:00", "11:40:00+02:00"), "overlap"),
        (("09:00:00Z", "09:30:00Z"), ("09:31:00Z", "09:40:00Z"), "edited"),
        (("09:00:00Z", "09:30:00Z"), ("11:31:00+02:00", "11:40:00+02:00"), "edited"),
        # One exchange, copied into the document of the session that continued it.
        (("09:00:00.123Z", "09:30:00Z"), ("09:00:00.123Z", "09:30:00Z"), "edited"),
    ],
)
def test_edits_that_overlap_are_told_apart_from_edits_in_turn(
    landing: Path, first: tuple[str, str], second: tuple[str, str], expected: str
) -> None:
    _land_edits(landing, "one", first)
    _land_edits(landing, "two", second)
    assert _edits(landing) == {"a.py": [expected, expected]}


def test_only_the_sessions_that_overlap_are_marked(landing: Path) -> None:
    """Two edits in turn and one inside a gap of the second: neither a session's
    first-to-last span nor its own other edits count."""
    _land_edits(landing, "one", ("09:00:00Z", "09:05:00Z"))
    _land_edits(landing, "two", ("10:00:00Z", "10:05:00Z"), ("12:00:00Z", "12:05:00Z"), age=1)
    _land_edits(landing, "three", ("11:00:00Z", "11:05:00Z"), age=2)
    _land_edits(landing, "four", ("12:04:00Z", "12:10:00Z"), age=3)
    _land_edits(landing, "reader", age=4)
    assert _edits(landing) == {"a.py": ["edited", "overlap", "edited", "overlap", "none"]}


@pytest.mark.parametrize(
    "span", [(None, None), ("09:10:00Z", None), ("09:10:00", "09:20:00")]
)
def test_an_edit_without_usable_times_is_not_said_to_overlap(
    landing: Path, span: tuple[str | None, str | None]
) -> None:
    _land_edits(landing, "one", ("09:00:00Z", "09:30:00Z"))
    _land_edits(landing, "two", span, age=1)
    assert _edits(landing) == {"a.py": ["edited", "untimed"]}


def test_one_sessions_threads_do_not_overlap_with_each_other(landing: Path) -> None:
    codex: dict[str, Any] = {"harness": "codex", "session_group_id": "main"}
    _land_edits(landing, "main", ("09:00:00Z", "09:30:00Z"), **codex)
    _land_edits(landing, "sub", ("09:10:00Z", "09:20:00Z"), age=1, **codex)
    _land_edits(landing, "other", age=2)
    assert _edits(landing) == {"a.py": ["edited", "edited", "none"]}


def test_a_document_that_records_no_edits_is_not_called_a_reader(landing: Path) -> None:
    _land_edits(landing, "one", ("09:00:00Z", "09:30:00Z"))
    _land(landing, "older", age=1, files_touched=["a.py"], schema_version="transcript/v1.5")
    assert _edits(landing) == {"a.py": ["edited", "unrecorded"]}


def test_an_overlap_is_drawn_before_a_file_shared_by_more(
    landing: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    more: dict[str, Any] = {"files_touched": ["a.py", "popular.py"]}
    _land_edits(landing, "one", ("09:00:00Z", "09:30:00Z"), **more)
    _land_edits(landing, "two", ("09:10:00Z", "09:20:00Z"), age=1, **more)
    _land(landing, "three", age=2, files_touched=["popular.py"])
    monkeypatch.setattr(session_map, "SHARED_LIMIT", 1)
    assert list(_edits(landing)) == ["a.py"]


def test_tokens_and_models_are_sent_and_null_when_not_recorded(landing: Path) -> None:
    usage = {"output_tokens": 5, "new_input_tokens": 0, "cache_read_tokens": None}
    _land(landing, "one", usage=usage, models=["claude-sonnet-5-6"])
    _land(landing, "older", age=1, schema_version="transcript/v1.6")
    one, older = _payload(landing)["sessions"]
    assert one["usage"] == usage and one["models"] == ["claude-sonnet-5-6"]
    assert older["usage"] is None and older["models"] is None


# --- what is never sent ------------------------------------------------------


def _free_text_fields(model: type[BaseModel]) -> set[str]:
    """Every `Model.field` of the contract that can hold any string."""
    found: set[str] = set()

    def visit(name: str, annotation: Any, constrained: bool) -> None:
        if isinstance(annotation, type) and issubclass(annotation, BaseModel):
            found.update(_free_text_fields(annotation))
        elif annotation is str and not constrained:
            found.add(name)
        constrained = constrained or get_origin(annotation) is Annotated
        for inner in get_args(annotation):
            if not isinstance(inner, str):  # a Literal's values
                visit(name, inner, constrained)

    for field, info in model.model_fields.items():
        visit(f"{model.__name__}.{field}", info.annotation, bool(info.metadata))
    return found


def _sentinel_document(session_id: str) -> dict[str, Any]:
    text = _SENTINEL
    read = {
        "tool": "get_document", "model": text, "requested_document_id": text,
        "requested_document_version_id": text, "returned_document_ids": [text],
        "returned_document_version_ids": [text], "returned_context_ids": [text],
        "returned_chunk_ids": [text], "scope": "group", "ids_status": "complete",
        "error_code": text,
    }
    call = _call([text, _ID], [text], model=text, query_fingerprint=text, query_text=text,
                 returned_chunk_ids=[text], error_code=text)
    return {
        "harness": "claude-code", "session_id": session_id, "source_path": f"/logs/{text}",
        "project_path": f"/work/{text}", "git_branch": text, "started_at": None,
        "ended_at": None, "exchange_count": 1, "tools_used": [text], "text": text,
        # One shared, inside the project; one only this session touched.
        "files_touched": [f"/work/{text}/shared.py", f"/work/{text}/{session_id}-{text}"],
        "files_edited": [f"/work/{text}/shared.py"],
        "exchanges": [_exchange(heading=text, tools_used=[text], files_touched=[text],
                                files_edited=[text, f"/work/{text}/shared.py"],
                                context_calls=[call], context_reads=[read])],
    }


def test_no_free_text_of_a_document_is_sent(landing: Path, project: Path) -> None:
    documents = [_sentinel_document("one"), _sentinel_document("two")]

    def holding(model: BaseModel) -> set[str]:
        found: set[str] = set()
        for name in type(model).model_fields:
            value = getattr(model, name)
            for item in value if isinstance(value, tuple) else (value,):
                if isinstance(item, BaseModel):
                    found |= holding(item)
                elif isinstance(item, str) and _SENTINEL in item:
                    found.add(f"{type(model).__name__}.{name}")
        return found

    for raw in documents:
        document = TranscriptDocument.model_validate(raw)
        # A field added to the contract must be planted here before this passes.
        assert holding(document) == _free_text_fields(TranscriptDocument)
        write_landing_document(document, landing)
    with _serving(project, landing) as port:
        status, _, body = _get(port, "/api/sessions")
        page = _get(port, "/sessions.html")[2]
    payload = json.loads(body)
    assert status == 200
    # The documents were read and their shared parts drawn, so the absence means something.
    assert [f["label"] for f in payload["files"]] == ["shared.py"]
    assert [c["id"] for c in payload["context"]] == [_ID]
    for shown in (body, page):
        assert "SENTINEL" not in shown and "do-not-show" not in shown


def test_the_reply_has_these_fields_and_no_others(landing: Path) -> None:
    """The allow-list as data: a new field is a decision, made here (ADR-0092)."""
    _land(landing, "one", files_touched=["/work/app/a"], calls=[_call([_ID])])
    _land(landing, "two", files_touched=["/work/app/a"], calls=[_call([_ID])])
    payload = _payload(landing)
    assert set(payload) == {
        "sessions", "threads", "files", "context", "omitted", "older_documents", "skipped"
    }
    assert set(payload["sessions"][0]) == {
        "harness", "session_id", "started_at", "ended_at", "exchanges", "repository",
        "usage", "models",
    }
    assert set(payload["files"][0]) == {"label", "sessions", "edits"}
    assert set(payload["context"][0]) == {"id", "models", "scopes", "sessions", "cited_by"}


# --- links and bad documents ---------------------------------------------------


def test_a_linked_landing_directory_is_refused(
    landing: Path, project: Path, tmp_path: Path, make_junction: MakeJunction
) -> None:
    _land(landing, "one")
    link = tmp_path / "linked"
    make_junction(link, landing)
    with pytest.raises(UiError, match="is a link"):
        ui_server(project, port=0, sentences=False, previews=False, sessions=link)


def test_a_symlinked_landing_directory_and_document(landing: Path, tmp_path: Path) -> None:
    outside = _land(tmp_path / "outside", "secret")
    try:
        (landing / "claude-code-secret.json").symlink_to(outside)
        (tmp_path / "linked").symlink_to(landing, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks need a privilege here; the junction tests cover Windows")
    _land(landing, "one")
    payload = _payload(landing)
    assert [s["session_id"] for s in payload["sessions"]] == ["one"]
    assert payload["skipped"]["linked"] == 1
    with pytest.raises(SessionMapError, match="is a link"):
        SessionMapReader(tmp_path / "linked")


def test_a_directory_swapped_for_a_link_after_startup_is_refused(
    landing: Path, project: Path, tmp_path: Path, make_junction: MakeJunction
) -> None:
    _land(landing, "one")
    with _serving(project, landing) as port:
        assert _get(port, "/api/sessions")[0] == 200
        moved = tmp_path / "moved"
        landing.rename(moved)
        make_junction(landing, moved)
        status, _, body = _get(port, "/api/sessions")
    assert status == 500
    assert "is a link" in body and "one" not in json.loads(body)
    assert str(tmp_path) not in body


def test_a_linked_document_is_skipped_and_counted(
    landing: Path, tmp_path: Path, make_junction: MakeJunction
) -> None:
    _land(landing, "one")
    outside = tmp_path / "outside"
    outside.mkdir()
    make_junction(landing / "claude-code-x.json", outside)
    payload = _payload(landing)
    assert payload["skipped"]["linked"] == 1 and len(payload["sessions"]) == 1


def test_a_document_that_became_a_link_after_the_listing_is_not_read(
    landing: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _land(landing, "one")
    monkeypatch.setattr(session_map, "is_link_stat", lambda info: True)
    payload = _payload(landing)
    assert payload["sessions"] == [] and payload["skipped"]["linked"] == 1


def test_a_directory_replaced_while_it_is_read_sends_nothing(
    landing: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _land(landing, "one")
    reader = SessionMapReader(landing)
    read = session_map._read_session

    def swap(path: Path) -> Any:
        found = read(path)
        landing.rename(tmp_path / "moved")
        landing.mkdir()
        return found

    monkeypatch.setattr(session_map, "_read_session", swap)
    with pytest.raises(SessionMapError, match="changed while it was read"):
        reader.payload()


def test_bad_documents_are_counted_and_the_rest_still_drawn(
    landing: Path, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    good = _land(landing, "good")
    copy = json.loads(good.read_text(encoding="utf-8"))
    (landing / "copy.json").write_text(json.dumps(copy), encoding="utf-8")
    (landing / "torn.json").write_text(f'{{"text": "{_SENTINEL}', encoding="utf-8")
    (landing / "bytes.json").write_bytes(b"\xff\xfe\x00")
    (landing / "newer.json").write_text(
        json.dumps({**copy, "schema_version": "transcript/v2"}), encoding="utf-8"
    )
    (landing / "big.json").write_text(" " * 5000, encoding="utf-8")
    (landing / "locked.json").write_text("{}", encoding="utf-8")
    (landing / "notes.txt").write_text("ignored", encoding="utf-8")
    (landing / "folder.json").mkdir()
    monkeypatch.setattr(session_map, "DOCUMENT_BYTES_LIMIT", 4000)
    # Past the size limit, so it must fail on its nesting, not its size.
    (landing / "deep.json").write_text("[" * 3000, encoding="utf-8")
    read = session_map._read_regular_file

    def refuse_one(path: Path) -> bytes:
        if path.name == "locked.json":
            raise PermissionError("held by another process")
        return read(path)

    monkeypatch.setattr(session_map, "_read_regular_file", refuse_one)
    with _serving(project, landing) as port:
        status, _, body = _get(port, "/api/sessions")
    payload = json.loads(body)
    assert status == 200
    assert [s["session_id"] for s in payload["sessions"]] == ["good"]
    assert payload["skipped"] == {
        "linked": 0, "too_large": 1, "unreadable": 1, "invalid": 4, "duplicate": 1
    }
    # Counts only: neither a bad file's name nor its content.
    assert "SENTINEL" not in body and "torn" not in body


def test_documents_of_every_schema_version_are_read(landing: Path) -> None:
    versions = get_args(TranscriptDocument.model_fields["schema_version"].annotation)
    for index, version in enumerate(versions):
        _land(landing, f"s{index}", schema_version=version)
    assert len(versions) > 1 and len(_payload(landing)["sessions"]) == len(versions)


# --- bounds ----------------------------------------------------------------------


def test_the_newest_documents_are_read_and_the_rest_counted(
    landing: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = [_land(landing, f"s{index}", age=index) for index in range(5)]
    monkeypatch.setattr(session_map, "DOCUMENT_LIMIT", 3)
    payload = _payload(landing)
    assert [s["session_id"] for s in payload["sessions"]] == ["s0", "s1", "s2"]
    assert payload["older_documents"] == 2
    monkeypatch.setattr(session_map, "TOTAL_BYTES_LIMIT", 2 * paths[0].stat().st_size)
    payload = _payload(landing)
    assert [s["session_id"] for s in payload["sessions"]] == ["s0", "s1"]
    assert payload["older_documents"] == 3


def test_the_most_shared_are_drawn_and_the_rest_counted(
    landing: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _land(landing, "one", files_touched=["/work/app/pair", "/work/app/trio", "/work/app/zpair"])
    _land(landing, "two", files_touched=["/work/app/pair", "/work/app/trio", "/work/app/zpair"])
    _land(landing, "three", files_touched=["/work/app/trio"])
    monkeypatch.setattr(session_map, "SHARED_LIMIT", 1)
    payload = _payload(landing)
    assert [f["label"] for f in payload["files"]] == ["trio"]
    assert payload["omitted"] == {"files": 2, "context": 0}
    monkeypatch.setattr(session_map, "SHARED_LIMIT", 10)
    monkeypatch.setattr(session_map, "EDGE_LIMIT", 5)
    payload = _payload(landing)
    assert [f["label"] for f in payload["files"]] == ["trio", "pair"]
    assert payload["omitted"]["files"] == 1


def test_a_document_is_read_again_only_when_it_changes(
    landing: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _land(landing, "one")
    _land(landing, "two", age=1)
    opened: list[str] = []
    read = session_map._read_regular_file

    def counted(path: Path) -> bytes:
        opened.append(path.name)
        return read(path)

    monkeypatch.setattr(session_map, "_read_regular_file", counted)
    reader = SessionMapReader(landing)
    assert reader.payload() == reader.payload()
    assert len(opened) == 2
    _land(landing, "two", age=5, started_at="2026-12-21T09:00:00Z")
    assert reader.payload()["sessions"][1]["started_at"].startswith("2026-12-21")
    assert opened[2:] == ["claude-code-two.json"]


# --- the server and the flag -------------------------------------------------------


@pytest.mark.parametrize("fetch_site", ["cross-site", "same-site", "none", None])
def test_the_data_endpoint_refuses_a_cross_site_request_before_reading(
    landing: Path, project: Path, monkeypatch: pytest.MonkeyPatch, fetch_site: str | None
) -> None:
    _land(landing, "one")
    with _serving(project, landing) as port:
        monkeypatch.setattr(
            SessionMapReader, "payload", lambda self: pytest.fail("read for another site")
        )
        status, headers, body = _get(port, "/api/sessions", fetch_site=fetch_site)
        # The page itself reads nothing, so loading it from elsewhere is harmless.
        assert _get(port, "/sessions.html", fetch_site=fetch_site)[0] == 200
    assert status == 403 and "cross-site request" in body
    assert "Access-Control-Allow-Origin" not in headers


def test_without_the_flag_the_page_says_how_and_no_landing_directory_is_read(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        SessionMapReader, "__init__", lambda self, path: pytest.fail("a reader was built")
    )
    seen: dict[str, Any] = {}
    monkeypatch.setattr("stel.ui.serve_ui", lambda *a, **k: seen.update(k))
    assert CliRunner().invoke(cli, ["ui", "--project-dir", str(project)]).exit_code == 0
    assert seen["sessions"] is None
    with _serving(project, None) as port:
        status, _, page = _get(port, "/sessions.html")
        assert status == 200
        assert "stel ui --sessions &lt;landing-dir&gt;" in page
        assert "sessions.js" not in page
        status, _, body = _get(port, "/api/sessions")
    assert status == 404 and "stel ui --sessions" in body


def test_the_page_runs_only_the_vendored_script(landing: Path, project: Path) -> None:
    with _serving(project, landing) as port:
        _, headers, page = _get(port, "/sessions.html")
        assert _get(port, "/static/sessions.js")[0] == 200
    assert '<script src="/static/sessions.js" defer>' in page
    assert "script-src 'self';" in headers["Content-Security-Policy"]
    script = Path(session_map.__file__).parent / "templates/ui/static/sessions.js"
    text = script.read_text(encoding="utf-8")
    # Transcript text is set as text, never parsed as markup.
    assert not [bad for bad in ("innerHTML", "outerHTML", "insertAdjacentHTML") if bad in text]


def test_the_flag_reaches_the_server_and_a_missing_directory_is_a_clean_error(
    project: Path, landing: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing = CliRunner().invoke(
        cli, ["ui", "--project-dir", str(project), "--sessions", str(landing / "none")]
    )
    assert missing.exit_code == 1
    assert "does not exist" in missing.output and "stel transcripts sync" in missing.output
    seen: dict[str, Any] = {}
    monkeypatch.setattr("stel.ui.serve_ui", lambda *a, **k: seen.update(k))
    args = ["ui", "--project-dir", str(project), "--sessions", str(landing)]
    assert CliRunner().invoke(cli, args).exit_code == 0
    assert seen["sessions"] == landing
