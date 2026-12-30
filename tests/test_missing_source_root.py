"""A missing source is an error, not an empty one, and deletions can be capped (issue #1105).

`stel build` read a source folder that was not there -- a drive not mounted, a
renamed folder -- as "every document was deleted", removed every published row,
chunk, embedding and index entry built from it, and exited 0.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import duckdb
import pytest
from click.testing import CliRunner
from pydantic import ValidationError

from stel.adapters.duckdb import DuckDBAdapter
from stel.cli import cli
from stel.cli_services import watch
from stel.config import ConfigError
from stel.config.model import ModelConfig, SourceDeletionLimitConfig
from stel.config.source import SourceConfig
from stel.execution.contracts import SourceDeletionRefused, SourceRootUnavailable
from stel.execution.deletion_guard import exceeds_limit
from stel.plan import plan_project
from stel.runner import RunError, build_project, run_project
from stel.search import SearchMode, SearchRequest, search
from stel.sources import LocalDocumentSource, SourceError, SourceRootError
from stel.sources import local as local_module

# Runs a whole project or opens a retrieval store, so it belongs to the
# `e2e` tier (issue #518). `test_test_tiers.py` fails if a file that
# does either is missing this.
pytestmark = pytest.mark.e2e

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _tables(project: Path, database: str = "stel.duckdb") -> dict[str, list[str]]:
    """Every table in the warehouse and every row in it, state included."""
    with duckdb.connect(str(project / "target" / database), read_only=True) as con:
        names = con.execute(
            "SELECT table_schema, table_name FROM information_schema.tables"
        ).fetchall()
        return {
            f"{schema}.{name}": sorted(
                map(repr, con.execute(f'SELECT * FROM "{schema}"."{name}"').fetchall())
            )
            for schema, name in names
        }


@pytest.fixture
def rag_project(tmp_path: Path) -> Path:
    pytest.importorskip("lancedb")
    project = tmp_path / "rag"
    shutil.copytree(
        EXAMPLES / "rag_chunks_pipeline", project, ignore=shutil.ignore_patterns("target")
    )
    return project


def _hits(project: Path) -> list[str]:
    request = SearchRequest(
        model="chunk_search", query="paid time off", mode=SearchMode.VECTOR, limit=5
    )
    return [f"{hit.record_id} {hit.score}" for hit in search(project, request).results]


@pytest.mark.parametrize("command", ["run", "build"])
def test_a_missing_folder_changes_no_table_and_no_search_index(
    rag_project: Path, command: str
) -> None:
    run_project(rag_project)
    before, hits = _tables(rag_project), _hits(rag_project)
    assert before["rag.document_chunks"] and before["rag.chunk_embeddings"] and hits
    (rag_project / "documents").rename(rag_project / "documents_elsewhere")

    result = CliRunner().invoke(cli, ["--project-dir", str(rag_project), command])

    assert result.exit_code == 1, result.output
    assert _tables(rag_project) == before
    assert _hits(rag_project) == hits
    assert "folder does not exist" in result.output
    assert "Nothing was changed." in result.output


# ─── a small two-model project ──────────────────────────────────────────────


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """`first` and `second` each extract a folder of their own; `copy` rebuilds
    `second`'s documents in full on every run. Ten documents each."""
    root = tmp_path / "proj"
    for folder in ("models", "sources", "data/first", "data/second"):
        (root / folder).mkdir(parents=True)
    (root / "stel_project.yml").write_text(
        "name: proj\nversion: '0.1.0'\nprofile: proj\n", encoding="utf-8"
    )
    (root / "profiles.yml").write_text(
        "proj:\n  target: dev\n  outputs:\n    dev:\n      warehouse:\n"
        "        type: duckdb\n        path: ./target/stel.duckdb\n        schema: main\n",
        encoding="utf-8",
    )
    (root / "sources" / "src.yml").write_text(
        "version: 2\nsources:\n"
        "  - {name: first_docs, path: data/first}\n"
        "  - {name: second_docs, path: data/second}\n",
        encoding="utf-8",
    )
    for folder in ("first", "second"):
        for number in range(10):
            _write_doc(root, folder, number)
    _write_models(root)
    return root


def _write_doc(root: Path, folder: str, number: int, text: str = "text") -> None:
    path = root / "data" / folder / f"d{number}.json"
    path.write_text(json.dumps({"id": f"{folder}{number}", "text": text}), encoding="utf-8")


def _remove_docs(root: Path, folder: str, count: int) -> None:
    for number in range(count):
        (root / "data" / folder / f"d{number}.json").unlink()


def _write_models(root: Path, *, first: str = "", second: str = "") -> None:
    def model(name: str, source: str, policy: str, materialization: str) -> str:
        return (
            f"  - name: {name}\n    source: ref('{source}')\n    extraction:\n"
            f"      backend: json\n      options: {{fields: [id, text]}}\n"
            f"{f'      {policy}{chr(10)}' if policy else ''}"
            f"    materialization: {materialization}\n"
        )

    (root / "models" / "models.yml").write_text(
        "version: 2\nmodels:\n"
        + model("first", "first_docs", first, "incremental")
        + model("second", "second_docs", second, "incremental")
        + model("copy", "second_docs", "", "full"),
        encoding="utf-8",
    )


def _count(root: Path, table: str) -> int:
    return len(_tables(root)[f"main.{table}"])


def _token(text: str, model: str) -> str:
    match = re.search(rf"--approve-source-deletions {model}=([0-9a-f]{{64}})", text)
    assert match is not None, text
    return match.group(1)


# ─── the root ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"full_refresh": True},
        {"reprocess_all": True},
        {"source_filter": ["d1*"], "select": "first second"},
        {"threads": 3},
        {"select": "copy"},
    ],
)
@pytest.mark.parametrize("execute", [run_project, build_project])
def test_no_flag_gets_a_run_past_a_missing_folder(
    project: Path, execute: Callable[..., Any], options: dict[str, Any]
) -> None:
    run_project(project)
    before = _tables(project)
    # An edit to the healthy source: the run must stop before it publishes that.
    _write_doc(project, "first", 1, "edited")
    (project / "data" / "second").rename(project / "data" / "moved")

    with pytest.raises(SourceRootUnavailable) as error:
        execute(project, **options)

    assert error.value.code == "source_root_missing"
    assert _tables(project) == before


def test_a_new_project_without_its_folder_is_told_what_to_do(project: Path) -> None:
    """Refused on a first run too: "first run" and "wrong path" look the same,
    and a build that reads nothing should not pass."""
    shutil.rmtree(project / "data" / "second")
    result = CliRunner().invoke(cli, ["--project-dir", str(project), "build"])
    assert result.exit_code == 1
    assert "create the folder (or run `stel seed`)" in result.output


def test_an_empty_folder_is_the_way_to_remove_everything(project: Path) -> None:
    """The documented way through: the folder is there and lists nothing."""
    run_project(project)
    _remove_docs(project, "second", 10)

    result = CliRunner().invoke(cli, ["--project-dir", str(project), "build"])

    assert result.exit_code == 0, result.output
    assert "matched zero documents" in result.output
    assert (_count(project, "first"), _count(project, "second")) == (10, 0)


def test_a_run_that_does_not_extract_from_the_source_does_not_need_it(
    rag_project: Path,
) -> None:
    run_project(rag_project)
    before, hits = _tables(rag_project), _hits(rag_project)
    (rag_project / "documents").rename(rag_project / "moved")
    run_project(rag_project, select="chunk_embeddings chunk_search")
    assert _tables(rag_project)["rag.chunk_embeddings"] == before["rag.chunk_embeddings"]
    assert _hits(rag_project) == hits


def _source(path: str, **options: Any) -> SourceConfig:
    return SourceConfig(name="docs", path=path, **options)


def _problem(source: SourceConfig, project_dir: Path, read: str) -> SourceRootError:
    with pytest.raises(SourceRootError) as error:
        getattr(LocalDocumentSource(), read)(source, project_dir)
    return error.value


@pytest.mark.parametrize("read", ["discover", "check_root"])
def test_each_unusable_root_has_its_own_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, read: str
) -> None:
    (tmp_path / "file.json").write_text("{}", encoding="utf-8")
    (tmp_path / "folder").mkdir()
    assert _problem(_source("absent"), tmp_path, read).code == "source_root_missing"
    assert _problem(_source("file.json"), tmp_path, read).code == "source_root_not_a_folder"
    assert _problem(_source("file.json/in"), tmp_path, read).code == "source_root_missing"

    def refuse(path: Any) -> None:
        raise PermissionError(13, "denied")

    monkeypatch.setattr(local_module.os, "scandir", refuse)
    assert _problem(_source("folder"), tmp_path, read).code == "source_root_unreadable"


def test_a_drive_that_answers_with_an_error_is_unreadable_not_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`Path.exists()` says False for some of these, which is how an unavailable
    drive became an empty source."""
    (tmp_path / "folder").mkdir()
    lstat = Path.lstat

    def not_ready(self: Path) -> os.stat_result:
        if self.name == "folder":
            raise OSError(5, "device not ready")
        return lstat(self)

    monkeypatch.setattr(Path, "lstat", not_ready)
    source = _source("folder")
    monkeypatch.setattr(local_module, "_source_dir", lambda *_: tmp_path / "folder")
    assert _problem(source, tmp_path, "discover").code == "source_root_unreadable"


@pytest.mark.parametrize("with_file", [False, True])
def test_a_folder_with_nothing_that_matches_is_empty(tmp_path: Path, with_file: bool) -> None:
    (tmp_path / "docs").mkdir()
    if with_file:
        (tmp_path / "docs" / "note.txt").write_text("x", encoding="utf-8")
    LocalDocumentSource().check_root(_source("docs"), tmp_path)
    assert LocalDocumentSource().discover(_source("docs"), tmp_path) == []


@pytest.mark.parametrize(
    ("path", "hint"),
    [
        ("data/*", "put wildcards in `file_pattern:`"),
        ("s3://bucket/docs", "stel reads gs://, gdrive:// and warehouse://"),
    ],
)
def test_a_path_that_is_not_one_folder_says_so(tmp_path: Path, path: str, hint: str) -> None:
    (tmp_path / "data" / "a").mkdir(parents=True)
    error = _problem(_source(path), tmp_path, "discover")
    assert error.code == "source_root_missing"
    assert hint in str(error)


def test_a_folder_that_fails_part_way_through_is_not_a_shorter_listing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*args: Any, **kwargs: Any) -> None:
        raise PermissionError(13, "denied")

    (tmp_path / "docs").mkdir()
    monkeypatch.setattr(local_module, "_matched_files", fail)
    assert _problem(_source("docs"), tmp_path, "discover").code == "source_root_unreadable"


def test_the_root_check_does_not_follow_a_link(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_junction: Callable[[Path, Path], None]
) -> None:
    """A root swapped for a link after its path was resolved is still refused."""
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / "elsewhere" / "a.json").write_text("{}", encoding="utf-8")
    if sys.platform == "win32":
        make_junction(tmp_path / "docs", tmp_path / "elsewhere")
    else:
        (tmp_path / "docs").symlink_to(tmp_path / "elsewhere", target_is_directory=True)
    monkeypatch.setattr(local_module, "_source_dir", lambda *_: tmp_path / "docs")
    with pytest.raises(ConfigError, match="symlink"):
        LocalDocumentSource().discover(_source("docs"), tmp_path)


def test_watch_reports_a_folder_that_goes_away_and_deletes_nothing(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    before: dict[str, list[str]] = {}

    def folder_vanishes(
        paths: Sequence[Path], *, baseline: object, interval: float
    ) -> Iterator[None]:
        before.update(_tables(project))
        (project / "data" / "second").rename(project / "data" / "moved")
        yield

    monkeypatch.setattr(watch, "watch_changes", folder_vanishes)
    watch.run_watch(
        project, profiles_dir=None, target=None, full_refresh=False, select=None, exclude=None
    )
    assert "folder does not exist" in capsys.readouterr().err
    assert before["main.second"] and _tables(project) == before


# ─── the limit ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize("policy", ["{max_documents: 3}", "{max_share: 0.3}"])
def test_a_run_under_or_at_the_limit_deletes(project: Path, policy: str) -> None:
    _write_models(project, second=f"source_deletion_limit: {policy}")
    run_project(project)
    _remove_docs(project, "second", 2)
    assert {r.model_name: r.documents_deleted for r in run_project(project)}["second"] == 2
    # Two of the remaining eight are under 0.3; the third would not be.
    for number in (0, 1):
        _write_doc(project, "second", number)
    run_project(project)
    _remove_docs(project, "second", 3)
    assert {r.model_name: r.documents_deleted for r in run_project(project)}["second"] == 3
    assert _count(project, "second") == 7


@pytest.mark.parametrize("policy", ["{max_documents: 3}", "{max_share: 0.3}"])
@pytest.mark.parametrize("command", ["run", "build"])
def test_a_run_over_the_limit_changes_nothing_until_it_is_approved(
    project: Path, policy: str, command: str
) -> None:
    _write_models(project, second=f"source_deletion_limit: {policy}")
    run_project(project)
    before = _tables(project)
    _remove_docs(project, "second", 4)
    # `first` runs before `second`, and must not have published by the refusal.
    _write_doc(project, "first", 1, "edited")
    args = ["--project-dir", str(project), command]

    refused = CliRunner().invoke(cli, args)

    assert refused.exit_code == 1
    assert "4 of 10 previously published document(s) are absent" in refused.output
    assert f"over its source_deletion_limit ({policy[1:-1]})" in refused.output
    assert _tables(project) == before

    approval = f"second={_token(refused.output, 'second')}"
    approved = CliRunner().invoke(cli, [*args, "--approve-source-deletions", approval])
    assert approved.exit_code == 0, approved.output
    assert (_count(project, "second"), _count(project, "copy")) == (6, 6)
    # Used up: the same approval does not clear a later run.
    again = CliRunner().invoke(cli, [*args, "--approve-source-deletions", approval])
    assert again.exit_code == 1
    assert "no source deletions to approve" in again.output


def test_an_approval_does_not_cover_a_source_that_changed_since(project: Path) -> None:
    """ADR-0047's binding, reached through the limit: also when what is left to
    delete is back under it."""
    _write_models(project, second="source_deletion_limit: {max_documents: 3}")
    run_project(project)
    _remove_docs(project, "second", 4)
    with pytest.raises(SourceDeletionRefused) as refusal:
        run_project(project)
    approvals = {"second": _token(str(refusal.value), "second")}
    before = _tables(project)

    (project / "data" / "second" / "d9.json").unlink()
    with pytest.raises(SourceDeletionRefused, match="5 of 10"):
        run_project(project, deletion_approvals=approvals)
    for number in (0, 1, 9):
        _write_doc(project, "second", number)
    with pytest.raises(SourceDeletionRefused, match="for a different snapshot"):
        run_project(project, deletion_approvals=approvals)
    assert _tables(project) == before


def test_an_approved_deletion_is_checked_again_as_it_is_made(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_models(project, second="source_deletion_limit: {max_documents: 3}")
    run_project(project)
    _remove_docs(project, "second", 4)
    with pytest.raises(SourceDeletionRefused) as refusal:
        run_project(project)
    delete = DuckDBAdapter.delete_guarded_extraction_rows

    def after_another_writer(self: DuckDBAdapter, table: str, **kwargs: Any) -> int:
        self.connection.execute(
            "UPDATE main.stel_state SET input_fingerprint = 'newer' WHERE record_key = ?",
            [kwargs["keys"][0]],
        )
        return delete(self, table, **kwargs)

    monkeypatch.setattr(DuckDBAdapter, "delete_guarded_extraction_rows", after_another_writer)
    with pytest.raises(RunError, match="could not verify the approved deletion"):
        run_project(
            project, deletion_approvals={"second": _token(str(refusal.value), "second")}
        )
    assert _count(project, "second") == 10


def test_every_model_over_its_limit_is_reported_and_approved_together(project: Path) -> None:
    _write_models(
        project,
        first="source_deletion_limit: {max_documents: 1}",
        second="source_deletion_limit: {max_share: 0.1}",
    )
    run_project(project)
    _remove_docs(project, "first", 2)
    _remove_docs(project, "second", 2)
    with pytest.raises(SourceDeletionRefused) as refusal:
        run_project(project)
    assert refusal.value.code == "source_deletion_refused"
    approvals = {name: _token(str(refusal.value), name) for name in ("first", "second")}
    before = _tables(project)
    with pytest.raises(SourceDeletionRefused, match="model 'second'"):
        run_project(project, deletion_approvals={"first": approvals["first"]})
    assert _tables(project) == before
    run_project(project, deletion_approvals=approvals)
    assert (_count(project, "first"), _count(project, "second")) == (8, 8)


def test_a_full_refresh_does_not_get_past_the_limit(project: Path) -> None:
    _write_models(project, second="source_deletion_limit: {max_documents: 3}")
    run_project(project)
    before = _tables(project)
    _remove_docs(project, "second", 4)
    with pytest.raises(SourceDeletionRefused):
        run_project(project, full_refresh=True)
    assert _tables(project) == before


def test_a_filtered_run_deletes_nothing_so_the_limit_does_not_stop_it(project: Path) -> None:
    _write_models(project, second="source_deletion_limit: {max_documents: 3}")
    run_project(project)
    _remove_docs(project, "second", 4)
    run_project(project, source_filter=["d9*"], select="second")
    assert _count(project, "second") == 10


def test_a_missing_table_keeps_its_state_through_a_refusal(project: Path) -> None:
    """The state of a dropped table is the only record that documents went
    missing with it, and everything downstream still holds them."""
    _write_models(project, second="source_deletion_limit: {max_documents: 3}")
    run_project(project)
    with duckdb.connect(str(project / "target" / "stel.duckdb")) as con:
        con.execute("DROP TABLE main.second")
    before = _tables(project)
    _remove_docs(project, "second", 4)
    with pytest.raises(SourceDeletionRefused) as refusal:
        run_project(project)
    assert _tables(project) == before
    run_project(project, deletion_approvals={"second": _token(str(refusal.value), "second")})
    assert _count(project, "second") == 6


def test_the_share_is_compared_as_the_decimal_it_was_written_as() -> None:
    """As floats, 0.29 * 100 is just under 29."""
    limit = SourceDeletionLimitConfig(max_share=0.29)
    assert not exceeds_limit(limit, removed=29, published=100)
    assert exceeds_limit(limit, removed=30, published=100)
    both = SourceDeletionLimitConfig(max_documents=5, max_share=0.5)
    assert exceeds_limit(both, removed=6, published=100)
    assert exceeds_limit(both, removed=4, published=6)
    assert not exceeds_limit(both, removed=5, published=10)


@pytest.mark.parametrize(
    "limit",
    [
        {},
        {"max_documents": 0},
        {"max_documents": True},
        {"max_documents": "5"},
        {"max_share": 0},
        {"max_share": 1.0},
        {"max_share": 25},
        {"max_rows": 5},
    ],
)
def test_a_limit_that_could_not_mean_anything_is_rejected(limit: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        SourceDeletionLimitConfig.model_validate(limit)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"materialization": "full"}, "requires `materialization: incremental`"),
        ({"on_source_deletion": "guard"}, "does not apply with on_source_deletion: guard"),
    ],
)
def test_a_limit_where_it_cannot_apply_is_rejected(change: dict[str, str], message: str) -> None:
    extraction: dict[str, Any] = {"source_deletion_limit": {"max_documents": 5}}
    if "on_source_deletion" in change:
        extraction.update(change)
    with pytest.raises(ValidationError, match=message):
        ModelConfig.model_validate(
            {
                "name": "m",
                "source": "ref('s')",
                "extraction": extraction,
                "materialization": change.get("materialization", "incremental"),
            }
        )


# ─── plan ───────────────────────────────────────────────────────────────────


def test_plan_reports_a_missing_folder_as_the_run_would(project: Path) -> None:
    run_project(project)
    (project / "data" / "second").rename(project / "data" / "moved")
    (refusal,) = plan_project(project).source_refusals
    with pytest.raises(SourceRootUnavailable) as error:
        run_project(project)
    assert isinstance(refusal.error, SourceRootUnavailable)
    assert refusal.error.code == error.value.code
    assert str(refusal.error) in str(error.value)
    assert plan_project(project, select="first").source_refusals == ()


@pytest.mark.parametrize(
    "policy", ["source_deletion_limit: {max_documents: 3}", "on_source_deletion: guard"]
)
def test_plan_reports_the_refusal_and_approval_of_a_deletion(project: Path, policy: str) -> None:
    _write_models(project, second=policy)
    run_project(project)
    _remove_docs(project, "second", 4)
    plan = plan_project(project)
    assert plan.listed_sources == ("second_docs",)
    (refusal,) = plan.source_refusals
    with pytest.raises(SourceDeletionRefused) as error:
        run_project(project)
    assert str(refusal.error) in str(error.value)
    run_project(project, deletion_approvals={"second": _token(str(refusal.error), "second")})
    assert _count(project, "second") == 6


def _json(project: Path, command: str) -> dict[str, Any]:
    result = CliRunner().invoke(cli, ["--project-dir", str(project), command, "--json"])
    assert result.exit_code == (0 if command == "plan" else 1), result.output
    return json.loads(result.stdout)


def _as_the_build(refusal: dict[str, Any], build: dict[str, Any]) -> None:
    """A plan's entry says what the build then ends as."""
    metadata = build["metadata"]
    assert refusal["outcome"] == metadata["outcome"]
    for key in ("code", "retryable", "action"):
        assert refusal[key] == metadata["error"][key]
    assert refusal["message"] in metadata["error"]["message"]


def test_plan_json_lists_a_missing_source(project: Path) -> None:
    """It said `success` and nothing else (issue #1139). The plan was made, so it
    still succeeds; `refusals` says that a run would not."""
    run_project(project)
    assert _json(project, "plan")["refusals"] == []
    (project / "data" / "second").rename(project / "data" / "moved")

    payload = _json(project, "plan")

    assert payload["metadata"]["schema_version"] == 5
    assert payload["metadata"]["outcome"] == "success"
    assert payload["metadata"]["error"] is None
    (refusal,) = payload["refusals"]
    assert refusal["code"] == "source_root_missing"
    assert refusal["source"] == "second_docs"
    assert refusal["models"] == ["second", "copy"]  # both extract from it
    _as_the_build(refusal, _json(project, "build"))


def test_plan_json_lists_each_deletion_over_its_limit(project: Path) -> None:
    limit = "source_deletion_limit: {max_documents: 3}"
    _write_models(project, first=limit, second=limit)
    run_project(project)
    _remove_docs(project, "first", 4)
    _remove_docs(project, "second", 3)

    (refusal,) = _json(project, "plan")["refusals"]

    assert refusal["code"] == "source_deletion_refused"
    assert refusal["outcome"] == "needs_approval"
    assert (refusal["source"], refusal["models"]) == ("first_docs", ["first"])
    _as_the_build(refusal, _json(project, "build"))
    (project / "data" / "second" / "d3.json").unlink()
    assert [r["models"] for r in _json(project, "plan")["refusals"]] == [["first"], ["second"]]


def test_plan_json_keeps_a_source_error_that_is_not_stels_own_words_out(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*_args: object, **_kwargs: object) -> None:
        raise SourceError("provider said: raw text sk-1")

    monkeypatch.setattr(LocalDocumentSource, "check_root", refuse)
    result = CliRunner().invoke(cli, ["--project-dir", str(project), "plan", "--json"])
    assert result.exit_code == 0, result.output
    refusals = json.loads(result.stdout)["refusals"]
    assert [refusal["outcome"] for refusal in refusals] == ["failed", "failed"]
    assert "raw text" not in result.stdout
    assert "raw text" in result.stderr


def test_a_plan_that_was_not_made_does_not_say_nothing_would_refuse(project: Path) -> None:
    args = ["--project-dir", str(project), "plan", "--json", "--select", "nothing_like_it"]
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 2
    assert json.loads(result.stdout)["refusals"] is None


def test_plan_does_not_list_a_source_no_limit_asks_about(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("plan listed a source")

    monkeypatch.setattr(LocalDocumentSource, "discover", forbidden)
    assert plan_project(project).source_refusals == ()


def test_plan_pending_reads_no_source_and_so_neither_deletes_nor_refuses(
    rag_project: Path,
) -> None:
    run_project(rag_project)
    before = _tables(rag_project)
    (rag_project / "documents").rename(rag_project / "moved")
    result = CliRunner().invoke(cli, ["--project-dir", str(rag_project), "plan", "--pending"])
    assert result.exit_code == 0, result.output
    assert _tables(rag_project) == before
