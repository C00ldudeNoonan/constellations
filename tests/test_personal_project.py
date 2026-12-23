"""`personal: true` refuses a shared warehouse or store before stel touches one.

Issue #1037 (ALE-1146), ADR-0085. A personal project's isolation was a
convention: nothing stopped its profile from naming MotherDuck or BigQuery,
which publishes private notes into a shared warehouse. These tests pin that
the declaration is enforced at profile resolution, with a `ConfigError`, and
before source discovery, credential lookup, adapter or store construction.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

import stel.adapters
import stel.retrieval
import stel.retrieval.registry
import stel.runner
from stel.cli import cli
from stel.config.loader import ConfigError, load_project
from stel.credentials import CredentialReference
from stel.profile import PersonalProjectError, ProfileError, resolve_profile
from stel.retrieval.base import RetrievalStoreConfig

NAME = "notes"
TOKEN_ENV = "DISTINCTIVE_PERSONAL_TOKEN_REFERENCE"
LOCAL_FILE = "./target/personal.duckdb"


def _project(tmp_path: Path, *, personal: bool, store: str | None, warehouse: str) -> Path:
    lines = [f"name: {NAME}", 'version: "0.1.0"', f"profile: {NAME}"]
    if personal:
        lines.append("personal: true")
    (tmp_path / "stel_project.yml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (tmp_path / "sources").mkdir()
    (tmp_path / "sources" / "notes.yml").write_text(
        "sources:\n  - name: notes\n    path: ./notes\n    file_pattern: '*.md'\n",
        encoding="utf-8",
    )
    (tmp_path / "notes").mkdir()
    (tmp_path / "notes" / "a.md").write_text("# a\n\nprivate\n", encoding="utf-8")
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "raw_notes.yml").write_text(
        "models:\n  - name: raw_notes\n    source: ref('notes')\n"
        "    extraction:\n      backend: markdown\n",
        encoding="utf-8",
    )
    body = [f"{NAME}:", "  target: dev", "  outputs:", "    dev:", warehouse]
    if store is not None:
        body.append(store)
    (tmp_path / "profiles.yml").write_text("\n".join(body) + "\n", encoding="utf-8")
    return tmp_path


LOCAL_WAREHOUSE = (
    "      warehouse:\n"
    "        type: duckdb\n"
    f"        path: {LOCAL_FILE}\n"
    f"        schema: {NAME}"
)
MOTHERDUCK_WAREHOUSE = (
    "      warehouse:\n"
    "        type: duckdb\n"
    "        path: md:distinctive_group_db\n"
    f"        token: \"{{{{ env_var('{TOKEN_ENV}') }}}}\"\n"
    f"        schema: {NAME}"
)
BIGQUERY_WAREHOUSE = (
    "      warehouse:\n"
    "        type: bigquery\n"
    "        project: distinctive-group-project\n"
    f"        dataset: {NAME}\n"
    f"        refresh_token: \"{{{{ env_var('{TOKEN_ENV}') }}}}\"\n"
    "        client_id: public-client-id\n"
    f"        client_secret: \"{{{{ env_var('{TOKEN_ENV}') }}}}\"\n"
    "        token_uri: https://oauth2.googleapis.com/token"
)


def _stores(**stores: str) -> str:
    lines = ["      retrieval:", "        default: local", "        stores:"]
    lines.append("          local:\n            type: duckdb\n" f"            path: {LOCAL_FILE}")
    for alias, block in stores.items():
        lines.append(f"          {alias}:\n{block}")
    return "\n".join(lines)


LANCE_ON_OBJECT_STORE = (
    "            type: lancedb\n            path: s3://distinctive-group-bucket/index"
)
LANCE_MIRRORED_TO_OBJECT_STORE = (
    "            type: lancedb\n"
    "            path: ./target/lance\n"
    "            mirror: gs://distinctive-group-bucket/mirror"
)


@pytest.fixture
def untouchable(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail the test if anything past profile resolution runs.

    Doubles over the seams a run reaches next -- adapter and store
    construction, source discovery, credential lookup -- so a check that moved
    after any of them fails here rather than passing on a refusal raised late.
    """

    def touched(what: str) -> Any:
        def fail(*_args: object, **_kwargs: object) -> None:
            pytest.fail(f"{what} ran before the personal check refused the target")

        return fail

    monkeypatch.setattr(stel.adapters, "create_adapter", touched("create_adapter"))
    monkeypatch.setattr(stel.runner, "create_adapter", touched("create_adapter"))
    monkeypatch.setattr(stel.retrieval, "create_store", touched("create_store"))
    monkeypatch.setattr(stel.retrieval.registry, "create_store", touched("create_store"))
    monkeypatch.setattr(stel.runner, "get_document_source", touched("source discovery"))
    monkeypatch.setattr(CredentialReference, "resolve", touched("credential resolution"))
    monkeypatch.delenv(TOKEN_ENV, raising=False)


SHARED_TARGETS = [
    pytest.param(MOTHERDUCK_WAREHOUSE, None, "MotherDuck", id="motherduck-warehouse"),
    pytest.param(BIGQUERY_WAREHOUSE, None, "'bigquery' warehouse", id="bigquery-warehouse"),
    pytest.param(
        LOCAL_WAREHOUSE,
        _stores(group=LANCE_ON_OBJECT_STORE),
        "store 'group' (type 'lancedb')",
        id="lancedb-on-object-store",
    ),
    pytest.param(
        LOCAL_WAREHOUSE,
        _stores(copy=LANCE_MIRRORED_TO_OBJECT_STORE),
        "store 'copy' (type 'lancedb')",
        id="lancedb-mirror-on-object-store",
    ),
]


@pytest.mark.usefixtures("untouchable")
@pytest.mark.parametrize(("warehouse", "store", "names"), SHARED_TARGETS)
def test_a_personal_project_refuses_a_shared_target_before_touching_it(
    tmp_path: Path, warehouse: str, store: str | None, names: str
) -> None:
    project_dir = _project(tmp_path, personal=True, store=store, warehouse=warehouse)
    project, _, _ = load_project(project_dir)

    with pytest.raises(ConfigError) as caught:
        resolve_profile(project, project_dir)

    message = str(caught.value)
    assert isinstance(caught.value, PersonalProjectError)
    # Every caller of resolve_profile already reports a ProfileError as a
    # configuration failure; this one must not escape them as a traceback.
    assert isinstance(caught.value, ProfileError)
    assert "personal: true" in message
    assert "target 'dev'" in message
    assert names in message
    # Names the setting and the target, never a location or a credential.
    assert TOKEN_ENV not in message
    assert "distinctive" not in message


@pytest.mark.usefixtures("untouchable")
@pytest.mark.parametrize("command", [["compile"], ["run"]])
def test_compile_and_run_refuse_it_as_a_config_error(tmp_path: Path, command: list[str]) -> None:
    project_dir = _project(tmp_path, personal=True, store=None, warehouse=MOTHERDUCK_WAREHOUSE)

    result = CliRunner().invoke(cli, ["--project-dir", str(project_dir), *command])

    assert result.exit_code == 2, result.output
    assert result.exception is None or isinstance(result.exception, SystemExit), (
        result.exception
    )
    assert "declares `personal: true`" in result.output
    assert "distinctive" not in result.output
    assert not (project_dir / "target" / "personal.duckdb").exists()


def test_a_personal_project_on_a_local_file_and_local_stores_resolves(tmp_path: Path) -> None:
    lance_mirrored_locally = (
        "            type: lancedb\n"
        "            path: ./target/lance\n"
        "            mirror: ./backup/lance"
    )
    project_dir = _project(
        tmp_path,
        personal=True,
        store=_stores(lance=lance_mirrored_locally),
        warehouse=LOCAL_WAREHOUSE,
    )
    project, _, _ = load_project(project_dir)

    resolved = resolve_profile(project, project_dir)

    assert resolved.warehouse.local_path() == (project_dir / LOCAL_FILE).resolve()
    assert resolved.retrieval is not None
    assert sorted(resolved.retrieval.stores) == ["lance", "local"]


def test_a_personal_project_with_an_inline_motherduck_block_is_refused(tmp_path: Path) -> None:
    """The no-profile path resolves a warehouse too, so it is checked too."""
    (tmp_path / "stel_project.yml").write_text(
        f"name: {NAME}\npersonal: true\nduckdb:\n  path: md:distinctive_group_db\n",
        encoding="utf-8",
    )
    project, _, _ = load_project(tmp_path)

    with pytest.raises(PersonalProjectError, match="inline `duckdb:` block"):
        resolve_profile(project, tmp_path)


@pytest.mark.parametrize("warehouse", [MOTHERDUCK_WAREHOUSE, BIGQUERY_WAREHOUSE])
def test_a_project_without_the_declaration_is_unaffected(
    tmp_path: Path, warehouse: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(TOKEN_ENV, raising=False)
    project_dir = _project(
        tmp_path, personal=False, store=_stores(group=LANCE_ON_OBJECT_STORE), warehouse=warehouse
    )
    project, _, _ = load_project(project_dir)

    resolved = resolve_profile(project, project_dir)

    assert resolved.warehouse.local_path() is None


def test_a_store_type_that_does_not_say_it_is_local_counts_as_shared() -> None:
    """A third-party store fails closed: a personal project refuses it."""
    assert RetrievalStoreConfig(type="someone-elses-store").is_local() is False
