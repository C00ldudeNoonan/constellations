"""MotherDuck as a DuckDB deployment mode (issue #186).

MotherDuck reuses the DuckDB adapter and its capability contract; only the
connection differs (`md:` URI + a protected token). These tests pin the config
surface, the credential protection (no token in repr/serialization/manifest),
and that the token is revealed only into the native connection. A
credential-gated integration test exercises a real round-trip when
`MOTHERDUCK_TOKEN` is present.
"""

from __future__ import annotations

import os
from pathlib import Path

import duckdb
import pytest
from click.testing import CliRunner, Result

from stel.adapters import AdapterError, create_adapter, parse_warehouse_config
from stel.adapters.duckdb import DuckDBAdapter, DuckDBWarehouseConfig
from stel.cli import cli
from stel.credentials import CredentialReference


def _md_config(**overrides: object) -> DuckDBWarehouseConfig:
    raw: dict[str, object] = {
        "type": "duckdb",
        "schema": "analytics",
        "path": "md:economic_data",
        "token": "{{ env_var('MOTHERDUCK_TOKEN') }}",
    }
    raw.update(overrides)
    cfg = parse_warehouse_config(raw)
    assert isinstance(cfg, DuckDBWarehouseConfig)
    return cfg


# ─── config surface ─────────────────────────────────────────────────────────


def test_md_path_is_motherduck_and_reports_remote_shape() -> None:
    cfg = _md_config()
    assert cfg.is_motherduck
    assert cfg.storage_location() == "md:economic_data"
    assert cfg.catalog_name() == "economic_data"
    assert cfg.local_path() is None
    assert isinstance(cfg.token, CredentialReference)


def test_bare_md_uses_account_default_database() -> None:
    cfg = _md_config(path="md:")
    assert cfg.is_motherduck
    assert cfg.catalog_name() == "my_db"


def test_md_query_params_are_stripped_from_catalog_name() -> None:
    cfg = _md_config(path="md:economic_data?attach_mode=single")
    assert cfg.catalog_name() == "economic_data"


def test_local_path_is_not_motherduck() -> None:
    cfg = parse_warehouse_config({"type": "duckdb", "path": "./target/x.duckdb"})
    assert isinstance(cfg, DuckDBWarehouseConfig)
    assert not cfg.is_motherduck
    assert cfg.local_path() is not None


# ─── credential protection ──────────────────────────────────────────────────


def test_token_never_appears_in_repr_or_serialization() -> None:
    cfg = _md_config()
    assert "MOTHERDUCK_TOKEN" not in repr(cfg)
    dumped = cfg.model_dump()
    assert "token" not in dumped
    # storage_location / catalog_name feed the manifest target block; neither
    # carries the secret.
    assert "token" not in cfg.storage_location().lower()


def test_literal_token_is_rejected() -> None:
    with pytest.raises(AdapterError):
        parse_warehouse_config(
            {"type": "duckdb", "path": "md:x", "token": "literal-secret"}
        )


@pytest.mark.parametrize(
    "path",
    [
        "md:db?motherduck_token=sk-secret",
        "md:db?MOTHERDUCK_TOKEN=sk-secret",
        "md:db?attach_mode=single&token=sk-secret",
        "md:?motherduck_token=sk-secret",
    ],
)
def test_credential_bearing_uri_params_are_rejected(path: str) -> None:
    # storage_location() is written into manifest.json target blocks, so a
    # token smuggled into the URI query string would leak past the protected
    # `token:` field (codex P1 on #213).
    with pytest.raises(AdapterError, match="query string"):
        parse_warehouse_config({"type": "duckdb", "path": path})


def test_non_credential_uri_params_remain_allowed() -> None:
    cfg = _md_config(path="md:economic_data?attach_mode=single", token=None)
    assert cfg.is_motherduck
    assert cfg.catalog_name() == "economic_data"


def test_token_requires_a_motherduck_path() -> None:
    with pytest.raises(AdapterError):
        parse_warehouse_config(
            {
                "type": "duckdb",
                "path": "./local.duckdb",
                "token": "{{ env_var('MOTHERDUCK_TOKEN') }}",
            }
        )


# ─── connection (deterministic fake) ────────────────────────────────────────


class _FakeResult:
    def fetchone(self) -> tuple[str]:
        return ("economic_data",)


class _FakeConnection:
    def execute(self, _sql: str) -> _FakeResult:
        return _FakeResult()


def test_connect_passes_md_uri_and_reveals_token_only_into_native_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MOTHERDUCK_TOKEN", "sk-motherduck-secret")
    captured: dict[str, object] = {}

    def fake_connect(target: str, **kwargs: object) -> _FakeConnection:
        captured["target"] = target
        captured["kwargs"] = kwargs
        return _FakeConnection()

    monkeypatch.setattr("stel.adapters.duckdb.duckdb.connect", fake_connect)

    adapter = DuckDBAdapter(_md_config())
    adapter._connect()

    assert captured["target"] == "md:economic_data"
    assert captured["kwargs"] == {
        "config": {"motherduck_token": "sk-motherduck-secret"}
    }


def test_connect_without_token_lets_duckdb_read_its_own_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def fake_connect(target: str, **kwargs: object) -> _FakeConnection:
        captured["target"] = target
        captured["kwargs"] = kwargs
        return _FakeConnection()

    monkeypatch.setattr("stel.adapters.duckdb.duckdb.connect", fake_connect)

    adapter = DuckDBAdapter(_md_config(token=None))
    adapter._connect()

    assert captured["target"] == "md:economic_data"
    # No config passed — MotherDuck falls back to its own motherduck_token env.
    assert captured["kwargs"] == {}


# The native text a failed MotherDuck connection might carry: the database
# name, account detail and a fragment of the token. None of it may reach the
# user, the logs or the exception chain (#1005).
_NATIVE_MOTHERDUCK_TEXT = (
    "IO Error: Failed to attach 'economic_data' for account acct-7731: "
    "invalid token sk-motherduck-secret"
)
_NATIVE_FRAGMENTS = ("economic_data", "acct-7731", "sk-motherduck-secret", "IO Error")


def _refusing_connect(captured: dict[str, object]) -> object:
    def fake_connect(target: str, **kwargs: object) -> _FakeConnection:
        captured["kwargs"] = kwargs
        raise duckdb.IOException(_NATIVE_MOTHERDUCK_TEXT)

    return fake_connect


def _exception_chain(error: BaseException) -> list[BaseException]:
    seen: list[BaseException] = []
    pending: list[BaseException] = [error]
    while pending:
        current = pending.pop()
        if any(current is s for s in seen):
            continue
        seen.append(current)
        pending.extend(e for e in (current.__cause__, current.__context__) if e is not None)
    return seen


@pytest.mark.parametrize("token", ["{{ env_var('MOTHERDUCK_TOKEN') }}", None])
def test_a_failed_motherduck_connection_is_a_sanitized_stel_error(
    monkeypatch: pytest.MonkeyPatch, token: str | None
) -> None:
    """Issue #1005 (ALE-1171): `duckdb.connect` on `md:` used to raise raw.

    Both calls -- with a configured token and without one -- go through the
    sanitizing boundary. The message has its own code, does not reuse the
    local-file wording, and nothing native survives in `__cause__` or
    `__context__`.
    """
    monkeypatch.setenv("MOTHERDUCK_TOKEN", "sk-motherduck-secret")
    captured: dict[str, object] = {}
    monkeypatch.setattr("stel.adapters.duckdb.duckdb.connect", _refusing_connect(captured))

    adapter = DuckDBAdapter(_md_config(token=token))
    with pytest.raises(AdapterError) as excinfo:
        adapter._connect()

    # The stub was reached through the branch under test.
    revealed = {"config": {"motherduck_token": "sk-motherduck-secret"}}
    expected_kwargs = {} if token is None else revealed
    assert captured["kwargs"] == expected_kwargs
    message = str(excinfo.value)
    assert "code=motherduck_connect_failed" in message
    assert "token" in message and "database" in message and "network" in message
    # The local-file wording (#996) talks about a file path and a holder.
    assert "another process" not in message and "database file" not in message
    assert "MOTHERDUCK_TOKEN" not in message and "motherduck_token" not in message
    chain = _exception_chain(excinfo.value)
    assert not any(isinstance(e, duckdb.Error) for e in chain)
    for link in chain:
        for fragment in _NATIVE_FRAGMENTS:
            assert fragment not in str(link)


def test_a_failed_motherduck_connection_exits_without_a_traceback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #1005: the CLI reports the stel error, not DuckDB's traceback."""
    monkeypatch.setenv("MOTHERDUCK_TOKEN", "sk-motherduck-secret")
    monkeypatch.setattr("stel.adapters.duckdb.duckdb.connect", _refusing_connect({}))
    (tmp_path / "stel_project.yml").write_text(
        "name: md\nprofile: md\n", encoding="utf-8"
    )
    (tmp_path / "profiles.yml").write_text(
        "md:\n  target: prod\n  outputs:\n    prod:\n      warehouse:\n"
        "        type: duckdb\n        path: md:economic_data\n"
        "        token: \"{{ env_var('MOTHERDUCK_TOKEN') }}\"\n",
        encoding="utf-8",
    )
    result = CliRunner().invoke(
        cli,
        ["show", "anything", "--project-dir", str(tmp_path), "--profiles-dir", str(tmp_path)],
    )

    assert result.exit_code == 1, result.output
    assert "code=motherduck_connect_failed" in result.output
    assert "Traceback" not in result.output
    assert not isinstance(result.exception, duckdb.Error)
    for fragment in _NATIVE_FRAGMENTS:
        assert fragment not in result.output


# ─── credential-gated integration ───────────────────────────────────────────


# --- writer coordination (#920, ADR-0074) -----------------------------------


def _writer_claim_cli(tmp_path: Path, path: str, *words: str) -> Result:
    (tmp_path / "stel_project.yml").write_text(
        "name: claim\nprofile: claim\n", encoding="utf-8"
    )
    (tmp_path / "profiles.yml").write_text(
        "claim:\n  target: prod\n  outputs:\n    prod:\n      warehouse:\n"
        f"        type: duckdb\n        path: {path}\n",
        encoding="utf-8",
    )
    args = ["writer-claim", "--project-dir", str(tmp_path), "--profiles-dir", str(tmp_path)]
    return CliRunner().invoke(cli, [*args, *words])


def test_writer_claim_cli_says_motherduck_has_no_claim(tmp_path: Path) -> None:
    """#920: `md:` has no claim, and the refusal must not just say "BigQuery"."""
    result = _writer_claim_cli(tmp_path, "md:economic_data", "status")
    assert result.exit_code != 0
    assert "MotherDuck" in result.output and "one" in result.output
    local = _writer_claim_cli(tmp_path, "./target/x.duckdb", "status")
    assert local.exit_code != 0
    assert "MotherDuck" not in local.output
    assert "requires a BigQuery target" in local.output


def test_motherduck_writer_claim_is_a_no_op_that_runs_no_sql() -> None:
    """#920: the claim is documented as absent, so it must not touch the warehouse."""
    adapter = create_adapter(_md_config())
    assert isinstance(adapter, DuckDBAdapter)
    with adapter.writer_claim():
        assert adapter._con is None  # nothing connected, no claim table created


@pytest.mark.skipif(
    not os.environ.get("MOTHERDUCK_TOKEN"),
    reason="requires a live MotherDuck token in MOTHERDUCK_TOKEN",
)
def test_motherduck_capability_audit_against_live_service() -> None:
    """Verify the advertised DuckDB capabilities work over MotherDuck (#186).

    Exercises atomic full replace, incremental merge, state storage, bounded
    snapshots, SQL preflight + model materialization, and cleanup in a
    disposable schema, then removes everything it created.
    """
    import polars as pl

    from stel.adapters import StateRecord, StateScope

    database = os.environ.get("STEL_MOTHERDUCK_DATABASE", "md:")
    cfg = parse_warehouse_config(
        {
            "type": "duckdb",
            "schema": "stel_ci_motherduck",
            "path": database,
            "token": "{{ env_var('MOTHERDUCK_TOKEN') }}",
        }
    )
    with create_adapter(cfg) as adapter:
        try:
            # atomic full replace
            adapter.materialize_full("md_probe", pl.DataFrame({"id": ["a", "b", "c"]}))
            assert adapter.row_count("md_probe") == 3
            adapter.materialize_full("md_probe", pl.DataFrame({"id": ["a"]}))
            assert adapter.row_count("md_probe") == 1

            # incremental keyed merge
            adapter.materialize_full("md_inc", pl.DataFrame({"id": ["a", "b"], "v": [1, 2]}))
            adapter.materialize_incremental(
                "md_inc",
                pl.DataFrame({"id": ["b", "c"], "v": [20, 30]}),
                key_col="id",
                on_schema_change="append_new_columns",
            )
            merged = {
                r["id"]: r["v"]
                for r in adapter.read_table("md_inc").iter_rows(named=True)
            }
            assert merged == {"a": 1, "b": 20, "c": 30}

            # state storage
            scope = StateScope("md_model")
            adapter.upsert_state(
                scope, [StateRecord("k1", "fp1", "cv1"), StateRecord("k2", "fp2", "cv1")]
            )
            assert set(adapter.fetch_state(scope)) == {"k1", "k2"}

            # bounded snapshot
            with adapter.table_snapshot("md_probe", batch_size=1) as snap:
                assert sum(b.num_rows for b in snap) == 1

            # SQL preflight + model materialization
            assert any(c.name == "x" for c in adapter.dry_run_sql("SELECT 1 AS x").columns)
            adapter.materialize_sql_full(
                "md_sql", "SELECT id FROM " + adapter.table_ref("md_probe")
            )
            assert adapter.row_count("md_sql") == 1
        finally:
            for table in ("md_probe", "md_inc", "md_sql"):
                adapter.drop_table(table)
            adapter.delete_state(StateScope("md_model"), ["k1", "k2"])
