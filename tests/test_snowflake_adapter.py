"""Snowflake adapter skeleton (ALE-992, ADR-0075): registered, not yet usable.

Configuration, credentials and connector construction run against a fake
connector, so the default suite needs no Snowflake account and no
`snowflake-connector-python` behaviour beyond import. What these tests defend:
the adapter declares nothing, no secret or credential variable name reaches a
repr, dump, error or log, password and MFA are refused, a browser sign-in
never starts where nobody can complete it, and the connector is never handed
anything that lets it pick a host other than the profile's account.
"""
from __future__ import annotations

import json
import logging
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from stel.adapters import adapter_capabilities, create_adapter, list_adapter_types
from stel.adapters import snowflake as snowflake_module
from stel.adapters.base import (
    OPERATOR_IDENTITY,
    AdapterCapabilityError,
    AdapterError,
    StateScope,
    WarehouseIdentity,
)
from stel.adapters.registry import (
    adapter_supports_identity_scoped_connection,
    parse_warehouse_config,
)
from stel.adapters.snowflake import (
    SnowflakeAdapter,
    SnowflakeWarehouseConfig,
    build_query_tag,
)
from stel.compiler import validate_warehouse_capabilities
from stel.config import ConfigError
from stel.config.model import ModelConfig
from stel.credentials import CredentialReference
from stel.interactive_auth import refuse_interactive_auth

ENV_NAME = "DISTINCTIVE_SNOWFLAKE_SECRET_VARIABLE"
SECRET = "distinctive-snowflake-secret-value"


def _ref(name: str = ENV_NAME) -> str:
    return f"{{{{ env_var('{name}') }}}}"


def _raw(**extra: Any) -> dict[str, Any]:
    return {
        "type": "snowflake",
        "account": "myorg-myaccount",
        "user": "STEL_SERVICE",
        "database": "ANALYTICS",
        **extra,
    }


def _config(**extra: Any) -> SnowflakeWarehouseConfig:
    config = parse_warehouse_config(_raw(**extra))
    assert isinstance(config, SnowflakeWarehouseConfig)
    return config


def _adapter(project_dir: Path | None = None, **extra: Any) -> SnowflakeAdapter:
    adapter = create_adapter(_config(**extra), project_dir=project_dir)
    assert isinstance(adapter, SnowflakeAdapter)
    return adapter


class _FakeConnector:
    """Same call shape as `snowflake.connector`: `connect(**kwargs)`."""

    def __init__(self, *, error: Exception | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self._error = error

    def connect(self, **kwargs: Any) -> object:
        self.calls.append(kwargs)
        if self._error is not None:
            raise self._error
        return object()


def _install(monkeypatch: pytest.MonkeyPatch, connector: _FakeConnector) -> None:
    monkeypatch.setattr(snowflake_module, "_snowflake_connector", lambda: connector)


def _tty(monkeypatch: pytest.MonkeyPatch, *, interactive: bool) -> None:
    class _Stdin:
        def isatty(self) -> bool:
            return interactive

    monkeypatch.setattr(sys, "stdin", _Stdin())


@pytest.fixture(scope="module")
def pem_key() -> str:
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    return key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ).decode("ascii")


# ─── registration and the empty capability set ────────────────────────────


def test_snowflake_is_registered_and_declares_nothing() -> None:
    assert "snowflake" in list_adapter_types()
    assert adapter_capabilities("snowflake") == frozenset()
    assert not SnowflakeAdapter.supports_identity_scoped_connection()
    assert not adapter_supports_identity_scoped_connection("snowflake")


def test_compiler_refuses_a_model_naming_a_missing_capability() -> None:
    model = ModelConfig(name="docs_out", source="ref('docs')", extraction={"backend": "json"})

    with pytest.raises(ConfigError, match=r"cannot execute model.*atomic_full_replace"):
        validate_warehouse_capabilities([model], "snowflake")


def test_a_named_principal_is_refused_not_downgraded_to_the_operator() -> None:
    config = _config(private_key=_ref())

    assert SnowflakeAdapter.config_for_identity(config, OPERATOR_IDENTITY) is config
    with pytest.raises(AdapterCapabilityError, match="named principal"):
        SnowflakeAdapter.config_for_identity(config, WarehouseIdentity(principal="alice"))


def test_every_storage_operation_says_registered_but_not_usable() -> None:
    adapter = _adapter(private_key=_ref())
    scope = StateScope.for_target_descriptor("m", stage="s", descriptor={})

    for call in (
        adapter._connect,
        adapter._ensure_schema,
        adapter.list_all_tables,
        lambda: adapter.fetch_state(scope),
    ):
        with pytest.raises(AdapterCapabilityError, match="registered but not yet usable"):
            call()


def test_opening_the_adapter_never_builds_a_connection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connector = _FakeConnector()
    _install(monkeypatch, connector)

    with pytest.raises(AdapterCapabilityError), _adapter(private_key=_ref()):
        pass

    assert connector.calls == []


def test_importing_the_adapter_does_not_import_the_driver() -> None:
    probe = (
        "import sys, stel.adapters.snowflake; "
        "print(sorted(m for m in sys.modules if m.split('.')[0] == 'snowflake'))"
    )
    completed = subprocess.run(
        [sys.executable, "-I", "-c", probe], check=True, capture_output=True, text=True
    )

    assert completed.stdout.strip() == "[]"


# ─── configuration ────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "extra",
    [
        {"private_key": _ref()},
        {"private_key_path": "./rsa_key.p8"},
        {"token_file_path": "./pat.txt"},
        {"method": "pat", "token": _ref()},
        {"method": "oauth", "token": _ref()},
        {"method": "externalbrowser"},
    ],
    ids=["key", "key-path", "pat-file", "pat", "oauth", "browser"],
)
def test_each_supported_auth_method_validates(extra: dict[str, Any]) -> None:
    assert _config(**extra).method is not None


def test_non_secret_fields_and_schema_aliases() -> None:
    config = _config(private_key=_ref(), schema="docs", warehouse="WH", role="R")

    assert (config.schema_name, config.warehouse, config.role) == ("docs", "WH", "R")
    assert config.catalog_name() == "ANALYTICS"
    assert config.storage_location() == "myorg-myaccount/ANALYTICS.docs"
    assert "schema" in config.model_dump(by_alias=True)


@pytest.mark.parametrize("field_name", ["private_key", "private_key_passphrase", "token"])
def test_a_literal_secret_is_refused_without_echoing_it(field_name: str) -> None:
    extra: dict[str, Any] = {"method": "key-pair", "private_key": _ref()}
    if field_name == "token":
        extra = {"method": "oauth"}
    extra[field_name] = SECRET

    with pytest.raises(AdapterError) as exc_info:
        _config(**extra)

    assert field_name in str(exc_info.value)
    assert SECRET not in str(exc_info.value)


@pytest.mark.parametrize(
    "extra",
    [
        {"password": SECRET},
        {"password": _ref()},
        {"passcode": SECRET},
        {"method": "password"},
        {"method": "mfa"},
        {"authenticator": "username_password_mfa"},
    ],
    ids=["password", "password-ref", "passcode", "method-password", "method-mfa", "authenticator"],
)
def test_password_and_mfa_are_refused_without_echoing_the_value(extra: dict[str, Any]) -> None:
    with pytest.raises(AdapterError) as exc_info:
        _config(private_key=_ref(), **extra)

    assert SECRET not in str(exc_info.value)
    assert ENV_NAME not in str(exc_info.value)
    assert "key-pair" in str(exc_info.value)


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ({}, "set `method:`"),
        ({"token": _ref()}, "may be either"),
        ({"method": "key-pair"}, "requires `private_key` or `private_key_path`"),
        ({"private_key": _ref(), "private_key_path": "k.p8"}, "not both"),
        ({"method": "oauth", "token": _ref(), "token_file_path": "t"}, "does not take"),
        ({"method": "oauth", "token": _ref(), "private_key_passphrase": _ref()}, "does not take"),
        ({"method": "externalbrowser", "token": _ref()}, "does not take"),
        ({"method": "pat", "private_key": _ref()}, "does not take"),
        ({"method": "oauth"}, "requires `token`"),
    ],
    ids=[
        "no-method",
        "ambiguous-token",
        "key-pair-no-key",
        "both-keys",
        "oauth-file",
        "oauth-passphrase",
        "browser-secret",
        "pat-key",
        "oauth-no-token",
    ],
)
def test_inconsistent_auth_fields_are_refused(extra: dict[str, Any], message: str) -> None:
    with pytest.raises(AdapterError, match=message):
        _config(**extra)


@pytest.mark.parametrize(
    "account", ["https://myorg.snowflakecomputing.com", "my org", "a/b", "-x"]
)
def test_an_account_that_is_a_url_or_has_odd_characters_is_refused(account: str) -> None:
    with pytest.raises(AdapterError, match="account"):
        parse_warehouse_config(_raw(account=account, private_key=_ref()))


def test_unknown_fields_are_forbidden() -> None:
    with pytest.raises(AdapterError, match="insecure_mode"):
        _config(private_key=_ref(), insecure_mode=True)


def test_relative_paths_resolve_against_the_project_directory(tmp_path: Path) -> None:
    config = _config(private_key_path="keys/rsa.p8").absolutize(tmp_path)

    assert config.private_key_path == (tmp_path / "keys" / "rsa.p8").resolve()


@pytest.mark.parametrize("field_name", ["private_key_path", "token_file_path"])
def test_a_bare_word_in_a_path_field_is_a_path_not_a_variable(
    field_name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #1003 (ALE-1070): `rsa_key` used to be read as an env-var name.

    A variable of that name is set, so the old reading would have silently
    used its value; only `{{ env_var('NAME') }}` is a reference.
    """
    monkeypatch.setenv("rsa_key", SECRET)
    config = _config(**{field_name: "rsa_key"})

    assert getattr(config.absolutize(tmp_path), field_name) == (tmp_path / "rsa_key").resolve()
    referenced = _config(**{field_name: _ref("rsa_key")})
    assert isinstance(getattr(referenced, field_name), CredentialReference)


# ─── redaction ────────────────────────────────────────────────────────────


def test_no_secret_or_variable_name_reaches_repr_dump_or_validation_errors() -> None:
    raw = _raw(
        private_key=_ref(ENV_NAME + "_KEY"),
        private_key_passphrase=_ref(ENV_NAME + "_PASS"),
    )
    config = parse_warehouse_config(raw)
    assert isinstance(config, SnowflakeWarehouseConfig)

    rendered = "\n".join(
        (
            repr(config),
            str(config),
            repr(config.model_dump()),
            config.model_dump_json(),
            json.dumps(SnowflakeWarehouseConfig.model_json_schema()),
            repr(config.private_key),
            repr(config.private_key_passphrase),
        )
    )
    assert ENV_NAME not in rendered

    with pytest.raises(AdapterError) as exc_info:
        parse_warehouse_config({**raw, "token": _ref(ENV_NAME + "_TOKEN"), "method": "key-pair"})
    assert ENV_NAME not in str(exc_info.value)


def test_direct_validation_error_carries_no_variable_name() -> None:
    from pydantic import ValidationError

    raw = _raw(private_key=_ref(ENV_NAME), token=_ref(ENV_NAME + "_2"), method="key-pair")

    with pytest.raises(ValidationError) as exc_info:
        SnowflakeWarehouseConfig.model_validate(raw)

    error = exc_info.value
    rendered = "\n".join((str(error), repr(error), repr(error.errors()), error.json()))
    assert ENV_NAME not in rendered


def test_building_a_connection_logs_no_secret(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv(ENV_NAME, SECRET)
    _install(monkeypatch, _FakeConnector())
    caplog.set_level(logging.DEBUG)

    _adapter(method="oauth", token=_ref())._make_connection(run_id="r1")

    assert SECRET not in caplog.text
    assert ENV_NAME not in caplog.text


# ─── connector construction ───────────────────────────────────────────────


def test_key_pair_text_key_reaches_the_connector_as_der(
    monkeypatch: pytest.MonkeyPatch, pem_key: str
) -> None:
    connector = _FakeConnector()
    _install(monkeypatch, connector)
    monkeypatch.setenv(ENV_NAME, pem_key.replace("\n", "\\n"))

    _adapter(private_key=_ref(), warehouse="WH", role="R")._make_connection(run_id="run-1")

    (call,) = connector.calls
    assert call["authenticator"] == "SNOWFLAKE_JWT"
    assert isinstance(call["private_key"], bytes)
    assert call["account"] == "myorg-myaccount"
    assert (call["warehouse"], call["role"], call["paramstyle"]) == ("WH", "R", "qmark")
    assert "password" not in call


def test_key_pair_encrypted_key_needs_its_passphrase(
    monkeypatch: pytest.MonkeyPatch, pem_key: str
) -> None:
    key = serialization.load_pem_private_key(pem_key.encode("ascii"), password=None)
    encrypted = key.private_bytes(  # type: ignore[union-attr]
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.BestAvailableEncryption(b"pass-phrase"),
    ).decode("ascii")
    connector = _FakeConnector()
    _install(monkeypatch, connector)
    monkeypatch.setenv(ENV_NAME, encrypted)
    monkeypatch.setenv(ENV_NAME + "_PASS", "pass-phrase")

    _adapter(
        private_key=_ref(), private_key_passphrase=_ref(ENV_NAME + "_PASS")
    )._make_connection(run_id=None)
    assert isinstance(connector.calls[0]["private_key"], bytes)

    monkeypatch.setenv(ENV_NAME + "_PASS", "distinctive-bad-phrase")
    with pytest.raises(AdapterError, match="passphrase") as exc_info:
        _adapter(
            private_key=_ref(), private_key_passphrase=_ref(ENV_NAME + "_PASS")
        )._make_connection(run_id=None)
    assert "distinctive-bad-phrase" not in str(exc_info.value)
    assert ENV_NAME not in str(exc_info.value)


def test_key_pair_file_resolves_against_the_project(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    connector = _FakeConnector()
    _install(monkeypatch, connector)

    _adapter(tmp_path, private_key_path="keys/rsa.p8")._make_connection(run_id=None)

    assert connector.calls[0]["private_key_file"] == str((tmp_path / "keys" / "rsa.p8").resolve())


def test_pat_and_oauth_pass_the_token_with_their_own_authenticator(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    connector = _FakeConnector()
    _install(monkeypatch, connector)
    monkeypatch.setenv(ENV_NAME, SECRET)

    _adapter(method="pat", token=_ref())._make_connection(run_id=None)
    _adapter(method="oauth", token=_ref())._make_connection(run_id=None)
    _adapter(tmp_path, token_file_path="pat.txt")._make_connection(run_id=None)

    pat, oauth, pat_file = connector.calls
    assert (pat["authenticator"], pat["token"]) == ("PROGRAMMATIC_ACCESS_TOKEN", SECRET)
    assert (oauth["authenticator"], oauth["token"]) == ("oauth", SECRET)
    assert pat_file["token_file_path"] == str((tmp_path / "pat.txt").resolve())
    assert "token" not in pat_file


_CONNECTOR_RESOLVED_ARGUMENTS = ("connection_name", "connections_file_path", "host", "server_url")


@pytest.mark.parametrize(
    "extra",
    [
        {"private_key_path": "rsa.p8"},
        {"method": "pat", "token": _ref()},
        {"method": "oauth", "token": _ref()},
        {"method": "externalbrowser"},
    ],
)
def test_the_host_comes_from_the_profile_account_and_nothing_else(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, extra: dict[str, Any]
) -> None:
    """SF-10 (issue #1028): the connector loads connections.toml and its
    `SNOWFLAKE_DEFAULT_CONNECTION_NAME` only for a `connection_name`, a
    `connections_file_path` or a bare `connect()`, so stel never passes one,
    nor a `host` that would outrank `account`, and a profile cannot ask."""
    connector = _FakeConnector()
    _install(monkeypatch, connector)
    _tty(monkeypatch, interactive=True)
    monkeypatch.setenv(ENV_NAME, SECRET)

    _adapter(tmp_path, **extra)._make_connection(run_id=None)

    (call,) = connector.calls
    assert call["account"] == "myorg-myaccount"
    assert [name for name in _CONNECTOR_RESOLVED_ARGUMENTS if name in call] == []
    for name in _CONNECTOR_RESOLVED_ARGUMENTS:
        with pytest.raises(AdapterError, match=name):
            _config(**extra, **{name: "elsewhere.example.com"})


def test_only_a_browser_sign_in_caches_its_token_in_the_os_store(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Set explicitly, not left to the connector's default of caching for every
    method (issue #1028): a key, a PAT or an OAuth token is already a
    credential the operator holds, so nothing more is written for it."""
    connector = _FakeConnector()
    _install(monkeypatch, connector)
    _tty(monkeypatch, interactive=True)
    monkeypatch.setenv(ENV_NAME, SECRET)

    _adapter(method="externalbrowser")._make_connection(run_id=None)
    _adapter(method="oauth", token=_ref())._make_connection(run_id=None)
    _adapter(method="pat", token=_ref())._make_connection(run_id=None)

    browser, oauth, pat = connector.calls
    assert browser["client_store_temporary_credential"] is True
    assert oauth["client_store_temporary_credential"] is False
    assert pat["client_store_temporary_credential"] is False


def test_query_tag_carries_a_run_id_and_nothing_else(monkeypatch: pytest.MonkeyPatch) -> None:
    connector = _FakeConnector()
    _install(monkeypatch, connector)

    monkeypatch.setenv(ENV_NAME, SECRET)
    _adapter(method="oauth", token=_ref())._make_connection(run_id="run-2026_12")

    assert connector.calls[0]["session_parameters"] == {"QUERY_TAG": "stel:run=run-2026_12"}
    assert build_query_tag(None) == "stel"
    for bad in ("select 1; --", "a b", "x" * 65, ""):
        with pytest.raises(AdapterError, match="query tag"):
            build_query_tag(bad)


# ─── sanitized failures ───────────────────────────────────────────────────


def test_driver_failure_text_is_replaced_by_the_class_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(ENV_NAME, SECRET)
    _install(monkeypatch, _FakeConnector(error=RuntimeError(f"bad {SECRET} at myorg-myaccount")))

    with pytest.raises(AdapterError) as exc_info:
        _adapter(method="oauth", token=_ref())._make_connection(run_id=None)

    error = exc_info.value
    cause = error.__cause__
    assert isinstance(cause, AdapterError)
    assert str(cause) == "Native adapter error type: RuntimeError"
    assert error.__context__ is None
    assert cause.__context__ is None
    rendered = repr(error) + str(error) + repr(cause)
    assert SECRET not in rendered
    assert ENV_NAME not in rendered
    assert "myorg-myaccount" not in rendered


def test_an_unset_credential_variable_is_named_by_neither_name_nor_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(ENV_NAME, raising=False)
    _install(monkeypatch, _FakeConnector())

    with pytest.raises(AdapterError) as exc_info:
        _adapter(method="oauth", token=_ref())._make_connection(run_id=None)

    assert ENV_NAME not in str(exc_info.value)
    assert "not set or is empty" in str(exc_info.value)


def test_a_missing_driver_says_how_to_install_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV_NAME, SECRET)
    monkeypatch.setitem(sys.modules, "snowflake.connector", None)

    with pytest.raises(AdapterError, match=r"pip install 'stel\[snowflake\]'"):
        _adapter(method="oauth", token=_ref())._make_connection(run_id=None)


# ─── browser sign-in ──────────────────────────────────────────────────────


def test_externalbrowser_signs_in_only_at_an_interactive_terminal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connector = _FakeConnector()
    _install(monkeypatch, connector)
    _tty(monkeypatch, interactive=True)

    _adapter(method="externalbrowser")._make_connection(run_id=None)

    assert connector.calls[0]["authenticator"] == "externalbrowser"
    assert "token" not in connector.calls[0]


def test_externalbrowser_is_refused_without_a_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    connector = _FakeConnector()
    _install(monkeypatch, connector)
    _tty(monkeypatch, interactive=False)

    with pytest.raises(AdapterError, match="interactive terminal"):
        _adapter(method="externalbrowser")._make_connection(run_id=None)

    assert connector.calls == []


def test_externalbrowser_is_refused_once_serving_has_refused_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connector = _FakeConnector()
    _install(monkeypatch, connector)
    _tty(monkeypatch, interactive=True)
    refuse_interactive_auth()

    with pytest.raises(AdapterError, match="stel mcp serve"):
        _adapter(method="externalbrowser")._make_connection(run_id=None)

    assert connector.calls == []
