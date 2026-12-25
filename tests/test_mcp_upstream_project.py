"""A real project whose target names an `mcp-upstream` (issue #1016, ADR-0082).

`test_mcp_upstream.py` covers the seam's parts. This covers what only a built
project shows: that the block reaches the server from `profiles.yml`, that the
CLI refuses the two wrong setups before it serves, and that neither the token
nor its variable's name is written anywhere a run writes.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest

pytest.importorskip("fastmcp")

from click.testing import CliRunner

from stel.cli import cli
from stel.mcp_server.authorization import Principal, StaticPrincipalResolver
from stel.mcp_server.contracts import (
    GetSharingPolicyRequest,
    ListContextModelsRequest,
    MCPErrorCode,
)
from stel.mcp_server.service import ContextService
from tests.support_group_context import GROUP_TOKEN, ScriptedServer

# Runs a whole project, so it belongs to the `e2e` tier (issue #518).
pytestmark = pytest.mark.e2e

TOKEN_ENV = "DISTINCTIVE_GROUP_TOKEN_NAME"


def _stel(project: Path, *arguments: str) -> tuple[int, str]:
    result = CliRunner().invoke(cli, ["--project-dir", str(project), *arguments])
    return result.exit_code, result.output


@pytest.fixture(scope="module")
def personal(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, str]:
    """The personal template with an upstream nothing listens on, built with
    every command that writes an artifact. Yields it and all they printed."""
    unused = ScriptedServer()
    unused.close()
    runner = CliRunner()
    with runner.isolated_filesystem(temp_dir=tmp_path_factory.mktemp("upstream")) as cwd:
        assert runner.invoke(cli, ["init", "mine", "--template", "personal"]).exit_code == 0
        project = Path(cwd) / "mine"
    profiles = project / "profiles.yml"
    text = profiles.read_text(encoding="utf-8")
    marker = "      retrieval:\n"
    assert text.count(marker) == 1
    block = (
        "      mcp-upstream:\n"
        f"        url: {unused.url}\n"
        f"        token_env: {TOKEN_ENV}\n"
    )
    profiles.write_text(text.replace(marker, block + marker), encoding="utf-8")
    printed = ""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv(TOKEN_ENV, GROUP_TOKEN)
        for command in (["compile"], ["plan"], ["build", "-v"], ["docs", "generate"]):
            code, output = _stel(project, *command)
            assert code == 0, output
            printed += output
    return project, printed


def test_no_artifact_or_log_line_names_the_token_or_its_variable(
    personal: tuple[Path, str],
) -> None:
    project, printed = personal
    written = [path for path in (project / "target").rglob("*") if path.is_file()]

    assert {"manifest.json", "run_results.json"} <= {path.name for path in written}
    for secret in (TOKEN_ENV, GROUP_TOKEN):
        assert secret not in printed
        for path in written:
            assert secret.encode() not in path.read_bytes(), path


def test_the_server_reads_its_upstream_from_the_profile(
    personal: tuple[Path, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no network the personal catalog still answers, and says what is
    missing rather than looking complete."""
    monkeypatch.setenv(TOKEN_ENV, GROUP_TOKEN)
    service = ContextService.from_project(
        personal[0],
        principal_resolver=StaticPrincipalResolver(
            Principal(subject_id="me", tenant_id="personal")
        ),
    )
    try:
        response = service.list_context_models(ListContextModelsRequest())
    finally:
        service.close()

    assert response.error is None
    assert [(model.scope, model.name) for model in response.models] == [
        ("personal", "notes_search")
    ]
    own, group = response.scopes
    assert (own.scope, own.status) == ("personal", "answered")
    assert (group.scope, group.status) == ("group", "missing")
    assert group.error is not None
    assert group.error.code is MCPErrorCode.CAPABILITY_UNAVAILABLE


@pytest.mark.parametrize("is_personal", [True, False], ids=["personal", "group"])
def test_a_server_serves_the_policy_of_a_groups_project_only(
    personal: tuple[Path, str], tmp_path: Path, is_personal: bool
) -> None:
    """The same file is the org's rules in one and the person's own in the
    other, which are nobody else's to read (issue #1070). It is read once, when
    the server starts."""
    project = tmp_path / "project"
    shutil.copytree(personal[0], project)
    config = project / "stel_project.yml"
    text = config.read_text(encoding="utf-8")
    assert text.count("personal: true") == 1
    if not is_personal:
        config.write_text(text.replace("personal: true", "personal: false"), encoding="utf-8")
    policy = project / "sharing.yml"
    policy.write_text("version: sharing_policy/v1\nrules: []\n", encoding="utf-8")
    service = ContextService.from_project(
        project,
        principal_resolver=StaticPrincipalResolver(
            Principal(subject_id="me", tenant_id="personal")
        ),
    )
    try:
        policy.unlink()
        response = service.get_sharing_policy(GetSharingPolicyRequest())
    finally:
        service.close()

    assert response.error is None
    assert response.problem == ("missing" if is_personal else None)
    assert response.policy == (
        None if is_personal else {"version": "sharing_policy/v1", "rules": []}
    )


@pytest.mark.parametrize(
    ("flags", "reason"),
    [
        (["--timeout-seconds", "10"], "must be less than the server's --timeout-seconds"),
        (
            ["--transport", "streamable-http", "--trust-proxy-principal-headers"],
            "cannot serve: its one token",
        ),
    ],
    ids=["slower-than-the-server", "network-transport"],
)
def test_the_cli_refuses_a_wrong_setup_before_it_serves(
    personal: tuple[Path, str], flags: list[str], reason: str
) -> None:
    code, output = _stel(personal[0], "mcp", "serve", *flags)

    assert code == 2, output
    assert reason in " ".join(output.split())
    assert TOKEN_ENV not in output
