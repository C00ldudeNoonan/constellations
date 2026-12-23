"""The agent-context tutorial runs, step by step, as written (ALE-1158, #995).

`docs/tutorials/documents-to-agent-context.md` starts from the project the
first-pipeline tutorial leaves behind, so this follows that tutorial first and
then this one. Its last step is a client configuration, not a command: the
test starts the real `stel mcp serve` it names over stdio, with the
environment it names, and makes the call the prose describes. The hit the
tutorial shows, and the empty result it promises for another tenant, are
pinned against what that server returns.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import pytest
from mcp import Client, StdioServerParameters

from tests.support_tutorials import TUTORIALS, Block, follow, summary_row

# Runs a whole project through the CLI and opens a retrieval store, so it
# belongs to the `e2e` tier (issue #518).
pytestmark = pytest.mark.e2e

TUTORIAL = TUTORIALS / "documents-to-agent-context.md"
# The tutorial's placeholder for the project's absolute path.
PLACEHOLDER = "/path/to/handbook"


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _json_block(blocks: list[Block], key: str) -> dict[str, Any]:
    """The tutorial's JSON block that has `key` at its top level."""
    for block in blocks:
        if block.lang == "json":
            parsed = json.loads(block.body)
            if key in parsed:
                return parsed
    raise AssertionError(f"no json block with {key!r} in {TUTORIAL.name}")


def _server(config: dict[str, Any], project: Path, tenant: str) -> StdioServerParameters:
    """The client configuration the tutorial shows, pointed at this project.

    `stel` is the console script installed beside this interpreter, which is
    what `uv tool install` puts on the reader's path.
    """
    (entry,) = config["mcpServers"].values()
    command = shutil.which(entry["command"], path=str(Path(sys.executable).parent))
    assert command is not None, f"no {entry['command']} beside {sys.executable}"
    args = [str(project) if arg == PLACEHOLDER else arg for arg in entry["args"]]
    assert str(project) in args, f"the configuration never names {PLACEHOLDER}"
    env = {**os.environ, **entry["env"], "STEL_MCP_TENANT_ID": tenant}
    return StdioServerParameters(command=command, args=args, env=env)


async def _search(server: StdioServerParameters) -> tuple[list[str], list[dict[str, Any]]]:
    async with Client(server, raise_exceptions=True) as session:
        listed = await session.call_tool("list_context_models", {})
        assert listed.structured_content is not None
        models = [model["name"] for model in listed.structured_content["models"]]
        # The call the tutorial says the agent makes.
        found = await session.call_tool(
            "search_context", {"model": "handbook_search", "query": "escalate", "mode": "text"}
        )
        assert found.structured_content is not None
        assert found.structured_content["error"] is None
        return models, found.structured_content["results"]


@pytest.mark.anyio
async def test_every_step_of_the_tutorial_runs_and_the_agent_gets_what_it_says(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = follow(
        TUTORIALS / "first-pipeline.md", workdir=tmp_path, project=None, monkeypatch=monkeypatch
    )
    followed = follow(TUTORIAL, workdir=tmp_path, project=first.project, monkeypatch=monkeypatch)
    steps = followed.steps

    # "`raw_documents` skips both pages ... `handbook_chunks` ends with 5 rows
    # ... `handbook_search` indexes all five."
    run = next(step for step in steps if step.argv == ["run"])
    assert summary_row(run.output, "raw_documents")[3:5] == ["0", "2"]
    assert summary_row(run.output, "handbook_chunks")[-2] == "5"
    assert summary_row(run.output, "handbook_search")[3] == "5"

    # "All five tests pass."
    test = next(step for step in steps if step.argv[0] == "test")
    assert "5 passed, 0 failed" in test.output

    config = _json_block(followed.blocks, "mcpServers")
    shown = _json_block(followed.blocks, "snippet")

    models, hits = await _search(_server(config, followed.project, "handbook"))
    assert models == ["handbook_search"]
    top = hits[0]
    assert top["rank"] == shown["rank"]
    assert top["snippet"] == shown["snippet"]
    assert top["attributes"] == shown["attributes"]
    assert top["citation"]["chunk_index"] == shown["citation"]["chunk_index"]
    assert top["citation"]["source_uri"].endswith("/data/docs/on-call.md")
    assert shown["citation"]["source_uri"].endswith("/data/docs/on-call.md")

    # "Change `STEL_MCP_TENANT_ID` to `elsewhere` ... returns no results."
    _, elsewhere = await _search(_server(config, followed.project, "elsewhere"))
    assert elsewhere == []
