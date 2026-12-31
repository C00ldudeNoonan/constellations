"""The Prefect page's example is run, not only read."""

from __future__ import annotations

import re
import sys
from pathlib import Path

from stel_conformance.world import World

_PAGE = Path(__file__).resolve().parents[3] / "docs" / "orchestration-prefect.md"


def _example(heading: str, world: World) -> dict[str, object]:
    """Run the first Python block under `heading`, with `world` as its project."""
    page = _PAGE.read_text(encoding="utf-8")
    example = re.search(rf"## {heading}\n.*?```python\n(.*?)```", page, re.DOTALL)
    assert example is not None
    code = example.group(1)
    where = f"{str(world.root)!r}, manifest_path={str(world.scenario.manifest)!r}"
    for written, here in (
        ('"/opt/pipelines/shop"', where),
        ('["uv", "run", "--project", "/opt/stel", "stel"]', repr(list(world.scenario.command))),
    ):
        assert written in code
        code = code.replace(written, here)

    names: dict[str, object] = {"__name__": "shop_flows"}
    exec(compile(code, str(_PAGE), "exec"), names)
    return names


def test_the_revoke_on_the_prefect_page_runs(tmp_path: Path) -> None:
    world = World(tmp_path, "revoked", real=None)
    world.given("revoke")
    revoke_shares = _example("Delete what people took back", world)["revoke_shares"]
    assert callable(revoke_shares)
    revoke_shares()

    ((command, *options),) = world.calls()
    assert command == "revoke"
    assert options[-2:] == ["--target", "prod"]


def test_the_flow_on_the_prefect_page_builds(tmp_path: Path) -> None:
    world = World(tmp_path, "chain", real=None)
    world.given("first")
    names = _example("Write the flow", world)
    build_shop = names["build_shop"]
    assert callable(build_shop)
    build_shop()

    assert len(world.calls()) == 1
    assert "stel" not in sys.modules
