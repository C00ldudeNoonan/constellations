"""The Dagster page's example is run, not only read."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import dagster as dg
from stel_conformance import recordings

_PAGE = Path(__file__).resolve().parents[3] / "docs" / "orchestration-dagster.md"


def test_the_definitions_on_the_dagster_page_load(tmp_path: Path) -> None:
    page = _PAGE.read_text(encoding="utf-8")
    example = re.search(r"## Define the assets\n\n```python\n(.*?)```", page, re.DOTALL)
    assert example is not None
    target = tmp_path / "target"
    target.mkdir()
    shutil.copy(recordings.manifest_path(search=False), target / "manifest.json")
    code = example.group(1)
    assert '"/opt/pipelines/shop"' in code
    code = code.replace('"/opt/pipelines/shop"', repr(str(tmp_path)))

    names: dict[str, object] = {}
    exec(compile(code, str(_PAGE), "exec"), names)

    defs = names["defs"]
    assert isinstance(defs, dg.Definitions)
    dg.Definitions.validate_loadable(defs)
    assert defs.resolve_sensor_def("stel_downstream_shop")
    assert defs.resolve_schedule_def("build_shop")
