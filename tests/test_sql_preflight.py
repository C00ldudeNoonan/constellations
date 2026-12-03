"""SQL models are validated at preflight, before any model runs (issue #866, ALE-884).

The example's SQL model is the last in its DAG, so a defect that only surfaces
at run time would arrive after `document_chunks` and `document_permissions`
had been written. Each test asserts the warehouse stayed untouched.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import duckdb
import pytest

from stel.config.loader import ConfigError
from stel.runner import run_project

# Runs a whole project, so it belongs to the `e2e` tier (issue #518).
pytestmark = pytest.mark.e2e

_EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "sql_governed_chunks"
_SQL = "sql/governed_chunks.sql"
_STMT = "create table side_effect as select 42 as x"


def _project(tmp_path: Path) -> Path:
    dst = tmp_path / "proj"
    shutil.copytree(_EXAMPLE, dst, ignore=shutil.ignore_patterns("target", "__pycache__"))
    return dst


def _append(project: Path, tail: str) -> None:
    path = project / _SQL
    path.write_text(path.read_text(encoding="utf-8") + tail, encoding="utf-8")


def _tables(project: Path) -> list[str]:
    db = project / "target" / "stel.duckdb"
    if not db.exists():
        return []
    with duckdb.connect(str(db), read_only=True) as con:
        return [row[2] for row in con.execute("show all tables").fetchall()]


@pytest.mark.parametrize(
    "tail",
    [
        # A line comment opener hidden after a block comment: the old
        # regexes stripped everything from `--` to the end of the line.
        f" /*--*/;{_STMT}\n",
        # A `/*` in one literal and a `*/` in another made the old guard strip
        # everything between them, `;` included, leaving one "statement".
        f"\nwhere '/*' <> '';{_STMT};select '*/'\n",
        # Not a SELECT at all.
        "\n;copy (select 1) to 'outside.csv'\n",
    ],
)
def test_extra_statements_fail_at_preflight(tmp_path: Path, tail: str) -> None:
    project = _project(tmp_path)
    _append(project, tail)

    with pytest.raises(ConfigError, match="governed_chunks"):
        run_project(project)

    assert _tables(project) == []
    assert not (project / "outside.csv").exists()


def test_semicolon_only_file_is_a_config_error(tmp_path: Path) -> None:
    project = _project(tmp_path)
    (project / _SQL).write_text(";", encoding="utf-8")

    # Raised IndexError before #866.
    with pytest.raises(ConfigError, match="governed_chunks"):
        run_project(project)


def test_semicolon_inside_a_string_literal_is_accepted(tmp_path: Path) -> None:
    project = _project(tmp_path)
    path = project / _SQL
    path.write_text(
        path.read_text(encoding="utf-8").replace(
            "from {{ ref('document_chunks') }}",
            ", ';' as sep\nfrom {{ ref('document_chunks') }}",
            1,
        ),
        encoding="utf-8",
    )

    run_project(project)

    assert "governed_chunks" in _tables(project)


@pytest.mark.parametrize(
    "expression",
    ["{{ target.nmae }}", "{{ this }}", "{{ run_started_at }}"],
)
def test_undefined_template_name_fails_at_preflight(
    tmp_path: Path, expression: str
) -> None:
    project = _project(tmp_path)
    _append(project, f"\nwhere '{expression}' is not null\n")

    with pytest.raises(ConfigError, match="governed_chunks"):
        run_project(project)

    assert _tables(project) == []


def test_preflight_renders_with_the_resolved_target_name(tmp_path: Path) -> None:
    # Codex review on #872: rendering with a placeholder target name validated a
    # different query than the one that runs, so a statement hidden behind
    # `target.name == 'dev'` passed preflight and failed only after the
    # upstream models had been published.
    project = _project(tmp_path)
    _append(
        project,
        "\n{% if target.name == 'dev' %};" + _STMT + "{% endif %}\n",
    )

    with pytest.raises(ConfigError, match="governed_chunks"):
        run_project(project)

    assert _tables(project) == []
