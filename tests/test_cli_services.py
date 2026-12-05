"""CLI-services seam (issue #190, Workstream D).

The logic behind the Click commands is now importable without invoking the CLI.
These tests exercise the shared bootstrap and the watch service directly —
coverage that previously required spawning the `run --watch` command. `cli.py`
imports these inside its command bodies (issue #818), so it holds no module-level
alias to them.
"""

from __future__ import annotations

import shutil
from collections.abc import Iterator, Sequence
from pathlib import Path

import pytest
from click.exceptions import ClickException

from stel.cli_services.context import (
    ConfigClickError,
    load_project_or_click,
)
from stel.cli_services.watch import Snapshot, run_watch


def test_config_click_error_exits_two() -> None:
    # The exit-code contract (#87): setup failures exit 2, distinct from a run
    # that started and had a model fail (exit 1).
    assert ConfigClickError.exit_code == 2


def test_load_project_or_click_wraps_config_error(tmp_path: Path) -> None:
    # An empty dir has no project file; the bootstrap surfaces it as the
    # exit-2 error rather than a raw ConfigError.
    with pytest.raises(ConfigClickError):
        load_project_or_click(tmp_path)


def test_serving_scope_rejects_unknown_index(
    tmp_path: Path, example_project_dir: Path
) -> None:
    from stel.cli_services.serving import resolve_serving_scope

    project = tmp_path / "proj"
    shutil.copytree(
        example_project_dir,
        project,
        ignore=shutil.ignore_patterns("data", "target", "__pycache__"),
    )
    # An unknown search index is a domain failure the service reports as the
    # exit-2 error — reachable now without invoking the CLI.
    with pytest.raises(ConfigClickError, match="was not found"):
        resolve_serving_scope(
            project,
            profiles_dir=None,
            target=None,
            model_name="not_a_real_index",
        )


def test_watch_reports_no_source_paths(
    tmp_path: Path, example_project_dir: Path
) -> None:
    project = tmp_path / "proj"
    shutil.copytree(
        example_project_dir,
        project,
        ignore=shutil.ignore_patterns("data", "target", "__pycache__"),
    )
    # No source files exist on disk yet, so the watch service refuses to start
    # its loop — reachable now without invoking the CLI or the watch loop.
    with pytest.raises(ClickException, match="No source paths exist on disk"):
        run_watch(
            project,
            profiles_dir=None,
            target=None,
            full_refresh=False,
            select=None,
            exclude=None,
        )


def test_watch_validates_effective_options_before_source_access(
    tmp_path: Path, example_project_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "proj"
    shutil.copytree(
        example_project_dir,
        project,
        ignore=shutil.ignore_patterns("data", "target", "__pycache__"),
    )
    (project / "profiles.yml").write_text(
        "invoice_pipeline:\n"
        "  target: dev\n"
        "  outputs:\n"
        "    dev:\n"
        "      warehouse:\n"
        "        type: bigquery\n"
        "        project: econ\n"
        "        dataset: documents_dev\n"
    )
    model_path = project / "models" / "raw_invoices.yml"
    model_path.write_text(
        model_path.read_text().replace(
            "    materialization: incremental",
            "    materialization: incremental\n"
            "    warehouse_options:\n"
            "      inherit: not-a-boolean",
            1,
        )
    )

    def unexpected_source_access(*_args: object, **_kwargs: object) -> None:
        pytest.fail("invalid options must fail before source paths are accessed")

    monkeypatch.setattr(
        "stel.cli_services.watch.apply_source_path_overrides", unexpected_source_access
    )

    with pytest.raises(ConfigClickError, match="inherit"):
        run_watch(
            project,
            profiles_dir=None,
            target=None,
            full_refresh=False,
            select="raw_invoices",
            exclude=None,
        )


def test_watch_reruns_for_an_edit_made_during_the_first_run(
    tmp_path: Path, example_project_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An edit saved while the first run is in flight triggers a re-run (#908, RUN-11).

    The baseline used to be snapshotted after the first run, so the edit was
    already in it and never differed from it.
    """
    from stel.cli_services import watch as watch_service

    project = tmp_path / "proj"
    shutil.copytree(
        example_project_dir,
        project,
        ignore=shutil.ignore_patterns("data", "target", "__pycache__"),
    )
    source_file = project / "data" / "invoices" / "inv.json"
    source_file.parent.mkdir(parents=True)
    source_file.write_text('{"total": 100}', encoding="utf-8")

    runs: list[int] = []

    def fake_run_project(*_args: object, **_kwargs: object) -> list[object]:
        runs.append(len(runs))
        if len(runs) == 1:
            source_file.write_text('{"total": 9999}', encoding="utf-8")
        return []

    real_watch_changes = watch_service.watch_changes
    polls = 0

    def bounded_sleep(_: float) -> None:
        nonlocal polls
        polls += 1
        if polls > 6:
            raise KeyboardInterrupt

    def fast_watch_changes(
        paths: Sequence[Path], *, baseline: Snapshot, interval: float
    ) -> Iterator[None]:
        return real_watch_changes(
            paths, baseline=baseline, interval=interval, sleep=bounded_sleep
        )

    monkeypatch.setattr(watch_service, "run_project", fake_run_project)
    monkeypatch.setattr(watch_service, "watch_changes", fast_watch_changes)

    run_watch(
        project,
        profiles_dir=None,
        target=None,
        full_refresh=False,
        select=None,
        exclude=None,
    )

    assert len(runs) == 2
