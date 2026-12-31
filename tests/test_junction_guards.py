"""Windows directory junctions at the remaining link guards (issue #924, ALE-918).

A junction is a reparse point that `Path.is_symlink()` reports as False, so a
guard written with it let one through where a symlink is refused (issue #851
fixed source discovery, fetch and the watcher; these are the sites that audit
left). Every test here is skipped off Windows by `make_junction`.

Where a junction target is still inside the project, the `resolve()` check that
sits beside several of these guards cannot catch it, so the targets below are
inside the tree on purpose: only the link check is under test.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from click.testing import CliRunner

from stel.classic_ml.artifacts import (
    ClassicMLArtifactError,
    ClassicMLArtifactPublication,
    _remove_path,
)
from stel.cli import cli
from stel.cli_services.context import ConfigClickError
from stel.cli_services.promote import writable_output
from stel.graph_export import (
    NODES_DIRNAME,
    GraphExportError,
    _refuse_symlinked_trees,
)
from stel.graph_load import GraphLoadError, _read_shard
from stel.manifest import target_manifest_path
from stel.promotion.contract import PromotionError
from stel.promotion.golden_set import _golden_set_path
from stel.prompts import PromptError, discover_prompts, verify_project_path
from stel.suggest import SuggestionError, schema_files

MakeJunction = Callable[[Path, Path], None]


def test_prompts_listing_skips_a_junctioned_prompt_directory(
    tmp_path: Path, make_junction: MakeJunction
) -> None:
    """`prompts/<name>` is read and hashed; a junction there lists files that are
    not part of the reviewed tree."""
    prompts = tmp_path / "prompts"
    (prompts / "real").mkdir(parents=True)
    (prompts / "real" / "v1.md").write_text("hello", encoding="utf-8")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "v1.md").write_text("not reviewed", encoding="utf-8")
    make_junction(prompts / "linked", elsewhere)

    assert sorted(discover_prompts(tmp_path)) == ["real/v1"]


def test_prompt_path_through_a_junctioned_component_is_refused(
    tmp_path: Path, make_junction: MakeJunction
) -> None:
    """The target is inside the project, so only the component check can refuse."""
    inside = tmp_path / "inside"
    inside.mkdir()
    (tmp_path / "prompts").mkdir()
    make_junction(tmp_path / "prompts" / "linked", inside)

    with pytest.raises(PromptError, match="symlink"):
        verify_project_path(
            tmp_path / "prompts" / "linked" / "v1.md", tmp_path, what="prompt"
        )


def test_suggest_refuses_a_junctioned_models_directory(
    tmp_path: Path, make_junction: MakeJunction
) -> None:
    real = tmp_path / "real_models"
    real.mkdir()
    (real / "schema.yml").write_text("version: 2\n", encoding="utf-8")
    project = tmp_path / "dbt"
    project.mkdir()
    make_junction(project / "models", real)

    with pytest.raises(SuggestionError, match="symlink"):
        schema_files(project)


def test_suggest_does_not_discover_files_behind_a_junctioned_subdirectory(
    tmp_path: Path, make_junction: MakeJunction
) -> None:
    """`rglob` descends a junction, and the file it yields is a regular file."""
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secrets.yml").write_text("version: 2\n", encoding="utf-8")
    project = tmp_path / "dbt"
    (project / "models").mkdir(parents=True)
    (project / "models" / "schema.yml").write_text("version: 2\n", encoding="utf-8")
    make_junction(project / "models" / "escape", outside)

    assert [path.name for path in schema_files(project)] == ["schema.yml"]


@pytest.mark.parametrize("junctioned", [NODES_DIRNAME, "aa"])
def test_graph_export_refuses_a_junctioned_shard_tree_or_prefix(
    tmp_path: Path, make_junction: MakeJunction, junctioned: str
) -> None:
    """Shards are written and swept through these directories."""
    out = tmp_path / "export"
    out.mkdir()
    victim = tmp_path / "victim"
    victim.mkdir()
    if junctioned == "aa":
        (out / NODES_DIRNAME).mkdir()
        make_junction(out / NODES_DIRNAME / "aa", victim)
    else:
        make_junction(out / junctioned, victim)

    with pytest.raises(GraphExportError, match="symlink"):
        _refuse_symlinked_trees(out)


def test_graph_load_refuses_a_shard_behind_a_junction(
    tmp_path: Path, make_junction: MakeJunction
) -> None:
    inside = tmp_path / "inside"
    (inside / "aa").mkdir(parents=True)
    shard = "a" * 32
    (inside / "aa" / f"{shard}.jsonl").write_bytes(b"{}")
    make_junction(tmp_path / NODES_DIRNAME, inside)

    with pytest.raises(GraphLoadError, match="symlink"):
        _read_shard(tmp_path, NODES_DIRNAME, {NODES_DIRNAME: 1, "shard": shard})


def test_golden_set_path_through_a_junction_is_refused(
    tmp_path: Path, make_junction: MakeJunction
) -> None:
    real = tmp_path / "real"
    real.mkdir()
    make_junction(tmp_path / "golden_sets", real)

    with pytest.raises(PromotionError, match="symlink"):
        _golden_set_path("golden_sets/search.yml", tmp_path)


def test_promote_output_through_a_junctioned_parent_is_refused(
    tmp_path: Path, make_junction: MakeJunction
) -> None:
    project = tmp_path / "project"
    (project / "real").mkdir(parents=True)
    make_junction(project / "golden_sets", project / "real")

    with pytest.raises(ConfigClickError, match="symlink"):
        writable_output(
        Path("golden_sets/search.yml"), project, what="A golden set"
    )


def _clean_project(project: Path, target_path: str) -> None:
    project.mkdir(parents=True, exist_ok=True)
    (project / "stel_project.yml").write_text(
        f"name: p\nversion: '0.1.0'\ntarget-path: {target_path}\n", encoding="utf-8"
    )


def test_clean_refuses_a_junctioned_target_component(
    tmp_path: Path, make_junction: MakeJunction
) -> None:
    project = tmp_path / "project"
    _clean_project(project, "linked/target")
    (project / "actual" / "target").mkdir(parents=True)
    sentinel = project / "actual" / "target" / "manifest.json"
    sentinel.write_text("keep", encoding="utf-8")
    make_junction(project / "linked", project / "actual")

    result = CliRunner().invoke(cli, ["--project-dir", str(project), "clean"])

    assert result.exit_code == 2, result.output
    assert "symlink component" in result.output
    assert sentinel.read_text(encoding="utf-8") == "keep"


@pytest.mark.parametrize("dirname", ["docs", "manifests"])
def test_clean_refuses_a_junctioned_artifact_directory(
    tmp_path: Path, make_junction: MakeJunction, dirname: str
) -> None:
    """`manifests/` would otherwise have its manifest-named files unlinked through
    the junction, and `docs/` fails with a raw `OSError` from `shutil.rmtree`."""
    project = tmp_path / "project"
    _clean_project(project, "target")
    (project / "target").mkdir()
    victim = tmp_path / "victim"
    victim.mkdir()
    sentinel = victim / target_manifest_path(Path(), "dev").name
    sentinel.write_text("keep", encoding="utf-8")
    make_junction(project / "target" / dirname, victim)

    result = CliRunner().invoke(cli, ["--project-dir", str(project), "clean"])

    assert result.exit_code != 0, result.output
    assert "symlinked artifact" in result.output
    assert sentinel.read_text(encoding="utf-8") == "keep"


def test_artifact_removal_unlinks_a_junction_without_following_it(
    tmp_path: Path, make_junction: MakeJunction
) -> None:
    """`shutil.rmtree` refuses a junction; the link itself is what to remove."""
    victim = tmp_path / "victim"
    victim.mkdir()
    (victim / "keep.txt").write_text("keep", encoding="utf-8")
    link = tmp_path / "link"
    make_junction(link, victim)

    _remove_path(link)

    assert not link.exists(follow_symlinks=False)
    assert (victim / "keep.txt").read_text(encoding="utf-8") == "keep"


@pytest.mark.parametrize("junctioned", ["staged", "final"])
def test_artifact_publication_refuses_a_junctioned_directory(
    tmp_path: Path, make_junction: MakeJunction, junctioned: str
) -> None:
    real = tmp_path / "real"
    real.mkdir()
    staged = tmp_path / "staged"
    final = tmp_path / "final"
    if junctioned == "staged":
        make_junction(staged, real)
    else:
        staged.mkdir()
        make_junction(final, real)
    publication = ClassicMLArtifactPublication(
        final_path=final,
        staged_path=staged,
        registry_path=tmp_path / "registry.json",
        model_name="m",
        registry_entry={},
    )

    with pytest.raises(ClassicMLArtifactError):
        publication.publish()
