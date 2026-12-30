"""`on_code_change: fail` refuses to spend before the first model runs (issue #530)."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from click.testing import CliRunner

from stel.adapters import WarehouseAdapter, create_adapter, parse_warehouse_config
from stel.cli import cli
from stel.config.model import EmbedConfig, LLMTransformConfig
from stel.plan import ModelPlan, PlanStatus, plan_project
from stel.reprocess_guard import format_refusals, guard_reprocess
from stel.runner import RunError, build_project, run_project
from stel.versioning import compute_code_version

# Runs a whole project or opens a retrieval store, so it belongs to the
# `e2e` tier (issue #518). `test_test_tiers.py` fails if a file that
# does either is missing this.
pytestmark = pytest.mark.e2e

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.fixture
def rag_project(tmp_path: Path) -> Path:
    pytest.importorskip("lancedb")
    dst = tmp_path / "rag_chunks_pipeline"
    shutil.copytree(
        EXAMPLES / "rag_chunks_pipeline",
        dst,
        ignore=shutil.ignore_patterns("target", "__pycache__"),
    )
    return dst


def _warehouse(project: Path) -> WarehouseAdapter:
    config = parse_warehouse_config(
        {"type": "duckdb", "path": str(project / "target" / "stel.duckdb"), "schema": "rag"}
    )
    return create_adapter(config, project_dir=project)


def _replace_in_model(project_dir: Path, filename: str, old: str, new: str) -> None:
    path = project_dir / "models" / filename
    text = path.read_text(encoding="utf-8")
    assert text.count(old) == 1, old
    path.write_text(text.replace(old, new), encoding="utf-8")


def _set_policy(project_dir: Path, filename: str, block: str, policy: str) -> None:
    """Insert `on_code_change`/`reprocess_limit` lines under the kind block."""
    _replace_in_model(project_dir, filename, f"    {block}:\n", f"    {block}:\n{policy}")


def _plan(
    *,
    name: str = "m",
    kind: str = "embed",
    status: PlanStatus,
    state_rows: int = 10,
    rows: int = 10,
    upper: bool = False,
    policy: str | None = "fail",
    limit: int | None = 0,
    cost: float | None = None,
) -> ModelPlan:
    return ModelPlan(
        name=name,
        kind=kind,
        materialization="incremental",
        status=status,
        code_version="cv",
        state_rows=state_rows,
        stale_rows=rows if status == "changed" else 0,
        rows_to_reprocess=rows,
        reprocess_is_upper_bound=upper,
        caused_by=("up",) if status == "cascade" else (),
        estimated_provider_calls=rows,
        provider="deterministic",
        provider_model="deterministic-v1",
        reason="because",
        estimated_cost_usd=cost,
        reprocess_policy=policy,
        reprocess_limit=limit,
    )


# ─── the rule ───────────────────────────────────────────────────────────────


def test_changed_over_limit_is_refused() -> None:
    refusals = guard_reprocess([_plan(status="changed")], reprocess_all=False)
    assert [r.plan.name for r in refusals] == ["m"]


def test_cascade_upper_bound_is_refused() -> None:
    refusals = guard_reprocess([_plan(status="cascade", upper=True)], reprocess_all=False)
    assert len(refusals) == 1
    assert "up to 10" in refusals[0].describe()


def test_a_refusal_names_the_priced_cost_when_the_plan_has_one() -> None:
    """The refusal is where an operator decides whether to pay (issue #665)."""
    plan = _plan(status="changed", cost=1234.5)
    (refusal,) = guard_reprocess([plan], reprocess_all=False)
    assert "about $1,234.50" in refusal.describe()


def test_within_limit_new_unchanged_and_full_pass() -> None:
    plans = [
        _plan(status="changed", rows=5, limit=5),
        _plan(status="new", rows=0),
        _plan(status="unchanged", rows=0),
        _plan(status="full", rows=0),
    ]
    assert guard_reprocess(plans, reprocess_all=False) == []


def test_reprocess_policy_and_unguarded_kinds_pass() -> None:
    plans = [
        _plan(status="changed", policy="reprocess"),
        _plan(status="changed", kind="chunk", policy=None, limit=None),
    ]
    assert guard_reprocess(plans, reprocess_all=False) == []


def test_refusal_message_names_every_way_forward() -> None:
    refusals = guard_reprocess([_plan(status="changed")], reprocess_all=False)
    message = format_refusals(refusals)
    assert "Refusing to start" in message
    assert "m (embed, deterministic/deterministic-v1)" in message
    for way in ("--accept-reprocess", "--full-refresh", "on_code_change: reprocess"):
        assert way in message


# ─── policy is not identity ─────────────────────────────────────────────────


def test_policy_fields_do_not_change_code_version(tmp_path: Path) -> None:
    strict = EmbedConfig(provider="deterministic", model="m", dimensions=4)
    relaxed = EmbedConfig(
        provider="deterministic",
        model="m",
        dimensions=4,
        on_code_change="reprocess",
        reprocess_limit=500,
    )
    assert compute_code_version(
        extraction=None, transform=None, embed=strict, project_dir=tmp_path
    ) == compute_code_version(
        extraction=None, transform=None, embed=relaxed, project_dir=tmp_path
    )
    strict_llm = LLMTransformConfig(input_field="text", prompt="p")
    relaxed_llm = LLMTransformConfig(
        input_field="text", prompt="p", on_code_change="reprocess", reprocess_limit=9
    )
    assert compute_code_version(
        extraction=None, transform=None, llm=strict_llm, project_dir=tmp_path
    ) == compute_code_version(
        extraction=None, transform=None, llm=relaxed_llm, project_dir=tmp_path
    )


# ─── the runner, end to end on the rag example ──────────────────────────────


def test_chunk_change_is_refused_and_every_way_forward_works(rag_project: Path) -> None:
    run_project(rag_project)
    _replace_in_model(
        rag_project, "document_chunks.yml", "chunk_size: 800", "chunk_size: 400"
    )

    with pytest.raises(RunError) as excinfo:
        run_project(rag_project)
    message = str(excinfo.value)
    # The chunk model is what changed; the paid models downstream are what
    # the guard refuses, and it names all three.
    assert "3 model(s)" in message
    for name in ("chunk_embeddings", "chunk_facts", "chunk_entities"):
        assert name in message
    assert "upstream document_chunks changed" in message

    # Nothing ran: the chunk model still holds its old code_version.
    plans = {m.name: m for m in plan_project(rag_project).models}
    assert plans["document_chunks"].status == "changed"

    # --accept-reprocess lets the same run through, and afterwards the plan
    # is clean again.
    results = run_project(rag_project, accept_reprocess=True)
    assert all(not r.errors for r in results)
    plans = {m.name: m for m in plan_project(rag_project).models}
    assert plans["document_chunks"].status == "unchanged"
    assert plans["chunk_embeddings"].status == "unchanged"


def test_code_change_in_a_full_model_roots_the_cascade(rag_project: Path) -> None:
    """A `full` model keeps no state rows, but editing it still re-keys what
    the paid models below it read (issue #840). Before the fix its plan status
    was `full` whatever its code, so no cascade root existed and the run re-sent
    every row to the embed and llm models with no refusal."""
    _replace_in_model(
        rag_project,
        "document_chunks.yml",
        "materialization: incremental",
        "materialization: full",
    )
    run_project(rag_project)
    # Nothing moved yet: a first run recorded the version, it is not a change.
    plans = {m.name: m for m in plan_project(rag_project).models}
    assert plans["chunk_embeddings"].status == "unchanged"
    assert plans["chunk_embeddings"].rows_to_reprocess == 0

    _replace_in_model(
        rag_project, "document_chunks.yml", "chunk_size: 800", "chunk_size: 400"
    )
    plans = {m.name: m for m in plan_project(rag_project).models}
    assert plans["document_chunks"].status == "full"
    assert "code_version changed" in plans["document_chunks"].reason
    for name in ("chunk_embeddings", "chunk_facts", "chunk_entities"):
        assert plans[name].status == "cascade"
        assert plans[name].caused_by == ("document_chunks",)
        assert plans[name].rows_to_reprocess > 0

    with pytest.raises(RunError) as excinfo:
        run_project(rag_project)
    message = str(excinfo.value)
    assert "Refusing to start" in message
    assert "upstream document_chunks changed" in message

    # The refusal ran nothing, so the record is untouched and it persists.
    with pytest.raises(RunError):
        run_project(rag_project)

    results = run_project(rag_project, accept_reprocess=True)
    assert all(not r.errors for r in results)
    plans = {m.name: m for m in plan_project(rag_project).models}
    assert plans["chunk_embeddings"].status == "unchanged"


def test_full_model_code_change_survives_a_separate_descendant_selection(
    rag_project: Path,
) -> None:
    """Run the changed full model as one job and its paid descendants as the
    next, and the second job must still refuse (issue #901). Before the fix the
    first job moved the full model's identity record to the new version, so the
    second found no ancestor selected and nothing stale in its own rows, and
    re-sent every row unguarded."""
    _replace_in_model(
        rag_project,
        "document_chunks.yml",
        "materialization: incremental",
        "materialization: full",
    )
    run_project(rag_project)
    _replace_in_model(
        rag_project, "document_chunks.yml", "chunk_size: 800", "chunk_size: 400"
    )

    # Job 1: the full model alone. It has no paid descendant in its selection.
    results = run_project(rag_project, select="document_chunks")
    assert all(not r.errors for r in results)

    # Job 2: only the descendants. The full model is not selected and its
    # record already carries the new version.
    plans = {
        m.name: m
        for m in plan_project(rag_project, select="chunk_embeddings chunk_facts").models
    }
    for name in ("chunk_embeddings", "chunk_facts"):
        assert plans[name].status == "cascade"
        assert plans[name].caused_by == ("document_chunks",)
    with pytest.raises(RunError) as excinfo:
        run_project(rag_project, select="chunk_embeddings chunk_facts")
    assert "Refusing to start" in str(excinfo.value)

    # A descendant left out of the accepted run stays pending: the record is
    # per model, not one flag the first accepted run clears for everyone.
    results = run_project(
        rag_project, select="chunk_embeddings", accept_reprocess=True
    )
    assert all(not r.errors for r in results)
    plans = {m.name: m for m in plan_project(rag_project).models}
    assert plans["chunk_embeddings"].status == "unchanged"
    assert plans["chunk_facts"].status == "cascade"


def test_full_model_edit_is_not_flagged_for_a_descendant_with_no_consumed_record(
    rag_project: Path,
) -> None:
    """A descendant last run before stel kept consumed records cannot be told
    from a first run, so the first edit after upgrading goes undetected until
    both have run once (issue #901, a documented gap, pinned so it stays one)."""
    _replace_in_model(
        rag_project,
        "document_chunks.yml",
        "materialization: incremental",
        "materialization: full",
    )
    run_project(rag_project)
    with _warehouse(rag_project) as adapter:
        adapter.execute(
            f"DELETE FROM {adapter.schema_ref}.\"stel_code_identity\" "
            "WHERE state_scope LIKE 'consumed:%'"
        )
    _replace_in_model(
        rag_project, "document_chunks.yml", "chunk_size: 800", "chunk_size: 400"
    )
    run_project(rag_project, select="document_chunks")
    plans = {m.name: m for m in plan_project(rag_project).models}
    assert plans["chunk_embeddings"].status == "unchanged"

    # The next run of the descendants records what they consumed.
    run_project(rag_project, accept_reprocess=True)
    _replace_in_model(
        rag_project, "document_chunks.yml", "chunk_size: 400", "chunk_size: 300"
    )
    run_project(rag_project, select="document_chunks")
    plans = {m.name: m for m in plan_project(rag_project).models}
    assert plans["chunk_embeddings"].status == "cascade"


def _full_chunks_then_edited(rag_project: Path) -> None:
    """document_chunks as a full model, run once, then edited and run alone."""
    _replace_in_model(
        rag_project,
        "document_chunks.yml",
        "materialization: incremental",
        "materialization: full",
    )
    run_project(rag_project)
    _replace_in_model(
        rag_project, "document_chunks.yml", "chunk_size: 800", "chunk_size: 400"
    )
    run_project(rag_project, select="document_chunks")


def test_a_new_only_run_does_not_consume_a_full_ancestors_change(
    rag_project: Path,
) -> None:
    """`--new-only` skips every published key, so the rows it leaves have not
    seen the ancestor's new version; advancing the baseline would let the next
    normal run re-embed them unguarded (issue #901, review of #906)."""
    _full_chunks_then_edited(rag_project)
    run_project(rag_project, select="chunk_embeddings", new_only=True)
    plans = {m.name: m for m in plan_project(rag_project).models}
    assert plans["chunk_embeddings"].status == "cascade"
    with pytest.raises(RunError):
        run_project(rag_project, select="chunk_embeddings")


def test_a_descendant_does_not_consume_what_its_parent_has_not(
    rag_project: Path,
) -> None:
    """full -> embed -> search: running the search model alone reads the embed
    model's unchanged output, so it must not record the full model's new
    version as consumed (issue #901, review of #906)."""
    _full_chunks_then_edited(rag_project)
    run_project(rag_project, select="chunk_search", accept_reprocess=True)
    plans = {m.name: m for m in plan_project(rag_project).models}
    assert plans["chunk_embeddings"].status == "cascade"
    assert plans["chunk_search"].caused_by == ("document_chunks",)

    # Once the embed model has run, the search model's next run consumes it.
    run_project(rag_project, select="chunk_embeddings", accept_reprocess=True)
    run_project(rag_project, select="chunk_search", accept_reprocess=True)
    plans = {m.name: m for m in plan_project(rag_project).models}
    assert plans["chunk_search"].caused_by == ()


def test_a_dropped_embed_table_is_guarded_even_under_reprocess_all(
    rag_project: Path,
) -> None:
    """Rebuilding the table pays for every vector again, and `--reprocess-all`
    releases an embed model only because it reads them back from that table
    (ALE-1039)."""
    run_project(rag_project)
    with _warehouse(rag_project) as adapter:
        adapter.execute(f'DROP TABLE {adapter.schema_ref}."chunk_embeddings"')

    for reprocess_all in (False, True):
        with pytest.raises(RunError, match="its table is missing"):
            run_project(
                rag_project, select="chunk_embeddings", reprocess_all=reprocess_all
            )
    result = CliRunner().invoke(
        cli, ["--project-dir", str(rag_project), "plan", "--reprocess-all"]
    )
    assert result.exit_code == 0, result.output
    # The llm models are refused under the flag as well; the embed model only
    # because its table is gone.
    assert "chunk_embeddings (embed, " in result.output

    results = run_project(rag_project, accept_reprocess=True)
    assert all(not r.errors for r in results)
    plans = {m.name: m for m in plan_project(rag_project).models}
    assert plans["chunk_embeddings"].status == "unchanged"


def test_full_refresh_bypasses_the_guard(rag_project: Path) -> None:
    run_project(rag_project)
    _replace_in_model(
        rag_project, "document_chunks.yml", "chunk_size: 800", "chunk_size: 400"
    )
    results = run_project(rag_project, full_refresh=True)
    assert all(not r.errors for r in results)


def test_reprocess_all_releases_an_embed_model_but_still_guards_an_llm_one(
    rag_project: Path,
) -> None:
    """What `--reprocess-all` is and is not an announcement of (issue #655).

    The guard exists to stop unannounced provider *spend*, and the two paid
    kinds answer that differently. An embed model reads its existing vectors
    back out of its own target by input hash, so an announced reprocess whose
    inputs have not moved costs nothing -- requiring `--accept-reprocess` as
    well would put two flags in front of the one recovery the flag is for. An
    llm model has no warehouse-side reuse at all, only an optional local
    cache a clean or another machine does not have, so announcing the
    reprocess does not make it free.

    Both models here are on the default `on_code_change: fail` with
    `reprocess_limit: 0`, so each would refuse on the row count alone.
    """
    run_project(rag_project)

    results = run_project(rag_project, select="chunk_embeddings", reprocess_all=True)
    assert all(not r.errors for r in results)

    with pytest.raises(RunError) as excinfo:
        run_project(rag_project, select="chunk_facts", reprocess_all=True)
    message = str(excinfo.value)
    assert "chunk_facts" in message
    assert "--accept-reprocess" in message


def test_embed_identity_change_refuses_only_that_model(rag_project: Path) -> None:
    run_project(rag_project)
    _replace_in_model(
        rag_project,
        "chunk_embeddings.yml",
        "model: deterministic-v1",
        "model: deterministic-v2",
    )
    with pytest.raises(RunError) as excinfo:
        run_project(rag_project)
    message = str(excinfo.value)
    assert "1 model(s)" in message
    assert "chunk_embeddings" in message
    assert "chunk_facts" not in message


def test_model_policy_and_limit_let_the_run_through(rag_project: Path) -> None:
    run_project(rag_project)
    _replace_in_model(
        rag_project, "document_chunks.yml", "chunk_size: 800", "chunk_size: 400"
    )
    _set_policy(
        rag_project, "chunk_embeddings.yml", "embed", "      on_code_change: reprocess\n"
    )
    # The example corpus is tiny; a limit above it makes the llm models pass.
    for filename in ("chunk_facts.yml", "chunk_entities.yml"):
        _set_policy(rag_project, filename, "llm", "      reprocess_limit: 100000\n")
    results = run_project(rag_project)
    assert all(not r.errors for r in results)


def test_selection_without_a_guarded_model_never_plans(rag_project: Path) -> None:
    """A selection of unguarded kinds must not pay for the plan's queries, and
    must not be refused for a change it does not reprocess."""
    run_project(rag_project)
    _replace_in_model(
        rag_project, "document_chunks.yml", "chunk_size: 800", "chunk_size: 400"
    )
    results = run_project(rag_project, select="document_chunks")
    assert [r.model_name for r in results] == ["document_chunks"]


def test_build_is_guarded_too(rag_project: Path) -> None:
    build_project(rag_project)
    _replace_in_model(
        rag_project, "document_chunks.yml", "chunk_size: 800", "chunk_size: 400"
    )
    with pytest.raises(RunError, match="Refusing to start"):
        build_project(rag_project)
    result = build_project(rag_project, accept_reprocess=True)
    assert all(not r.errors for r in result.run_results)


# ─── the CLI ────────────────────────────────────────────────────────────────


def test_cli_refuses_then_accepts(rag_project: Path) -> None:
    runner = CliRunner()
    project = ["--project-dir", str(rag_project)]
    assert runner.invoke(cli, [*project, "run"]).exit_code == 0
    _replace_in_model(
        rag_project, "document_chunks.yml", "chunk_size: 800", "chunk_size: 400"
    )

    plan = runner.invoke(cli, [*project, "plan"])
    assert plan.exit_code == 0, plan.output
    assert "`stel run` would refuse to start: 3 model(s)" in plan.output

    refused = runner.invoke(cli, [*project, "run"])
    assert refused.exit_code == 1
    assert "Refusing to start" in refused.output
    assert "--accept-reprocess" in refused.output

    as_json = runner.invoke(cli, [*project, "build", "--json"])
    assert as_json.exit_code == 1
    metadata = json.loads(as_json.stdout)["metadata"]  # issue #1104
    assert metadata["outcome"] == "needs_approval"
    assert metadata["error"]["code"] == "reprocess_refused"

    planned = runner.invoke(cli, [*project, "plan", "--json"])
    (refusal,) = json.loads(planned.stdout)["refusals"]  # issue #1139
    assert {key: refusal[key] for key in metadata["error"]} == metadata["error"]
    assert len(refusal["models"]) == 3

    accepted = runner.invoke(cli, [*project, "run", "--accept-reprocess"])
    assert accepted.exit_code == 0, accepted.output

    clean = runner.invoke(cli, [*project, "plan"])
    assert "would refuse" not in clean.output


# ─── a re-key announced in one job, paid for in another (issue #833) ────────


def _rekey_in_a_separate_job(rag_project: Path) -> None:
    """Prod runs the chunk transforms and the embed model as two jobs. The first
    re-keys the chunks with no embed model selected, so the guard has nothing to
    refuse; the second selects only the embed model."""
    run_project(rag_project)
    # Small enough that every chunk's text, and so its content-derived id, moves:
    # the guard reads a majority of replaced ids as a re-key, not as churn.
    _replace_in_model(
        rag_project, "document_chunks.yml", "chunk_size: 800", "chunk_size: 150"
    )
    first = run_project(rag_project, select="document_chunks")
    assert [r.model_name for r in first] == ["document_chunks"]
    assert all(not r.errors for r in first)


def test_embed_job_alone_refuses_a_rekey_an_earlier_job_made(
    rag_project: Path,
) -> None:
    """Fails before #833: the embed model's own code_version is unchanged and its
    parent is unselected, so it was `unchanged` with 0 rows and re-embedded the
    corpus unguarded."""
    _rekey_in_a_separate_job(rag_project)

    with pytest.raises(RunError) as excinfo:
        run_project(rag_project, select="chunk_embeddings")
    message = str(excinfo.value)
    assert "1 model(s)" in message
    assert "chunk_embeddings" in message
    assert "published ids were replaced upstream" in message


def test_embed_job_alone_runs_after_a_rekey_with_accept_reprocess(
    rag_project: Path,
) -> None:
    _rekey_in_a_separate_job(rag_project)

    results = run_project(rag_project, select="chunk_embeddings", accept_reprocess=True)
    assert all(not r.errors for r in results)
    # The state now matches the upstream, so the next job is not refused.
    assert all(not r.errors for r in run_project(rag_project, select="chunk_embeddings"))


def test_embed_job_alone_without_a_rekey_is_not_refused(rag_project: Path) -> None:
    """Appended or unchanged upstream rows are not a re-key: the probe only
    fires on ids that were replaced, so single-selection behaviour is intact."""
    run_project(rag_project)
    results = run_project(rag_project, select="chunk_embeddings")
    assert all(not r.errors for r in results)
