"""End-to-end proof that examples/agent_transcripts (issue #360) turns
transcript/v1 landing documents into an exchange-attributed, governed search
index using only shipped primitives."""
from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import duckdb
import pytest

from stel.checks import run_project_tests
from stel.runner import run_project
from stel.transcripts import sync_transcripts

# Runs a whole project or opens a retrieval store, so it belongs to the
# `e2e` tier (issue #518). `test_test_tiers.py` fails if a file that
# does either is missing this.
pytestmark = pytest.mark.e2e


def _project(tmp_path: Path) -> Path:
    repo = Path(__file__).resolve().parents[1]
    src = repo / "examples" / "agent_transcripts"
    dst = tmp_path / "agent_transcripts"
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("target", "__pycache__"))
    return dst


def _rows(project: Path, sql: str) -> list[tuple[Any, ...]]:
    con = duckdb.connect(
        str(project / "target" / "transcripts.duckdb"), read_only=True
    )
    try:
        return con.execute(sql).fetchall()
    finally:
        con.close()


def test_transcripts_example_all_checks_pass(tmp_path: Path) -> None:
    project = _project(tmp_path)
    run_project(project)
    results = run_project_tests(project)
    failed = [r for r in results if not r.passed]
    assert failed == [], f"unexpected failures: {[(r.test_name, r.message) for r in failed]}"


def test_transcripts_example_chunks_attribute_to_exchanges(tmp_path: Path) -> None:
    project = _project(tmp_path)
    run_project(project)

    rows = _rows(
        project,
        'SELECT harness, exchange_heading, tools_used, files_touched '
        'FROM "transcripts".transcripts.document_chunks',
    )
    assert {harness for harness, *_ in rows} == {"claude-code", "codex"}
    # Every chunk in this corpus attributes to an exchange, and the heading
    # carries the ordinal prefix that keyed the join.
    for _harness, heading, tools_used, files_touched in rows:
        assert heading is not None and heading.startswith("[")
        assert tools_used is not None
        assert files_touched is not None
    # The exchange attributes carry real reduction output, not placeholders.
    assert any("Bash" in tools for _h, _s, tools, _f in rows)
    assert any("formatting.py" in files for _h, _s, _t, files in rows)


def test_transcripts_example_reruns_incrementally(tmp_path: Path) -> None:
    project = _project(tmp_path)
    run_project(project)
    results = run_project(project)

    chunks = next(r for r in results if r.model_name == "document_chunks")
    # Unchanged landing corpus: the keyed-reference incremental contract
    # (issue #364) skips every session on the second run.
    assert chunks.documents_processed == 0
    # Three landing sessions: two from #360, plus the correction session #456
    # added so the corpus actually contains the shape that issue is about.
    assert chunks.documents_skipped == 3


def test_transcripts_example_derives_candidate_judgments(tmp_path: Path) -> None:
    """The corpus's own MCP calls become #329 phase 3 candidates (issue #380):
    a cited id, the id that came back beside it, and a query that matched
    nothing — the three things a reviewer needs to tell apart."""
    project = _project(tmp_path)
    run_project(project)

    rows = _rows(
        project,
        "SELECT harness, judgment, context_id, id_space, query_fingerprint "
        'FROM "transcripts".transcripts.retrieval_judgment_candidates',
    )
    # A set, not a list: what this asserts is that all three kinds appear and
    # are distinguishable. Counting them would make the test a hostage to how
    # many sessions the corpus happens to hold — as it was when #456 added
    # one.
    judgments = {judgment for _h, judgment, *_rest in rows}
    assert judgments == {"cited", "returned_not_cited", "zero_result"}

    for _harness, judgment, context_id, id_space, fingerprint in rows:
        assert fingerprint, "a candidate with no fingerprint cannot be promoted"
        # Constraint 3 of #380: promotion must reconcile this against the
        # target index's id_field rather than assume, so it is recorded.
        assert id_space == "context_id"
        assert (context_id is None) == (judgment == "zero_result")


# ─── the eval: half of #329 phase 3 (issue #456) ────────────────────────────


def test_correction_inputs_carry_prose_and_the_ids_it_could_correct(
    tmp_path: Path,
) -> None:
    """The chain's first step, and the one that decides what is even eligible.

    A correction is only ground truth if it attaches to a record, and the
    context ids an exchange retrieved are the only record identity a
    transcript names — so an exchange that retrieved nothing is not a
    candidate however clearly it corrects something.
    """
    project = _project(tmp_path)
    run_project(project)

    rows = _rows(
        project,
        "SELECT exchange_text, candidate_context_ids, id_space, "
        "exchange_ordinal, answered_exchange_ordinal "
        'FROM "transcripts".transcripts.correction_inputs',
    )

    assert rows, "no exchange pair in the corpus retrieved context with prose"
    for text, ids, id_space, correcting, answered in rows:
        assert str(text).strip(), "an input row with no prose has nothing to classify"
        assert json.loads(str(ids)), "an input row with no id has nothing to label"
        assert id_space == "context_id"
        # The pair, in order: the claim then the turn that may correct it.
        assert correcting == answered + 1

    # The corpus really does contain a correction, and the classifier can see
    # both halves of it. Rendered headings are the human's turn, so an input
    # built by slicing them away would hold the agent's claim and nothing the
    # human said (PR #458 review).
    joined = "\n".join(str(text) for text, *_rest in rows)
    assert "extended tier" in joined, joined
    assert "standard tier" in joined, joined


def test_the_label_chain_reaches_the_eval_expected_shape(tmp_path: Path) -> None:
    """The acceptance criterion: candidates land in the shape `eval.expected`
    reads — a key column and a label column — carrying the provenance a
    reviewer asks for first.

    The label itself is the offline provider's stub, so this proves the chain
    and the contract, not the classifier's judgement. What counts as a
    correction is prompt-shaped and only a real provider exercises it.
    """
    project = _project(tmp_path)
    run_project(project)

    rows = _rows(
        project,
        "SELECT context_id, expected_label, session_id, exchange_ordinal, id_space, "
        "context_scope "
        'FROM "transcripts".transcripts.classification_label_candidates',
    )

    assert rows
    for context_id, label, session_id, ordinal, id_space, scope in rows:
        assert context_id, "a candidate with no key cannot join to predictions"
        assert str(label).strip(), "an empty label is not a candidate"
        # Provenance survives to the row a human would promote from.
        assert session_id
        assert isinstance(ordinal, int)
        assert id_space == "context_id"
        # The fixture landings predate transcript/v1.2, so no scope was
        # recorded: null, never a guess (#1043).
        assert scope is None


def test_no_eval_reads_the_candidates(tmp_path: Path) -> None:
    """#329 rule 2, asserted rather than trusted to the naming: the candidate
    relation is not wired into any `eval:` or `retrieval_tests:` block, so
    nothing promotes itself."""
    import yaml

    project = _project(tmp_path)
    declared: list[str] = []
    consumers: list[str] = []
    for path in (project / "models").glob("*.yml"):
        document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        for model in document.get("models", []):
            declared.append(str(model.get("name")))
            # Block keys, not the words: the example discusses `eval:` in its
            # own comments, and a substring search fails on those.
            consumers.extend(
                key for key in ("eval", "retrieval_tests") if key in model
            )

    assert "classification_label_candidates" in declared
    assert consumers == [], (
        f"{consumers} declared in the example; candidates must never be read "
        "by an eval"
    )


def test_opting_in_and_out_of_subagents_moves_only_their_rows(tmp_path: Path) -> None:
    """`--include-subagents` adds documents to the corpus and touches no other
    (issue #1088). Dropping the flag leaves them landed; deleting their files
    takes their rows out on the next ordinary run."""
    project = _project(tmp_path)
    landing = project / "fixtures" / "landing"
    session = "0f5a2c1e-9999-4aaa-8bbb-000000000009"
    projects = tmp_path / "projects"
    for path, sidechain in (
        (projects / "app" / f"{session}.jsonl", False),
        (projects / "app" / session / "subagents" / "agent-a1.jsonl", True),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "type": "user",
            "sessionId": session,
            "isSidechain": sidechain,
            "message": {"role": "user", "content": "Profile the insert loop"},
        }
        path.write_text(json.dumps(record) + "\n", encoding="utf-8")
        settled = time.time() - 3600
        os.utime(path, (settled, settled))

    def sync_and_run(*, include: bool) -> tuple[int, int, set[str]]:
        sync_transcripts(
            out_dir=landing,
            claude_dir=projects,
            codex_dir=None,
            min_idle_seconds=60,
            include_subagents=include,
        )
        raw = next(r for r in run_project(project) if r.model_name == "raw_transcripts")
        ids = _rows(project, 'SELECT session_id FROM "transcripts".transcripts.raw_transcripts')
        return raw.documents_processed, raw.documents_skipped, {str(row[0]) for row in ids}

    subagent = f"{session}-agent-a1"
    _, _, before = sync_and_run(include=False)
    assert session in before
    assert subagent not in before
    # Four sessions unchanged, one subagent new.
    assert sync_and_run(include=True) == (1, 4, before | {subagent})
    assert sync_and_run(include=False) == (0, 5, before | {subagent})
    for path in landing.glob("claude-code-*-agent-*.json"):
        path.unlink()
    assert sync_and_run(include=False) == (0, 4, before)
    # The glob the docs give for a corpus of sessions only.
    sync_and_run(include=True)
    sessions_only = landing.glob("claude-code-????????-????-????-????-????????????.json")
    assert {path.stem.removeprefix("claude-code-") for path in sessions_only} == {
        sid for sid in before if (landing / f"claude-code-{sid}.json").exists()
    }
