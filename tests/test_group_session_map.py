"""The group's session map says what shared sessions used, to a reader who may
read both the share and the record, and to nobody else (issue #1146, ADR-0108).

Two real projects from their templates. Notes and sessions are shared the way a
person shares them, and the map is asked for over the group's own service.
"""
from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from typing import Any, cast

import pytest

from stel.mcp_server.authorization import (
    ClaimAuthorizationProvider,
    Principal,
    StaticPrincipalResolver,
)
from stel.mcp_server.contracts import (
    GetEntityNeighborsRequest,
    GetEntityNeighborsResponse,
    SearchContextRequest,
)
from stel.mcp_server.service import ContextService
from stel.sharing import redaction
from tests.support_group_template import RETRIES, ROLLOUTS, World, offered_hash
from tests.support_share import START, install_clock
from tests.support_share_sessions import document, exchange, read

pytestmark = pytest.mark.e2e

MODEL = "shares_search"
POLICY = """\
version: sharing_policy/v1
rules:
  - id: everything
    direction: out
    match:
      kind: [document, session]
    action: allow
    access_groups: [team, leads]
"""


def _session_id(number: int) -> str:
    return f"0f5a2c1e-0000-4aaa-8bbb-{number:012d}"


class Group(World):
    def share_with(self, name: str, text: str, *groups: str, session: Path | None = None) -> None:
        """Propose, wait out the hold, send, review and accept."""
        note = self.mine / "notes" / f"{name}.md"
        note.write_text(text, encoding="utf-8")
        policy = ("--org-policy", str(self.group / "sharing.yml"))
        landed = () if session is None else ("--session", str(session))
        audience = [part for group in groups for part in ("--access-group", group)]
        propose = ("share", "propose", str(note), *landed, *audience, *policy)
        shown = self.stel(*propose, project=self.mine)
        self.stel(*propose, "--accept", offered_hash(shown.output), project=self.mine)
        self.clock.now += timedelta(hours=24)
        file = self.root / f"{name}.json"
        what = landed or (str(note),)
        self.stel("share", "send", *what, "--output", str(file), *policy, project=self.mine)
        self.intake(file)

    def land_session(self, number: int, *used: str) -> Path:
        """A transcript on the person's own machine, which read `used`."""
        session = _session_id(number)
        landed = self.mine / "transcripts" / f"claude-code-{session}.json"
        reads = [read(list(used), "group")]
        landed.write_text(
            document(session, exchange(0, reads=reads)).model_dump_json(), encoding="utf-8"
        )
        return landed

    def share_session(self, number: int, words: str, *groups: str, used: tuple[str, ...]) -> None:
        text = f"# Session {words}\n\n## Finding\nExchanges: 0\n\nIt was about {words}.\n"
        self.share_with(
            f"session-{number}", text, *groups, session=self.land_session(number, *used)
        )

    def withdraw_session(self, number: int) -> None:
        self.clock.now += timedelta(hours=1)
        file = self.root / f"session-{number}-withdrawal.json"
        self.stel(
            "share", "withdraw", _session_id(number), "--output", str(file), project=self.mine
        )
        self.intake(file)

    def context_id(self, words: str) -> str:
        [(context_id,)] = self.rows(
            f"SELECT context_id FROM ours.document_chunks WHERE text LIKE '%{words}%'"
        )
        return context_id

    @contextmanager
    def reader(self, *groups: str) -> Iterator[Reader]:
        service = ContextService.from_project(
            self.group,
            principal_resolver=StaticPrincipalResolver(
                Principal(subject_id="ben", access_groups=groups)
            ),
            authorization=ClaimAuthorizationProvider(),
        )
        try:
            yield Reader(service)
        finally:
            service.close()


class Reader:
    def __init__(self, service: ContextService) -> None:
        self._service = service

    def session(self, words: str) -> str:
        """The entity id a search hit on a session's findings carries."""
        found = self._service.search_context(
            SearchContextRequest(model=MODEL, query=words, mode="text", detail="full")
        )
        assert found.error is None
        [entity] = found.results[0].entities
        assert (entity.namespace, entity.name) == ("stel", "shared_session")
        return entity.entity_id

    def walk(self, entity_id: str, *, hops: int = 3) -> GetEntityNeighborsResponse:
        """The whole neighborhood of a session: what it used, which other
        sessions used that, and what those used."""
        return self._service.get_entity_neighbors(
            GetEntityNeighborsRequest(model=MODEL, entity_id=entity_id, hops=hops)
        )


def _entities(answer: GetEntityNeighborsResponse) -> set[str]:
    assert answer.error is None and not answer.truncated
    return {end.entity_id for edge in answer.edges for end in (edge.source, edge.target)}


def _records(answer: GetEntityNeighborsResponse) -> set[str]:
    return {
        cast(list[str], end.entity_key)[1]
        for edge in answer.edges
        for end in (edge.source, edge.target)
        if end.name == "context_record"
    }


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, blank_pipeline: str) -> Group:
    """Two notes, and two shared sessions that both used the first of them."""
    monkeypatch.setattr(redaction, "SPACY_MODEL", blank_pipeline)
    clock = install_clock(monkeypatch)
    clock.now = START
    world = Group(tmp_path, clock)
    (world.group / "sharing.yml").write_text(POLICY, encoding="utf-8")
    world.share_with("retries", RETRIES, "team", "leads")
    world.share_with("rollouts", ROLLOUTS, "team", "leads")
    world.build()
    retries, rollouts = world.context_id("Marisol"), world.context_id("canary region")
    world.share_session(1, "walrus", "team", "leads", used=(retries, rollouts))
    world.share_session(2, "pelican", "team", "leads", used=(retries,))
    world.build()
    return world


def test_two_shared_sessions_are_joined_by_the_record_both_used(world: Group) -> None:
    retries, rollouts = world.context_id("Marisol"), world.context_id("canary region")
    with world.reader("team") as team:
        walrus, pelican = team.session("walrus"), team.session("pelican")
        answer = team.walk(walrus)
    assert walrus != pelican
    assert {(edge.hop, edge.relation_type, edge.direction) for edge in answer.edges} == {
        (1, "used", "outgoing"),
        (2, "used", "incoming"),
    }
    assert _records(answer) == {f"context:{retries}", f"context:{rollouts}"}
    assert _entities(answer) >= {walrus, pelican}
    # A reader has no use for the session's own id, so it is not given.
    assert _session_id(1) not in answer.model_dump_json()


def test_a_session_the_reader_may_not_know_of_changes_no_answer(world: Group) -> None:
    """The whole answer is the same with and without three sessions that used the
    same record: one never shared, one shared with another group, and one the
    policy stopped allowing. No count, id or edge can then tell of them."""
    retries, rollouts = world.context_id("Marisol"), world.context_id("canary region")
    with world.reader("team") as team:
        walrus, pelican = team.session("walrus"), team.session("pelican")
        before = [team.walk(entity).model_dump_json() for entity in (walrus, pelican)]

    world.land_session(3, retries, rollouts)
    world.share_session(4, "heron", "leads", used=(retries, rollouts))
    world.share_session(5, "ocelot", "team", used=(retries, rollouts))
    policy = world.group / "sharing.yml"
    policy.write_text(
        POLICY + "  - id: not-this-one\n    direction: out\n    match:\n"
        f"      kind: [session]\n      session: [{_session_id(5)}]\n    action: deny\n",
        encoding="utf-8",
    )
    world.build()

    with world.reader("leads") as leads:
        heron = leads.session("heron")
        # The control: whoever may read it is told, and it does join the others.
        assert heron in _entities(leads.walk(walrus))
    with world.reader("team") as team:
        assert [team.walk(entity).model_dump_json() for entity in (walrus, pelican)] == before
        # Asking for it by id is answered as an id that never was.
        assert team.walk(heron) == team.walk("0" * 32)
    # The unshared session and the refused one are in no table a reader is served from.
    subjects = world.rows("SELECT DISTINCT subject_entity_id FROM ours.session_map")
    assert {subject for (subject,) in subjects} == {walrus, pelican, heron}
    assert world.rows("SELECT count(DISTINCT entity_id) FROM ours.session_links") == [(3,)]


def test_a_reader_without_the_grant_sees_no_session(world: Group) -> None:
    with world.reader("team") as team:
        walrus = team.session("walrus")
        assert team.walk(walrus).edges
    with world.reader("sales") as sales:
        nothing = sales.walk(walrus)
        assert (nothing.error, nothing.edges, nothing.start) == (None, (), ())
        assert nothing == sales.walk("0" * 32)
    with world.reader() as nobody:
        denied = nobody.walk(walrus)
        assert denied.error is not None and denied.error.code == "not_found_or_denied"
        assert not denied.edges


def test_a_session_taken_back_leaves_the_map_at_once_and_the_table_at_the_next_build(
    world: Group,
) -> None:
    with world.reader("team") as team:
        walrus, pelican = team.session("walrus"), team.session("pelican")
        assert pelican in _entities(team.walk(walrus))
    built = f"SELECT count(*) FROM ours.session_map WHERE subject_entity_id = '{pelican}'"

    world.withdraw_session(2)

    # The row is still there: it is the read that leaves it out.
    assert world.rows(built) == [(1,)]
    with world.reader("team") as team:
        assert pelican not in _entities(team.walk(walrus))
        assert team.walk(pelican) == team.walk("0" * 32)
    world.build()
    assert world.rows(built) == [(0,)]
    assert world.rows(
        f"SELECT count(*) FROM ours.session_links WHERE entity_id = '{pelican}'"
    ) == [(0,)]


def test_a_record_taken_back_leaves_the_map_and_the_session_that_used_it_stays(
    world: Group,
) -> None:
    """The other end of an edge. It names the record in no column that ADR-0106
    looks at, so only the reader's own check of that end leaves it out."""
    retries, rollouts = world.context_id("Marisol"), world.context_id("canary region")
    named = f"SELECT count(*) FROM ours.session_map WHERE object_entity_key LIKE '%{rollouts}%'"

    world.withdraw("rollouts")

    assert world.rows(named) == [(1,)]
    with world.reader("team") as team:
        walrus = team.session("walrus")
        answer = team.walk(walrus)
        assert _records(answer) == {f"context:{retries}"}
        assert rollouts not in answer.model_dump_json()
    # A share that used it is somebody else's work: `stel revoke` ends all the same.
    world.stel("revoke", "--target", "local", project=world.group)
    assert world.rows(named) == [(0,)]
    with world.reader("team") as team:
        assert json.loads(team.walk(walrus).model_dump_json()) == json.loads(
            answer.model_dump_json()
        )


def test_a_project_from_before_the_map_can_add_it_as_the_reference_says(world: Group) -> None:
    """`raw_shares` is incremental, so its old rows have to be read again."""
    raw_shares = world.group / "models" / "raw_shares.yml"
    ours = [world.group / "models" / f"session_{name}.yml" for name in ("map", "links")]
    new = {path: path.read_text(encoding="utf-8") for path in (raw_shares, *ours)}
    raw_shares.write_text(
        "".join(
            line
            for line in new[raw_shares].splitlines(keepends=True)
            if "source_context_ids" not in line
        ),
        encoding="utf-8",
    )
    for path in ours:
        path.unlink()
    for table in ("raw_shares", "session_map", "session_links"):
        world.execute(f"DROP TABLE ours.{table}")
    world.stel("run", "--full-refresh", project=world.group)
    assert "source_context_ids" not in {
        name for (name, *_) in world.rows("DESCRIBE ours.raw_shares")
    }

    for path, text in new.items():
        path.write_text(text, encoding="utf-8")
    world.stel("run", "--select", "raw_shares", "--full-refresh", project=world.group)
    world.stel("run", project=world.group)

    with world.reader("team") as team:
        assert team.session("pelican") in _entities(team.walk(team.session("walrus")))


def test_integration_a_session_map_on_each_warehouse(
    warehouse: dict[str, Any] | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    blank_pipeline: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """One sequence for both warehouses, with a LanceDB index. BigQuery stores the
    list of a session that used no record as an empty array, and once refused a
    column that is empty in every row (issue #1134), as `valid_from` is in the map.

    Two builds are the fewest: a session can only name a record that was built, and
    the second build then writes to tables that are there."""
    monkeypatch.setattr(redaction, "SPACY_MODEL", blank_pipeline)
    clock = install_clock(monkeypatch)
    clock.now = START
    world = Group(tmp_path, clock)
    (world.group / "sharing.yml").write_text(POLICY, encoding="utf-8")
    world.move_to(warehouse)
    world.share("retries", RETRIES)
    world.build()
    retries = world.context_id("Marisol")
    world.share_session(1, "walrus", "team", used=(retries,))
    world.share_session(2, "pelican", "team", used=(retries,))
    world.share_session(3, "heron", "team", used=())
    world.build()
    # It used none, which is not the same as a list that was not read.
    assert "on the session map without the records" not in caplog.text

    with world.reader("team") as team:
        walrus, pelican, heron = map(team.session, ("walrus", "pelican", "heron"))
        answer = team.walk(walrus, hops=2)
        assert _records(answer) == {f"context:{retries}"}
        assert [edge.hop for edge in answer.edges] == [1, 2]
        assert _entities(answer) >= {walrus, pelican}
        alone = team.walk(heron, hops=2)
        assert (alone.error, alone.edges) == (None, ())
    with world.reader("sales") as sales:
        nothing = sales.walk(walrus, hops=2)
        assert (nothing.error, nothing.edges, nothing.start) == (None, (), ())

    # Neither a build nor a revoke from here on.
    world.withdraw_session(2)
    with world.reader("team") as team:
        answer = team.walk(walrus, hops=2)
        assert _records(answer) == {f"context:{retries}"}
        assert [edge.hop for edge in answer.edges] == [1]
        assert pelican not in _entities(answer)
    world.withdraw("retries")
    with world.reader("team") as team:
        assert team.walk(walrus, hops=2) == team.walk("0" * 32, hops=2)
        assert team.session("walrus") == walrus
    # The rows are there, so it is the read that leaves them out.
    assert world.rows("SELECT count(*) FROM ours.session_map") == [(2,)]
