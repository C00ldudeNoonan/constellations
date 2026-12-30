"""`stel revoke`: finish every withdrawal `stel intake` has accepted (issue #1127,
ADR-0103, and the command contract of ADR-0096).

stel decides what is due: every tombstone that is not completed. The caller
passes no list and no age. For each one the command

1. checks that the tombstone and the landed row belong to the same owner;
2. records the ids the project gave to what it built, and only then removes a
   landed row that is still there;
3. builds every model that is built from the landed shares, which removes the
   rows and the index entries and builds a summary of several shares again;
4. looks for those ids everywhere, and completes the tombstone only if the build
   passed and nothing was found.

A command that stops at any point leaves the tombstone due, so running it again
continues. Nothing here sends a message to anybody: the result is the
operator's, and a file for the person is left in `.stel/revocations/`.
"""
from __future__ import annotations

import dataclasses
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from ..adapters.base import WarehouseAdapter
from ..command_result import (
    SUCCESS,
    Outcome,
    ResultError,
    Verdict,
    run_verdict,
    with_envelope,
)
from ..compiler import validate_project_contract
from ..config import load_project
from ..config.model import ModelConfig
from ..config.project import ProjectConfig
from ..downstream import downstream_report
from ..interrupts import interruption_requested
from ..paths import is_link
from ..profile import ResolvedProfile, apply_source_path_overrides, resolve_profile
from ..runner import BuildResult, build_project
from ..sharing.derived import Derived, derived_work
from ..sharing.landing import LANDING_RELATION, LandingError, read_landed, remove
from ..sharing.private_files import PRIVATE_DIR, write_private
from ..sharing.reach import Found, Reach, index_leftovers, leftovers, reach_of, trace
from ..sharing.revocations import Revocation, read_revocations, write_revocations
from ..sharing.submission import visible_text
from ..sharing.warehouse_access import ShareWarehouseError, reading, writing
from .context import ConfigClickError

log = logging.getLogger(__name__)

REVOKE_SCHEMA_VERSION = 1
NOTICE_DIR = PRIVATE_DIR / "revocations"

Status = Literal["finished", "unfinished", "unverified"]

LIMITS = (
    "Copies made before this: share files, clones, exports, and tables or dashboards "
    "outside stel, including the downstream names above. A refresh does not prove that "
    "a copy is gone.",
    "The warehouse's own history (time travel, fail-safe, backups) and old versions kept "
    "by a search store or its mirror, for as long as each is set to keep them.",
    "Provider caches, embedding caches, query logs and transcripts on any machine, and "
    "whatever a model provider keeps.",
    "Answers that people or agents have already read, and what they did with them.",
)


@dataclass
class RevokedShare:
    revocation: Revocation
    status: Status = "unfinished"
    # Rows and index entries still there. None until they have been looked for.
    left: dict[str, int] | None = None
    derived: tuple[Derived, ...] = ()


@dataclass
class RevokeRun:
    """What one `stel revoke` has done so far, for whichever way it ends."""

    invocation_id: str
    shares: list[RevokedShare] = field(default_factory=list)
    build: BuildResult = field(default_factory=BuildResult)
    notices: list[Path] = field(default_factory=list)

    def payload(self, verdict: Verdict) -> dict[str, Any]:
        """The JSON result. An orchestrator keeps it for a long time, so it names a
        share by its id and has no owner, session id, title or text."""
        counts = dict.fromkeys(("finished", "unfinished", "unverified"), 0)
        for share in self.shares:
            counts[share.status] += 1
        payload = {
            "metadata": {
                "schema_version": REVOKE_SCHEMA_VERSION,
                "invocation": "revoke",
                "generated_at": datetime.now(UTC).isoformat(),
                "counts": {**counts, "due": len(self.shares)},
            },
            "revocations": [
                {
                    "share_id": share.revocation.share_id,
                    "kind": share.revocation.kind,
                    "status": share.status,
                    "found": share.revocation.found,
                    "left": share.left,
                    "review": [dataclasses.asdict(item) for item in share.derived],
                }
                for share in self.shares
            ],
            "downstream": self.downstream(),
        }
        return with_envelope(payload, invocation_id=self.invocation_id, verdict=verdict)

    def downstream(self) -> list[dict[str, Any]]:
        """What `stel build` would report: who reads a model that this run built."""
        record = self.build
        if record.context is None or record.selected is None:
            return []
        return downstream_report(
            record.context.project,
            selected=record.selected,
            results=record.run_results,
            tested=record.tested,
            failed_tests=[t.model_name for t in record.test_results if t.is_hard_failure],
            versions_before=record.versions_before,
        )


def empty_payload() -> dict[str, Any]:
    return RevokeRun("").payload(SUCCESS)


@dataclass(frozen=True)
class _Project:
    config: ProjectConfig
    models: list[ModelConfig]
    resolved: ResolvedProfile
    reach: Reach


def revoke(
    project_dir: Path,
    *,
    target: str | None,
    profiles_dir: Path | None,
    run: RevokeRun,
    now: datetime,
) -> Verdict:
    """Finish everything that is due, filling `run` along the way."""
    project = _load(project_dir, target=target, profiles_dir=profiles_dir)
    warehouse = project.resolved.warehouse
    with reading(warehouse, project_dir) as adapter:
        due = [] if adapter is None else _due(adapter)
    if not due:
        return SUCCESS
    run.shares = [RevokedShare(revocation) for revocation in due]
    with writing(warehouse, project_dir) as adapter:
        _start(adapter, project.reach, run)
    built = _build(project_dir, project, target=target, profiles_dir=profiles_dir, run=run)
    with writing(warehouse, project_dir) as adapter:
        _look_for_what_is_left(adapter, project, project_dir, run)
        finished = [
            share
            for share in run.shares
            if built.outcome is Outcome.SUCCESS and share.status != "unverified" and not share.left
        ]
        # Before the tombstones are completed: a notice that could not be written
        # leaves them due, so the next run writes it.
        _write_notices(project_dir, run, finished=finished)
        write_revocations(
            adapter,
            [dataclasses.replace(share.revocation, completed_at=now) for share in finished],
        )
    # Only now: a run that failed before this reports them as they are, unfinished.
    for share in finished:
        share.status = "finished"
    return _verdict(built, run)


def _load(project_dir: Path, *, target: str | None, profiles_dir: Path | None) -> _Project:
    config, sources, models = load_project(project_dir)
    if config.personal:
        raise ConfigClickError(
            "this is a personal project (`personal: true`), and `stel revoke` runs in a "
            "group's. To take back what you shared, use `stel share withdraw`"
        )
    validate_project_contract(config, sources, models, project_dir)
    resolved = resolve_profile(config, project_dir, target=target, profiles_dir=profiles_dir)
    if target is None:
        raise ConfigClickError(
            "`stel revoke` needs an explicit --target: it deletes what people took back. This "
            f"profile would have used '{resolved.target_name}'"
        )
    sources = apply_source_path_overrides(sources, resolved)
    return _Project(config, models, resolved, reach_of(sources, models))


def _due(adapter: WarehouseAdapter) -> list[Revocation]:
    return [item for item in read_revocations(adapter) if item.completed_at is None]


def _start(adapter: WarehouseAdapter, reach: Reach, run: RevokeRun) -> None:
    """Under the claim: check the owner, record what was built, remove the row."""
    current = {item.share_id: item for item in _due(adapter)}
    # One that another run finished since is not due any more.
    run.shares = [
        RevokedShare(current[share.revocation.share_id])
        for share in run.shares
        if share.revocation.share_id in current
    ]
    landed: set[str] = set()
    for share in run.shares:
        share_id = share.revocation.share_id
        if not share.revocation.key_matches_owner:
            share.status = "unverified"
            continue
        try:
            row = read_landed(adapter, share_id)
        except LandingError as error:
            log.warning("%s", error)
            share.status = "unverified"
            continue
        if row is not None:
            landed.add(share_id)
    ours = [share for share in run.shares if share.status != "unverified"]
    found = {
        share.revocation.share_id: Found(
            {share.revocation.share_id, *share.revocation.traced_ids},
            mixed=set(share.revocation.mixed_ids),
        )
        for share in ours
    }
    if found:
        trace(adapter, reach, found)
    for share in ours:
        share.revocation = share.revocation.with_trace(found[share.revocation.share_id])
    write_revocations(adapter, [share.revocation for share in ours])
    for share_id in sorted(landed):
        remove(adapter, share_id)


def _build(
    project_dir: Path,
    project: _Project,
    *,
    target: str | None,
    profiles_dir: Path | None,
    run: RevokeRun,
) -> Verdict:
    if not project.reach.models or all(share.status == "unverified" for share in run.shares):
        return SUCCESS
    record = build_project(
        project_dir,
        select=" ".join(project.reach.models),
        target=target,
        profiles_dir=profiles_dir,
        invocation_id=run.invocation_id,
        record=run.build,
    )
    verdict = run_verdict(
        record.run_results,
        skipped=record.skipped,
        failed_tests=[t.model_name for t in record.test_results if t.is_hard_failure],
        failures=record.failures,
    )
    if verdict.error is not None and interruption_requested():
        # The signal ended a model that reported it instead of raising.
        raise KeyboardInterrupt
    return verdict


def _look_for_what_is_left(
    adapter: WarehouseAdapter, project: _Project, project_dir: Path, run: RevokeRun
) -> None:
    ours = [share for share in run.shares if share.status != "unverified"]
    derived = derived_work(
        adapter,
        [share.revocation for share in ours],
        models=project.models,
        project_dir=project_dir,
    )
    needles: dict[str, set[str]] = {}
    for share in ours:
        revocation = share.revocation
        share.derived = derived[revocation.share_id]
        ids = {revocation.share_id, *revocation.traced_ids}
        if not any(item.type == "same_content" for item in share.derived):
            # Otherwise the hash finds the other sender's row, which stays.
            ids |= {
                value
                for value in (revocation.submitted_content_hash, revocation.content_hash)
                if value is not None
            }
        needles[revocation.share_id] = ids
    if not needles:
        return
    tables = leftovers(adapter, project.reach, needles)
    indexes = index_leftovers(
        adapter, project.reach, needles, project=project.config, resolved=project.resolved
    )
    for share in ours:
        share_id = share.revocation.share_id
        share.left = {**tables[share_id], **indexes[share_id]}


def _verdict(built: Verdict, run: RevokeRun) -> Verdict:
    unverified = [share for share in run.shares if share.status == "unverified"]
    if unverified:
        return Verdict(
            Outcome.FAILED,
            ResultError(
                "revocation_unverified",
                f"{len(unverified)} revocation(s) name an owner that their share does not "
                "belong to. Nothing of theirs was deleted.",
                False,
                f"Something other than stel wrote to `{LANDING_RELATION}` or to "
                "`stel_share_revocations`. Compare the rows, then correct the wrong one.",
            ),
        )
    if built.outcome is not Outcome.SUCCESS:
        return built
    left = {relation for share in run.shares for relation in share.left or {}}
    if left:
        return Verdict(
            Outcome.FAILED,
            ResultError(
                "revocation_incomplete",
                "The build passed, and what was taken back is still in: "
                f"{', '.join(sorted(left))}.",
                False,
                "Run `stel build --full-refresh --select <model>` for each model named, and "
                "drop a `stel_test_failures__` or staging table that is named. Then run "
                "`stel revoke` again.",
            ),
        )
    return SUCCESS


# --- the notice for the person -------------------------------------------------


class NoticeError(ShareWarehouseError):
    """A notice could not be written, so what it is about stays due."""


def _write_notices(
    project_dir: Path, run: RevokeRun, *, finished: Sequence[RevokedShare]
) -> None:
    """One file for each thing a person took back."""
    try:
        _write_notice_files(project_dir, run, finished=finished)
    except OSError as error:
        raise NoticeError(
            f"could not write the notices in {project_dir / NOTICE_DIR} "
            f"({type(error).__name__}). Make the folder writable, then run `stel revoke` again"
        ) from None


def _write_notice_files(
    project_dir: Path, run: RevokeRun, *, finished: Sequence[RevokedShare]
) -> None:
    folder = project_dir / NOTICE_DIR
    for part in (folder.parent, folder):
        if is_link(part):
            raise NoticeError(f"Refusing to write a notice through a link: {part}")
        part.mkdir(mode=0o700, exist_ok=True)
    groups: dict[tuple[str, str], list[RevokedShare]] = {}
    for share in run.shares:
        if share.status != "unverified":
            key = (share.revocation.owner_subject, share.revocation.origin_id)
            groups.setdefault(key, []).append(share)
    downstream = [entry["name"] for entry in run.downstream()]
    for shares in groups.values():
        path = folder / f"{shares[0].revocation.share_id}.txt"
        if is_link(path):
            raise NoticeError(f"Refusing to write a notice through a link: {path}")
        written = notice(
            shares, finished=all(share in finished for share in shares), downstream=downstream
        )
        text, _ = visible_text(written, encoding="utf-8")
        write_private(path, text.encode("utf-8"))
        run.notices.append(path)


def notice(
    shares: Sequence[RevokedShare], *, finished: bool, downstream: Sequence[str]
) -> str:
    """What a person is told about what they took back. It never quotes it."""
    first = shares[0].revocation
    what = "note" if first.kind == "document" else "agent session"
    lines = [
        f"You took back a shared {what}: {first.origin_id}",
        f"Shared by {first.owner_subject}. Accepted {first.revoked_at:%Y-%m-%d %H:%M} UTC.",
        "",
        "Finished: it was deleted, and a search for it by id found nothing."
        if finished
        else "NOT FINISHED: some of it may still be readable. The operator has to act.",
        "It is blocked, so the same share cannot be accepted again.",
    ]
    for share in shares:
        lines += ["", f"Its {share.revocation.kind} (share {share.revocation.share_id})"]
        left = share.left
        for relation in sorted({*share.revocation.found, *(left or {})}):
            remaining = "not checked" if left is None else str(left.get(relation, 0))
            before = share.revocation.found.get(relation)
            shown = "" if before is None else f"{before} row(s) held it; "
            lines.append(f"  {relation}: {shown}still there: {remaining}")
    review = [describe(item) for share in shares for item in share.derived]
    lines += ["", "Not undone. A person has to look at these:"]
    lines += [f"  {line}" for line in dict.fromkeys(review)]
    lines += [f"  {name} is built from stel's tables and may hold a copy" for name in downstream]
    lines.append("  Pull requests, proposals and documents that used it: stel has no record")
    lines += ["", "stel cannot reach:", *(f"  {limit}" for limit in LIMITS), ""]
    return "\n".join(lines)


def describe(item: Derived) -> str:
    match item.type:
        case "citing_share":
            return f"share {item.name} says it used this one as a source"
        case "same_content":
            return f"share {item.name} holds the same content, landed by another sender"
        case "golden_query":
            return f"golden query {item.query_id} of model {item.name} rests on it"
        case "golden_set_unreadable":
            return f"the golden set of model {item.name} could not be read, so it was not checked"

