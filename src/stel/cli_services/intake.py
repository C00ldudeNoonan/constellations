"""`stel intake` operations (issue #1068, ADR-0087).

The command's own part is thin: read the file, load the group's project and
policy, and name the sender and the operator. `sharing.intake.receive_share`
does the checks and the write.

A CLI step that must not become an MCP tool: an agent that has read a hostile
document could then put it in front of everyone in the group.
"""
from __future__ import annotations

import os
import stat
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import click

from ..adapters import AdapterError
from ..config import load_project
from ..config.sharing import (
    SHARING_POLICY_FILENAME,
    SharingPolicy,
    SharingPolicyError,
    load_sharing_policy,
)
from ..env import INTAKE_ACTOR_ENV, actor_name
from ..paths import is_link_stat
from ..profile import ProfileError, apply_source_path_overrides, resolve_profile
from ..sharing.evaluate import PolicyUnavailable
from ..sharing.intake import (
    Group,
    Sender,
    SessionWithdrawalReview,
    SubmissionReview,
    WithdrawalReview,
    receive_share,
)
from ..sharing.landing import LandingError
from ..sharing.submission import MAX_FILE_BYTES
from ..sharing.warehouse_access import ShareWarehouseError
from .context import ConfigClickError


@dataclass(frozen=True)
class IntakeReport:
    review: SubmissionReview | WithdrawalReview | SessionWithdrawalReview
    target: str
    warehouse: str


def intake(
    project_dir: Path,
    *,
    profiles_dir: Path | None,
    target: str | None,
    file: Path,
    sender: str,
    accept: str | None,
    not_a_credential: str | None,
    now: datetime,
) -> IntakeReport:
    try:
        checked_sender = Sender(subject=sender, verified_by="operator")
    except ValueError as error:
        raise ConfigClickError(f"--from: {error}") from None
    project, sources, models = load_project(project_dir)
    try:
        resolved = resolve_profile(project, project_dir, target=target, profiles_dir=profiles_dir)
        # The paths a build reads: a withdrawal follows them downstream.
        sources = apply_source_path_overrides(sources, resolved)
    except ProfileError as error:
        raise ConfigClickError(str(error)) from error
    if accept is not None and target is None:
        raise ConfigClickError(
            "`stel intake --accept` needs an explicit --target: it changes what the group can "
            f"read. This profile would have used '{resolved.target_name}'"
        )
    policy: SharingPolicy | PolicyUnavailable
    policy_error: str | None = None
    try:
        policy = load_sharing_policy(project_dir / SHARING_POLICY_FILENAME, layer="org")
    except SharingPolicyError as error:
        policy, policy_error = PolicyUnavailable(error.problem), str(error)
    try:
        review = receive_share(
            read_share_file(file),
            sender=checked_sender,
            group=Group(
                project=project,
                project_dir=project_dir,
                sources=sources,
                models=models,
                warehouse=resolved.warehouse,
                policy=policy,
                policy_error=policy_error,
            ),
            accept=accept,
            not_a_credential=not_a_credential,
            accepted_by=actor_name(INTAKE_ACTOR_ENV),
            now=now,
        )
    except (ShareWarehouseError, LandingError, AdapterError) as error:
        raise click.ClickException(str(error)) from None
    warehouse = f"{resolved.warehouse.type} {resolved.warehouse.storage_location()}".strip()
    return IntakeReport(review=review, target=resolved.target_name, warehouse=warehouse)


def read_share_file(path: Path) -> bytes:
    """At most one byte over the limit, from a regular file that is not a link."""
    if not path.exists(follow_symlinks=False):
        raise ConfigClickError(f"{path} does not exist")
    try:
        before = path.lstat()
        if is_link_stat(before) or not stat.S_ISREG(before.st_mode):
            raise ConfigClickError(f"{path} is a link or not a regular file")
        descriptor = os.open(
            path, os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
        )
        with os.fdopen(descriptor, "rb") as source:
            if not os.path.samestat(before, os.fstat(descriptor)):
                raise ConfigClickError(f"{path} changed while it was being opened")
            return source.read(MAX_FILE_BYTES + 1)
    except OSError as error:
        raise ConfigClickError(f"Could not read {path} ({type(error).__name__})") from None
