"""A session's repository identity, normalized and credential-free (issue #1038).

A sharing rule (ADR-0083) matches on a repository such as
`github.com/acme/platform`, so the HTTPS and SSH remotes of one repository
must give one value. The remote URL is untrusted text that can embed a user,
password or token (`https://x-access-token:...@github.com/...`), so it is
reduced to a lowercase host and path here, and the raw URL is never returned,
stored or put in a message. A remote this module cannot reduce to that shape
is `unrecognized_remote`, never stored as it was written.

Where the value comes from:

- A Codex rollout records the remote in `session_meta.git` when the session
  starts, so it is taken from the transcript (`source: transcript`).
- A Claude Code transcript records only the working directory. The remote is
  read from that checkout's git config at conversion time
  (`source: checkout`), so it describes the directory as it is now: a
  directory that was moved, deleted or re-pointed since gives an unknown or a
  different value, and `source` says which kind of evidence it is.

The checkout read parses the repository's own `config` file and runs no git
command: a transcript names the directory, and running git in a directory
someone else chose would execute its configured hooks and helpers. It does
not apply global or system config, `include` files or `insteadOf` rewrites.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

from .contract import RepositoryStatus, TranscriptRepository

# Several remotes: `origin` is the one a clone sets up and the one a fork's
# checkout points at its fork; with no `origin` and more than one remote,
# picking one would be a guess.
_PREFERRED_REMOTE = "origin"

# A session's distinct working directories beyond this many are not read.
_MAX_DIRECTORIES = 16

# A repository config is small; anything larger is not read.
_MAX_CONFIG_BYTES = 1 << 20

_URL_SCHEMES = frozenset({"https", "http", "ssh", "git", "git+ssh", "ssh+git"})
# scheme://[userinfo@]host[:port][/path]. The userinfo match is greedy up to
# the last `@` before the path, so a password holding a raw `@` cannot leave
# part of itself in the host.
_URL = re.compile(
    r"^(?P<scheme>[A-Za-z][A-Za-z0-9+.-]*)://(?:[^/?#]*@)?"
    r"(?P<host>[^/?#:@]+)(?::\d*)?(?P<path>/[^?#]*)?$"
)
# scp-like `[user@]host:path`. A one-letter host is a Windows drive (`C:\x`).
_SCP = re.compile(r"^(?:[^@/\\]+@)?(?P<host>[A-Za-z0-9.-]{2,}):(?P<path>[^\\]*)$")
_HOST = re.compile(r"^[a-z0-9](?:[a-z0-9-]*[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]*[a-z0-9])?)*$")
_SEGMENT = re.compile(r"^[a-z0-9_.~-]+$")

_SECTION = re.compile(r"^\s*\[\s*([A-Za-z0-9.-]+)(?:\s+\"((?:[^\"\\]|\\.)*)\")?\s*\]")
_URL_KEY = re.compile(r"^\s*url\s*=\s*(.*)$", re.IGNORECASE)


def normalize_remote(url: str) -> str | None:
    """`host/path` for a remote URL, lowercase and without `.git`, or None.

    `https://token@github.com/Acme/Platform.git`,
    `git@github.com:acme/platform.git` and
    `ssh://git@github.com:22/acme/platform` all give
    `github.com/acme/platform`. Any user, password, token and port is
    dropped. A local path, a `file://` URL, or a host or path with characters
    outside a plain hostname and path is None.
    """
    text = url.strip()
    match = _URL.match(text)
    if match is not None:
        if match.group("scheme").lower() not in _URL_SCHEMES:
            return None
        host, path = match.group("host"), match.group("path") or ""
    else:
        scp = _SCP.match(text)
        if scp is None or "://" in text:
            return None
        host, path = scp.group("host"), scp.group("path")
    host = host.lower()
    if _HOST.match(host) is None:
        return None
    path = path.strip("/").lower()
    path = path.removesuffix(".git").rstrip("/")
    segments = path.split("/") if path else []
    if not segments or any(
        _SEGMENT.match(segment) is None or segment in (".", "..") for segment in segments
    ):
        return None
    return "/".join([host, *segments])


def repository_from_remote(url: str | None) -> TranscriptRepository:
    """The remote a transcript recorded, as a repository. `url` is None when
    the transcript recorded git state but no remote."""
    if url is None:
        return TranscriptRepository(identity=None, status="no_remote", source="transcript")
    identity = normalize_remote(url)
    if identity is None:
        return TranscriptRepository(
            identity=None, status="unrecognized_remote", source="transcript"
        )
    return TranscriptRepository(identity=identity, status="known", source="transcript")


def repository_from_checkouts(directories: tuple[str, ...]) -> TranscriptRepository:
    """The repository the session's working directories belong to.

    Every directory must resolve to the same answer. A session that worked in
    two repositories, or in one that resolves and one that no longer does,
    is `several_repositories`: which of them a rule should see is not known.
    """
    if not directories:
        return TranscriptRepository(identity=None, status="no_directory", source=None)
    if len(directories) > _MAX_DIRECTORIES:
        return TranscriptRepository(
            identity=None, status="several_repositories", source="checkout"
        )
    answers = {_read_checkout(directory) for directory in directories}
    if len(answers) > 1:
        return TranscriptRepository(
            identity=None, status="several_repositories", source="checkout"
        )
    return answers.pop()


def _read_checkout(directory: str) -> TranscriptRepository:
    start = Path(directory)
    if not start.is_absolute() or not start.is_dir():
        return _checkout("missing_directory")
    git_dir = _git_dir(start)
    if isinstance(git_dir, str):
        return _checkout(git_dir)
    common = _common_dir(git_dir)
    if common is None:
        return _checkout("unreadable")
    text = _small_text(common / "config")
    if text is None:
        return _checkout("unreadable")
    remotes, has_include = _remote_urls(text)
    if not remotes:
        # A remote can live in an included file this reader does not follow.
        return _checkout("unreadable" if has_include else "no_remote")
    if _PREFERRED_REMOTE in remotes:
        url = remotes[_PREFERRED_REMOTE]
    elif len(remotes) == 1:
        url = next(iter(remotes.values()))
    else:
        return _checkout("several_remotes")
    identity = normalize_remote(url)
    if identity is None:
        return _checkout("unrecognized_remote")
    return TranscriptRepository(identity=identity, status="known", source="checkout")


def _checkout(status: RepositoryStatus) -> TranscriptRepository:
    return TranscriptRepository(identity=None, status=status, source="checkout")


def _git_dir(start: Path) -> Path | RepositoryStatus:
    """The git directory for `start`, found the way git does: the nearest
    `.git` at or above it. A `.git` file (a linked worktree or a submodule)
    names its git directory on a `gitdir:` line. A symlinked `.git` is not
    followed."""
    for directory in (start, *start.parents):
        candidate = directory / ".git"
        if candidate.is_symlink():
            return "unreadable"
        if candidate.is_dir():
            return candidate
        if candidate.is_file():
            return _gitdir_file_target(candidate)
    return "not_a_repository"


def _gitdir_file_target(dot_git: Path) -> Path | RepositoryStatus:
    text = _small_text(dot_git)
    if text is None:
        return "unreadable"
    prefix, _, target = text.partition("\n")[0].partition(":")
    if prefix.strip() != "gitdir" or not target.strip():
        return "unreadable"
    path = Path(target.strip())
    path = path if path.is_absolute() else dot_git.parent / path
    return path if path.is_dir() else "unreadable"


def _common_dir(git_dir: Path) -> Path | None:
    """Where the config is. A linked worktree's git directory keeps it in the
    main repository's, named by a `commondir` file."""
    commondir = git_dir / "commondir"
    if not commondir.exists():
        return git_dir
    text = _small_text(commondir)
    if text is None or not text.strip():
        return None
    target = Path(text.strip())
    return target if target.is_absolute() else git_dir / target


def _small_text(path: Path) -> str | None:
    """A regular, readable, non-symlink file's text, or None. A transcript
    names the directory, so what is in it is not trusted to be small."""
    if path.is_symlink() or not path.is_file() or not os.access(path, os.R_OK):
        return None
    if path.stat().st_size > _MAX_CONFIG_BYTES:
        return None
    return path.read_text(encoding="utf-8", errors="replace")


def _remote_urls(text: str) -> tuple[dict[str, str], bool]:
    """Each `[remote "<name>"]` section's first `url`, and whether the config
    includes another file."""
    remotes: dict[str, str] = {}
    has_include = False
    current: str | None = None
    for line in text.splitlines():
        section = _SECTION.match(line)
        if section is not None:
            name = section.group(1).lower()
            has_include = has_include or name in ("include", "includeif")
            current = section.group(2) if name == "remote" else None
            continue
        if current is None or current in remotes:
            continue
        key = _URL_KEY.match(line)
        if key is not None:
            remotes[current] = _config_value(key.group(1))
    return remotes, has_include


def _config_value(raw: str) -> str:
    """A git config value with its quotes and trailing comment removed."""
    value: list[str] = []
    quoted = False
    for char in raw:
        if char == '"':
            quoted = not quoted
            continue
        if char in "#;" and not quoted:
            break
        value.append(char)
    return "".join(value).strip()
