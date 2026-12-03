"""Filesystem boundary policy for project-configured paths (issue #65).

Paths declared in project YAML ship with a repo, so a third-party project
could otherwise read, write, or delete anywhere the operator can. Policy:

- Project-YAML paths are confined to the project directory. Escaping is a
  ConfigError (exit 2) unless the declaring block opts in with
  `external: true` (sources, ml.artifact) — layout paths and model-level llm
  cache paths have no opt-in.
- profiles.yml paths (warehouse, llm cache) are trusted operator-local
  config, like dbt's. `stel clean` does not invoke warehouse cleanup.
"""
from __future__ import annotations

import os
import stat
from pathlib import Path

from .config.loader import ConfigError

# A reparse tag with this bit set names another path (symlink, junction/mount
# point, and any other redirecting tag). Tags without it -- OneDrive and other
# cloud placeholders, dedup -- are ordinary files and directories.
_REPARSE_NAME_SURROGATE = 0x20000000


def is_link_stat(info: os.stat_result) -> bool:
    """True when an lstat/`entry.stat(follow_symlinks=False)` result is a link.

    `S_ISLNK` is False for a Windows directory junction, and `os.walk`-style
    guards built on it (`is_symlink()`) descend through one to a folder outside
    the tree (issue #851). A junction is a reparse point whose tag redirects, so
    it is a link here, refused or skipped wherever a symlink is."""
    if stat.S_ISLNK(info.st_mode):
        return True
    return bool(getattr(info, "st_reparse_tag", 0) & _REPARSE_NAME_SURROGATE)


def is_link(path: Path) -> bool:
    """`Path.is_symlink()` that also reports a Windows junction. False if absent."""
    if not path.exists(follow_symlinks=False):
        return False
    return is_link_stat(path.lstat())


def entry_is_link(entry: os.DirEntry[str]) -> bool:
    """`DirEntry.is_symlink()` that also reports a Windows junction."""
    return entry.is_symlink() or is_link_stat(entry.stat(follow_symlinks=False))


def resolve_within_project(
    path: Path | str,
    project_dir: Path,
    *,
    surface: str,
    external: bool = False,
    hint: str | None = None,
) -> Path:
    """Resolve `path` against `project_dir` and enforce the boundary.

    Absolute inputs pass through pathlib join semantics untouched; `.resolve()`
    canonicalizes `..` and symlinks, so a link escaping the project is caught
    the same as a literal traversal."""
    resolved = (project_dir / Path(path)).resolve()
    if external:
        return resolved
    if not resolved.is_relative_to(project_dir.resolve()):
        raise ConfigError(
            f"{surface} '{path}' resolves outside the project directory: "
            f"{resolved}. stel confines project-configured paths to the "
            f"project. {hint or 'Move it inside the project directory.'}"
        )
    return resolved


def is_within_project(path: Path, project_dir: Path) -> bool:
    return path.resolve().is_relative_to(project_dir.resolve())


def resolve_module_file(module: str, project_dir: Path) -> Path:
    """Resolve a dotted module path (e.g. 'transforms.summarize') to a .py file
    relative to the project directory.

    Lives here, not in `versioning.py` where it originated, so both
    `versioning.py` and `transforms/runner.py` can import it without a cycle:
    `transforms/runner.py` already depended on it, and `versioning.py` needs
    to call into `transforms` to fold a built-in transform's own version
    identity (e.g. an entity-linking resolver's version) into `code_version`
    (issue #627 review) — this module has no dependency on either."""
    parts = module.split(".")
    relative_path = Path(*parts).with_suffix(".py")
    return resolve_within_project(
        relative_path,
        project_dir,
        surface=f"Python module '{module}'",
    )
