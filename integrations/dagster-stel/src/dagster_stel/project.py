"""The settings that point the integration at one stel project."""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import dagster as dg

from .manifest import Graph, load_graph
from .result import Launch


@dataclass(frozen=True)
class StelProject:
    """One stel project and target, and the command that starts stel.

    stel is not imported: `command` starts it, so it can live in another
    environment (`["uv", "run", "--project", "/opt/stel", "stel"]`, or the path
    of a `stel` executable). Credentials stay in the stel profile and the
    process environment; there is no setting for them here.
    """

    project_dir: Path | str
    command: Sequence[str]
    target: str | None = None
    profiles_dir: Path | str | None = None
    manifest_path: Path | str | None = None
    """Defaults to `<project_dir>/target/manifest.json`."""
    source_name: str | None = None
    """The dbt source the tables are declared under: the first part of every
    asset key. Defaults to `dbt_ml_<project>`, as `stel emit-dbt-sources` does;
    set it when that command is run with `--source-name`."""
    max_retries: int = 3
    """How many more times a build runs when stel says `busy` or `retryable`."""
    retry_delay_seconds: float = 30.0
    stop_grace_seconds: float = 10.0
    """How long a cancelled build has after SIGINT, and again after SIGTERM,
    before the whole process tree is killed."""

    def launch(self) -> Launch:
        profiles_dir = None if self.profiles_dir is None else str(self.profiles_dir)
        return Launch(
            command=tuple(self.command),
            project_dir=str(self.project_dir),
            profiles_dir=profiles_dir,
            target=self.target,
        )

    def manifest_file(self) -> Path:
        if self.manifest_path is not None:
            return Path(self.manifest_path)
        return Path(self.project_dir) / "target" / "manifest.json"

    def load_graph(self) -> Graph:
        return load_graph(self.manifest_file())

    def compile(self) -> None:
        """Run `stel compile`, which writes the manifest the assets are loaded
        from. For a build step or local development, not for every code load."""
        done = subprocess.run(
            self.launch().arguments("compile"),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if done.returncode != 0:
            raise RuntimeError(
                f"`stel compile` failed with exit code {done.returncode}:\n{done.stderr}"
            )

    def asset_key(self, graph: Graph, model: str) -> dg.AssetKey:
        """`[source, table]`, the key dagster-dbt gives the same table as a dbt source."""
        return dg.AssetKey([self.source_name or f"dbt_ml_{graph.project}", model])

    def scope(self, graph: Graph) -> str:
        """Names this project and target on the runs that build it."""
        return graph.project if self.target is None else f"{graph.project}@{self.target}"

    def pool(self, graph: Graph) -> str:
        """The pool that everything writing to this project and target shares."""
        return "stel_" + self.scope(graph).replace("@", "_")
