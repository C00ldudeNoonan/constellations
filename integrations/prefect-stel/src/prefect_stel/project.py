"""The settings that point the integration at one stel project."""

from __future__ import annotations

import subprocess
from pathlib import Path

from prefect.blocks.core import Block
from pydantic import Field

from .manifest import Graph, load_graph
from .result import Launch


class StelProject(Block):
    """One stel project and target, and the command that starts stel.

    stel is not imported: `command` starts it, so it can live in another
    environment. Credentials stay in the stel profile and the process
    environment; there is no field for them here.

    It is a Prefect block, so it can be saved and loaded by name, and it works
    just as well built in the flow's own file.
    """

    _block_type_name = "Stel Project"
    _block_type_slug = "stel-project"

    project_dir: str = Field(description="The folder that holds `stel_project.yml`.")
    command: list[str] = Field(
        min_length=1,
        description=(
            'The command that starts stel, one item an argument: `["stel"]`, or '
            '`["uv", "run", "--project", "/opt/stel", "stel"]`.'
        ),
    )
    target: str | None = Field(
        default=None, description="Passed as `--target`. Defaults to the profile's own."
    )
    profiles_dir: str | None = Field(default=None, description="Passed as `--profiles-dir`.")
    manifest_path: str | None = Field(
        default=None, description="Defaults to `<project_dir>/target/manifest.json`."
    )
    max_retries: int = Field(
        default=3,
        ge=0,
        description="How many more times a build runs when stel says `busy` or `retryable`.",
    )
    retry_delay_seconds: float = Field(default=30.0, ge=0)
    stop_grace_seconds: float = Field(
        default=10.0,
        ge=0,
        description=(
            "How long a cancelled build has after SIGINT, and again after SIGTERM, "
            "before the whole process tree is killed."
        ),
    )
    slot_timeout_seconds: float = Field(
        default=3600.0,
        gt=0,
        description=(
            "How long to wait for this project's concurrency limit before the run fails. "
            "It has an end because a crashed run may not have given its slot back."
        ),
    )

    def launch(self) -> Launch:
        return Launch(
            command=tuple(self.command),
            project_dir=self.project_dir,
            profiles_dir=self.profiles_dir,
            target=self.target,
        )

    def manifest_file(self) -> Path:
        if self.manifest_path is not None:
            return Path(self.manifest_path)
        return Path(self.project_dir) / "target" / "manifest.json"

    def load_graph(self) -> Graph:
        return load_graph(self.manifest_file())

    def compile(self) -> None:
        """Run `stel compile`, which writes the manifest a build is planned from."""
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

    def scope(self, graph: Graph) -> str:
        """Names this project and target in what is kept between runs."""
        return graph.project if self.target is None else f"{graph.project}@{self.target}"

    def concurrency_limit(self, graph: Graph) -> str:
        """The global concurrency limit to create, with a limit of 1."""
        return "stel_" + self.scope(graph).replace("@", "_")

    def asset_key(self, graph: Graph, model: str) -> str:
        """`stel://<project>/<model>`, or `stel://<project>/<target>/<model>`.

        Prefect wants a URI. This one is known from the manifest alone, so it is
        the same for a search model, which has no table, and for a parent that
        this run did not build.
        """
        where = graph.project if self.target is None else f"{graph.project}/{self.target}"
        return f"stel://{where}/{model}"
