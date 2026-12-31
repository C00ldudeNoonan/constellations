# prefect-stel

Run a [stel](https://github.com/C00ldudeNoonan/constellations) project from
Prefect.

`prefect-stel` starts `stel build --json` as a command, reads the one JSON result
stel prints, and does what stel said: it reports each model that changed as an
asset, retries only when stel says a retry can help, and refreshes each declared
downstream when stel says it is ready. It imports no stel code, so stel can live
in another environment.

```python
from prefect import flow

from prefect_stel import StelProject, build_stel

shop = StelProject(
    project_dir="/opt/pipelines/shop",
    command=["uv", "run", "--project", "/opt/stel", "stel"],
)


@flow
def build_shop() -> None:
    build_stel(shop, refresh={"support_marts": "dbt-support/nightly"})
```

The full guide is
[Orchestrate stel with Prefect](https://github.com/C00ldudeNoonan/constellations/blob/master/docs/orchestration-prefect.md).
The design, and why the package is a thin client of a command contract, is
[ADR-0096](https://github.com/C00ldudeNoonan/constellations/blob/master/docs/adr/0096-stel-reports-what-happened-and-the-orchestrator-decides-when.md).

## Supported versions

| | |
|---|---|
| Python | 3.11 or later |
| Prefect | 3.7 or later, below 4 |
| stel result (`run_results` `schema_version`) | 2 |
| `stel revoke` result (`schema_version`) | 1 |
| stel `manifest_version` | 6 and 7 |

A result or manifest of another version is refused, not guessed at.

## Development

From this folder, which has its own environment and lock file:

```bash
uv sync --locked
uv run ruff check
uv run ty check
uv run pytest -q
```

The tests start a Prefect server of their own on this machine, with a temporary
home and no telemetry. They need no account and never touch `~/.prefect`.

`tests/test_conformance.py` runs the cases in `../conformance`, which every
orchestrator integration must pass. They run against a stub `stel` that replays
results recorded from real stel. To also run the cases that need a real one, name
the command that starts it:

```bash
STEL_CONFORMANCE_STEL="uv run --project ../.. stel" uv run pytest -q
```

`manifest.py`, `process.py` and `result.py` know nothing of Prefect and are the
same files as in `../dagster-stel`. A test in stel's own suite fails if they
differ: make a change in both.
