# dagster-stel

Run a [stel](https://github.com/C00ldudeNoonan/constellations) project from
Dagster.

`dagster-stel` starts `stel build --json` as a command, reads the one JSON
result stel prints, and reports what stel said: a materialization for each model
that changed, an observation for each that did not, a check from the model's
tests, and a refresh of each declared downstream asset when stel says it is
ready. It imports no stel code, so stel can live in another environment.

```python
import dagster as dg

from dagster_stel import StelProject, build_stel_assets

shop = StelProject(
    project_dir="/opt/pipelines/shop",
    command=["uv", "run", "--project", "/opt/stel", "stel"],
)

defs = dg.Definitions(assets=[build_stel_assets(shop)])
```

The full guide is
[Orchestrate stel with Dagster](https://github.com/C00ldudeNoonan/constellations/blob/master/docs/orchestration-dagster.md).
The design, and why the package is a thin client of a command contract, is
[ADR-0096](https://github.com/C00ldudeNoonan/constellations/blob/master/docs/adr/0096-stel-reports-what-happened-and-the-orchestrator-decides-when.md).

## Supported versions

| | |
|---|---|
| Python | 3.11 or later |
| Dagster | 1.11 or later, below 2 |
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

`tests/test_conformance.py` runs the cases in `../conformance`, which every
orchestrator integration must pass. They run against a stub `stel` that replays
results recorded from real stel. To also run the cases that need a real one, name
the command that starts it:

```bash
STEL_CONFORMANCE_STEL="uv run --project ../.. stel" uv run pytest -q
```
