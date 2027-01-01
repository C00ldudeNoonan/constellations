# The orchestrator conformance suite

stel has one command contract for orchestrators (ADR-0096): start `stel` as a
command, read one JSON result, and let stel decide what is retryable, what
needs a person and what is ready to refresh. An integration is a thin client of
that contract. This folder is how a client proves it: the same cases, run
unchanged by every integration package.

It is not a distribution. It is a folder the integrations' tests, and one of
stel's, put on the import path. It uses the standard library and pytest only.

## Run it from an integration

An integration supplies one function, `start(scenario) -> Session`, as the
fixture `conformance_driver` (`stel_conformance/contract.py`). A session builds
on request, twice at once when a case asks for that, runs a revoke, and reports
what the orchestrator did: the final state, the models
it reported as changed, the downstreams whose refresh it started, the text it
shows a person, and the metadata it stored. The command lines are not asked
for: the stub records what was really run.

```toml
# pyproject.toml
[tool.pytest.ini_options]
pythonpath = ["../conformance"]
```

```python
# tests/conftest.py
import pytest

pytest.register_assert_rewrite("stel_conformance.suite")


@pytest.fixture
def conformance_driver():
    return MySession  # called with a Scenario
```

```python
# tests/test_conformance.py
from stel_conformance.suite import *  # noqa: F403
```

`integrations/dagster-stel/tests/driver.py` and
`integrations/prefect-stel/tests/driver.py` are complete drivers.

## The stub, and why it cannot drift

`stub.py` stands in for `stel`. It replays results from `recordings/`, and
appends the arguments of every call to a file first.

The recordings are what real stel printed. `SEQUENCES` in `recordings.py` lists
each situation and how to put the project in it, and
`tests/test_conformance_recordings.py` at the repository root walks that list
with real stel on every run of stel's own suite and fails if a recording
differs. After a deliberate change to a result or to the manifest:

```bash
STEL_UPDATE_CONFORMANCE_RECORDINGS=1 uv run pytest -q tests/test_conformance_recordings.py
```

Times, durations, ids, versions and paths are replaced by fixed values, and the
same id keeps the same stand-in through a sequence, so a `data_version` that did
not change still reads as unchanged. The recorded manifests hold only what an
integration may read.

A few cases need stel to say something no healthy stel says: half a document, a
`schema_version` from the future, a missing row, a marker in a field outside the
allow-list. Those start from a recording and change it in the case, where the
change can be read. `retryable: true` is also set that way, because stel says it
only for a provider that asks to be called again.

## Real stel

The cases the ADR marks **R** run twice: against the stub, and against a real
stel on DuckDB when `STEL_CONFORMANCE_STEL` holds the command that starts one.
Without it, that half is skipped. The real stel is started through the stub,
which records the call and hands over, so the same assertions about command
lines hold.

## The cases

The test names carry the row numbers of the ADR's table.

| # | Case | Stub | Real stel |
|---|---|---|---|
| 1 | First build | yes | yes |
| 2 | Same build again | yes | yes |
| 3 | A model raises | yes | yes |
| 4 | The retry passes | yes | yes |
| 5 | A test fails, then is fixed | yes | yes |
| 6 | Deletion guard refuses | yes | yes |
| 7 | Approval passed through, then spent | yes | yes |
| 8 | `busy` twice, then success | yes | |
| 9 | `busy` for ever | yes | |
| 10 | `retryable` false, then true | yes | |
| 11 | `config_error` | yes | yes |
| 12 | Killed, with half a document | yes | |
| 13 | Cancel during a build | yes | yes |
| 14 | Two builds of one target at once, with the orchestrator's limit and without | yes | yes |
| 15 | A requested model has no row | yes | |
| 16 | Unknown `schema_version` | yes | |
| 17 | The refresh itself fails | yes | |
| 18 | Stale `run_results.json` | yes | |
| 19 | Markers outside the allow-list | yes | |
| 20 | Graph with and without a search model | yes | |
| 21 | A revoke, run twice | yes | |

Two differences from the table. The project's second and third models are
`full`, which stel writes on every build, so case 2 expects their downstreams to
refresh again and only the incremental model's to stay; and on Windows case 13
expects one Ctrl+Break, because Windows has no SIGINT to send to another
process group.

**Case 14** starts the second build while the first is held inside a model. With
the orchestrator's limit of one (a Dagster pool, a Prefect concurrency limit) the
case checks that stel was not started a second time until the first ended. Without
it, stel answers `busy`, and the second run fails and reports nothing.

**Case 21 has no real half.** Before there is something to revoke a share has to
land, and `stel intake` needs stel's `pii` extra to redact it. CI installs stel
without its extras for these packages. The recording is a real one: stel's own test
lands a share, accepts its withdrawal and runs `stel revoke` twice. The share in it
is a note.
A session is revoked by the same command.
