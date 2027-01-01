# Orchestrate stel with Prefect (`prefect-stel`)

`prefect-stel` runs a stel project from Prefect. It starts `stel build --json` as
a command, reads the one JSON result stel prints, and does what stel said:
reports the models that changed as assets, retries only what stel says is worth
retrying, and refreshes each declared downstream when it is due. It decides
nothing stel already decided. Retry rules, deletion guards and readiness stay in
stel ([JSON results](reference.md#json-results), ADR-0096).

It does not import stel, and stel does not import Prefect. stel can live in
another environment: the command that starts it is a setting.

## Install

In the environment your flows run in:

```bash
pip install "prefect-stel @ git+https://github.com/C00ldudeNoonan/constellations#subdirectory=integrations/prefect-stel"
```

`prefect-stel` is not on PyPI yet; that line installs it from this repository.
It needs Python 3.11 or later and Prefect 3.7 or later, below 4. It reads
`run_results` `schema_version: 2` and `manifest_version` 6 and 7, which stel
writes from 0.36.0, and refuses any other rather than guess.

## Write the flow

```python
from prefect import flow

from prefect_stel import StelBuildConfig, StelProject, build_stel

shop = StelProject(
    project_dir="/opt/pipelines/shop",
    # How to start stel. It can be in another environment.
    command=["uv", "run", "--project", "/opt/stel", "stel"],
)


def notes_board() -> None:
    """Whatever refreshes the dashboard that reads `notes`."""


@flow
def build_shop(config: StelBuildConfig | None = None) -> None:
    build_stel(shop, refresh={"notes_board": notes_board}, config=config)


if __name__ == "__main__":
    build_shop.serve(name="hourly", cron="0 * * * *")
```

`StelProject` also takes `target`, `profiles_dir`, `manifest_path`,
`max_retries` (3), `retry_delay_seconds` (30), `stop_grace_seconds` (10) and
`slot_timeout_seconds` (3600). It takes no credentials: those stay in the stel
profile and the environment of the process that runs the flow.

It is also a Prefect block. `shop.save("shop")` stores it, and
`StelProject.load("shop")` in the flow reads it back. Anyone who can edit that
block chooses the command your worker runs, so give that permission as carefully
as you give permission to edit a deployment.

**The flow must be a synchronous one, and must run in its process's main
thread.** A deployment does that. Prefect raises a cancellation in the main
thread, and only there, so do not call `build_stel` from a task you `submit`.

**Do not put `from __future__ import annotations` in the flow's file.** When
Prefect loads a deployed flow, it cannot then resolve `StelBuildConfig`, and the
run fails with "is not fully defined" before it starts.

**The models come from `manifest.json`**, which `stel compile` writes to
`<project_dir>/target/`. Write it when you deploy the project:

```bash
stel --project-dir /opt/pipelines/shop compile
```

`shop.compile()` runs the same command from Python, for local development.

## What a build reports

One task, `stel build`, runs one command:
`stel build --json --select <the models, by name>`. A Prefect task gives all its
assets one state, so each model that changed is then reported by a small task of
its own, `report <model>`.

| stel says | Prefect shows |
|---|---|
| A model passed and its `data_version` is new | A materialization of the asset `stel://<project>/<model>` |
| A model passed and its `data_version` is the one last reported | Nothing: Prefect has no event for "looked, and it is the same" |
| A model failed, was skipped, or failed a test | Nothing for the asset |
| A test failed or warned | A line in the log, with stel's message |
| `outcome` is not `success` | The flow run fails, with stel's `message` and `action` |
| A model that was asked for has no row | The flow run fails, even when stel exits 0 |
| No result, or half of one | The flow run fails with "no result": stel was killed |
| A `schema_version` the package does not know | The flow run fails before anything is reported |

With `target` set, the asset is `stel://<project>/<target>/<model>`. An asset
names the models it reads as its inputs, and carries the table's name in its
metadata as `stel/relation`. Its key is not the one `prefect-dbt` gives the same
table (`duckdb://db/main/notes`), so the two do not join up in a lineage view.

Asset events are ordinary Prefect events, and a self-hosted server stores them.
Whether it also shows them as assets is up to Prefect; nothing here depends on
it.

**What is stored in Prefect.** For each model that is reported: status, row and
document counts, duration, `data_version`, the relation's name, token and cost
metrics, how many documents failed, and each test's status. Not `errors`, which
carries the text of exceptions your own transforms raised, and not the message of
a custom Python test. stel's stderr is streamed to the task's log, which is where
the detail is.

**What is remembered between runs** is in Prefect variables, all tagged `stel`:
`stel_reported_…` holds the `data_version` a model was last reported with, one
for each model, and `stel_delivered_…` holds the versions a downstream was last
refreshed from, one for each downstream. Deleting one is safe: the model is
reported, or the downstream refreshed, once more.

## Retries

The build task is tried again only when stel says so: `outcome: busy`, or
`failed` with `error.retryable`. It runs the same command again, up to
`max_retries` times, `retry_delay_seconds` apart, and stel resumes from its own
state. A `busy` failure says to run `stel writer-claim status`, because a
stranded claim looks the same as a live one.

`needs_approval`, `interrupted` and `config_error` are never retried. Set no
`retries` on the flow: Prefect would apply them to a refused deletion too.

## Approvals

When a deletion, reprocess or cost guard refuses, the failure shows stel's
`action`, which names the option to pass. A person passes it to one run, in the
`config` parameter of a custom run:

```json
{"config": {"approve_source_deletions": ["notes=<token from the failure>"]}}
```

`accept_reprocess` and `accept_cost` are the other two. Nothing sets them by
default. A run that a schedule or an automation started is refused if it carries
one, and so is a flow under such a run, and a flow run that Prefect is trying
again. **Prefect cannot tell you typed it if your own script starts the
deployment:** a cron job that calls `run_deployment` looks like a person. The
same config takes `models`, to build only some of them, and `source_filter` and
`read_filter`, passed through to stel for a partition.

## One build at a time

`build_stel` holds one slot of the global concurrency limit `stel_<project>`, or
`stel_<project>_<target>` when `target` is set. Create it with a limit of 1:

```bash
prefect gcl create stel_shop --limit 1
```

Until you do, builds are not held apart by Prefect, and each run logs that the
limit does not exist. stel still refuses a second writer, as `busy`.

The slot is held until the refreshes have finished, not only the build. A build
that started during a refresh would find it not yet recorded, and start it again.

A run that crashed may not have given its slot back. A build therefore waits
`slot_timeout_seconds` at most, and then fails with the name of the limit.

## Delete what people took back

When a person takes back a share, an operator accepts it with `stel intake`, and
[`stel revoke`](reference.md#delete-what-was-taken-back) deletes what was built from
it. A flow can run the second part:

```python
from prefect import flow

from prefect_stel import StelProject, revoke_stel

# The project you build with, with its target named.
shop = StelProject(
    project_dir="/opt/pipelines/shop",
    command=["uv", "run", "--project", "/opt/stel", "stel"],
    target="prod",
)


def notes_board() -> None:
    """Whatever refreshes the dashboard that reads `notes`."""


@flow
def revoke_shares() -> None:
    revoke_stel(shop, refresh={"notes_board": notes_board})
```

It runs `stel revoke --json` and has no config. stel knows what is due, so there is
no list and no age to pass. With nothing due it succeeds, changes nothing and
refreshes nothing, so you can schedule it.

- **`target` must be set on the `StelProject`**, because the command deletes. Build
  with that same project, or the two share neither the concurrency limit nor what is
  remembered of the refreshes.
- **It raises `StelRevokeError` if anything is left**, with what stel says to do about
  it, and the share stays due. Only `busy`, or a failure stel calls retryable, is
  tried again.
- **`refresh` is what `build_stel` takes.** A refresh is not a deletion: a copy your
  dashboard or snapshot kept is still there.
- **The assets are reported by the next build**, because `stel revoke` does not report
  each model.
- **Prefect stores counts**: how many shares were due, finished, unfinished and
  unverified. The notice for the person is a file in the stel project.

## Cancelling

When a flow run is cancelled the build sends SIGINT to stel and everything it
started, waits `stop_grace_seconds`, sends SIGTERM, waits again, and then kills
what is left. It returns only when none of it is running, and it is not retried.

Prefect's own runner gives a flow run 30 seconds to stop. Keep twice
`stop_grace_seconds` below that, and below the grace period of whatever runs your
containers: a flow process that is killed first leaves stel running, and the next
build is `busy` until it ends.

On Windows there is no SIGINT to send to another process: the build sends
Ctrl+Break, which ends stel at once and without a result, and then ends the job
object that holds everything stel started.

## Downstream assets

Declare what reads stel's tables under
[`downstream:`](reference.md#downstream-assets) in `stel_project.yml`, and give
each name what refreshes it:

```python
build_stel(
    shop,
    refresh={
        "notes_board": notes_board,             # a function or a flow, called here
        "support_marts": "dbt-support/nightly", # a deployment, run and waited for
    },
)
```

After the build, a downstream is refreshed when stel says it is `ready` and its
`inputs` differ from the ones of its last refresh that succeeded. So:

- a build that published one model and then failed refreshes what reads only
  that model, and nothing that reads the failed one;
- the build that follows, which reports no rows for the first model, refreshes
  nothing twice;
- a refresh that failed fails the flow run, does not stop the others, and is
  started again after the next build.

They run one after another, in the order the project declares them. A name the
stel project does not declare is refused before stel starts. A declared name you
leave out is not refreshed.

Do not refresh through a deployment that builds the same project and target: it
would wait for the slot this run holds.

## What is not here

- **Other commands.** Only `stel build` and `stel revoke` are run. `stel test`, `stel plan
  --pending` and `stel source freshness` are in the contract and not yet in the
  package; `share`, `intake`, `grants` and the recovery commands are outside
  the contract on purpose. If you call them yourself: `stel source freshness`
  exits 1 for a source that is missing, not only for one that is too old, and
  `stel plan --json` exits 0 and lists what a build would refuse in `refusals`.
  See [JSON results](reference.md#json-results).
- **A deployment in use.** The package is tested against a real Prefect server on
  the same machine and real stel on DuckDB, with cancellation and downstream
  deployments run by Prefect's own runner. It has not run on Prefect Cloud or
  under a container or Kubernetes worker.

## Related

- [JSON results](reference.md#json-results) and
  [Downstream assets](reference.md#downstream-assets): the contract this
  package reads.
- [Orchestrate with Dagster](orchestration-dagster.md): the same contract, from
  Dagster.
- `integrations/conformance/`: the cases every orchestrator integration must
  pass, and the stub `stel` they run against.
