# Orchestrate stel with Dagster (`dagster-stel`)

`dagster-stel` runs a stel project from Dagster. It starts `stel build --json` as
a command, reads the one JSON result stel prints, and reports what stel said:
which models changed, which tests passed, and which declared downstream assets
are due a refresh. It decides nothing stel already decided. Retry rules, deletion
guards and readiness stay in stel ([JSON results](reference.md#json-results),
ADR-0096).

It does not import stel, and stel does not import Dagster. stel can live in
another environment: the command that starts it is a setting.

This page used to be a recipe to copy into your Dagster project. The package
replaces it. The recipe also crashed on a project with a search model, because it
read `relation` from every row and a search model has none.

## Install

In the Dagster code location:

```bash
pip install "dagster-stel @ git+https://github.com/C00ldudeNoonan/constellations#subdirectory=integrations/dagster-stel"
```

`dagster-stel` is not on PyPI yet; that line installs it from this repository.
It needs Python 3.11 or later and Dagster 1.11 or later, below 2. It reads
`run_results` `schema_version: 2` and `manifest_version` 6 and 7, which stel
writes from the release after 0.35.0, and refuses any other rather than guess.

## Define the assets

```python
import dagster as dg

from dagster_stel import StelProject, build_stel_assets, build_stel_downstream_sensor

shop = StelProject(
    project_dir="/opt/pipelines/shop",
    # How to start stel. It can be in another environment.
    command=["uv", "run", "--project", "/opt/stel", "stel"],
)

stel_assets = build_stel_assets(shop)


@dg.asset(deps=[dg.AssetKey(["dbt_ml_shop", "notes"])])
def notes_board() -> None:
    """Whatever refreshes the dashboard that reads `notes`."""


refresh_downstream = build_stel_downstream_sensor(
    shop, assets={"notes_board": [notes_board.key]}
)

defs = dg.Definitions(
    assets=[stel_assets, notes_board],
    sensors=[refresh_downstream],
    schedules=[
        dg.ScheduleDefinition(
            name="build_shop", target=dg.AssetSelection.assets(stel_assets), cron_schedule="0 * * * *"
        )
    ],
)
```

`StelProject` also takes `target`, `profiles_dir`, `manifest_path`,
`source_name`, `max_retries` (3), `retry_delay_seconds` (30) and
`stop_grace_seconds` (10). It takes no credentials: those stay in the stel
profile and the environment of the process that runs the step.

**The assets come from `manifest.json`**, which `stel compile` writes to
`<project_dir>/target/`. Write it when you build or deploy the code location,
since Dagster reads it every time it loads your definitions:

```bash
stel --project-dir /opt/pipelines/shop compile
```

`shop.compile()` runs the same command from Python, for local development.

There is one asset for each model, search models included, keyed
`[<source>, <model>]`, with the dependencies of the stel graph. `<source>` is
`dbt_ml_<project>`, the dbt source name `stel emit-dbt-sources` uses, so these
are the same keys `dagster-dbt` gives those tables: a dbt project loaded with
`@dbt_assets` that reads them through `{{ source(...) }}` hangs off the stel
assets with no glue. If you run `emit-dbt-sources --source-name <name>`, pass
`source_name="<name>"` to `StelProject`.

## What a build reports

All the models are built by one step, which runs one command:
`stel build --json --select <the selected models, by name>`.

| stel says | Dagster shows |
|---|---|
| A model passed and its `data_version` is new | A materialization with that data version |
| A model passed and its `data_version` is the one last reported | An observation |
| A model failed, was skipped, or failed a test | Nothing for the asset |
| The model's `tests` | One check on the asset, `stel_tests`, with each test's status |
| `outcome` is not `success` | The step fails, with stel's `message` and `action` |
| A selected model has no row | The step fails, even when stel exits 0 |
| No result, or half of one | The step fails with "no result": stel was killed |
| A `schema_version` the package does not know | The step fails before anything is reported |

A materialization means "stel changed this table", not "the step ran". That is
what lets a retry, or a build with nothing to do, leave everything downstream
alone. A `full` model is written on every build, so it is materialized every
time.

**What is stored in Dagster.** For each model: status, row and document counts,
duration, `data_version`, the relation's name, token and cost metrics, and how
many documents failed. Not `errors`, which carries the text of exceptions your
own transforms raised, and not the message of a custom Python test. stel's stderr
is streamed to the step's log, which is where the detail is.

## Retries

The step asks for a retry only when stel says so: `outcome: busy`, or `failed`
with `error.retryable`. It runs the same command again, up to `max_retries`
times, `retry_delay_seconds` apart, and stel resumes from its own state. When
`busy` runs out, the failure says to run `stel writer-claim status`, because a
stranded claim looks the same as a live one.

`needs_approval`, `interrupted` and `config_error` are never retried. Set no
`RetryPolicy` on these assets, and do not give their job run retries
(`dagster/max_retries`): Dagster would apply either to a refused deletion too.

## Approvals

When a deletion, reprocess or cost guard refuses, the failure shows stel's
`action`, which names the option to pass. A person passes it to one run, from
the launchpad:

```yaml
ops:
  stel_build_shop:
    config:
      approve_source_deletions: ["notes=<token from the failure>"]
```

`accept_reprocess` and `accept_cost` are the other two. Nothing sets them by
default, a retry adds none, and a run that a schedule, a sensor or automation
started is refused if it carries one. The same config takes `source_filter` and
`read_filter`, passed through to stel for a partition.

## One build at a time

Every step of a project uses the pool `stel_<project>`, or
`stel_<project>_<target>` when `target` is set. Give it a limit of 1, in the UI
or with `dagster instance concurrency set stel_shop 1`. Slots held by cancelled
runs are freed only if `free_slots_after_run_end_seconds` is set.

When the limit is taken, Dagster's queue holds the next run back as `Queued`, and
its step starts when the slot is free. Without a limit stel refuses the second build
as `busy`, and that run fails once its retries run out.

## Delete what people took back

When a person takes back a share, an operator accepts it with `stel intake`, and
[`stel revoke`](reference.md#delete-what-was-taken-back) deletes what was built from
it. This gives you a job for the second part:

```python
import dagster as dg

from dagster_stel import StelProject, build_stel_revoke_job

# The project the assets and the sensor are built from, with its target named.
shop = StelProject(
    project_dir="/opt/pipelines/shop",
    command=["uv", "run", "--project", "/opt/stel", "stel"],
    target="prod",
)

revoke_shares = build_stel_revoke_job(shop)
nightly = dg.ScheduleDefinition(job=revoke_shares, cron_schedule="0 3 * * *")
```

It runs `stel revoke --json` and has no config. stel knows what is due, so there is
no list and no age to pass. With nothing due the job succeeds, changes nothing and
refreshes nothing.

- **`target` must be set on the `StelProject`**, because the command deletes. Use that
  same project for the assets and the sensor, or they share neither the pool nor the
  refreshes. If you gave `build_stel_assets` a `pool`, give this job the same one.
- **The run fails if anything is left**, with what stel says to do about it, and the
  share stays due. Only `busy`, or a failure stel calls retryable, is tried again.
- **The sensor refreshes the downstreams** of what was built again. A refresh is not a
  deletion: a copy your dashboard or snapshot kept is still there.
- **The assets are reported by the next build.** `stel revoke` does not report each
  model, so an `AutomationCondition.eager()` asset is not started by this job.
- **Dagster stores counts**: how many shares were due, finished, unfinished and
  unverified. The notice for the person is a file in the stel project.

## Cancelling

When a run is terminated the step sends SIGINT to stel and everything it
started, waits `stop_grace_seconds`, sends SIGTERM, waits again, and then kills
what is left. It returns only when none of it is running. If your run launcher
kills the container itself, give it a grace period longer than twice
`stop_grace_seconds`.

On Windows there is no SIGINT to send to another process: the step sends
Ctrl+Break, which ends stel at once and without a result, and then ends the job
object that holds everything stel started.

## Downstream assets

Declare what reads stel's tables under
[`downstream:`](reference.md#downstream-assets) in `stel_project.yml`, and give
each name the assets that are refreshed for it:

```python
refresh_downstream = build_stel_downstream_sensor(
    shop,
    assets={
        "notes_board": [notes_board.key],
        "support_marts": list(dbt_models.keys),  # a dbt project is one entry
    },
)
```

The sensor starts a run of a downstream's assets when the newest build that
read one of its inputs says it is `ready`, and its `inputs` differ from the
ones of its last refresh that succeeded. So:

- a build that published one model and then failed refreshes what reads only
  that model, and nothing that reads the failed one;
- the retry, which reports no rows for the first model, refreshes nothing twice;
- a refresh that failed is started again after the next build;
- a refresh that is still running is not started a second time.

A name the stel project does not declare is refused when the definitions load.
A declared name you leave out is not refreshed by the sensor. The sensor is
stopped by default, like any sensor: turn it on.

Keep downstream assets out of the build's own job. In one run, Dagster skips a
step whose upstream asset was only observed, so a dbt step would be skipped
whenever one of several inputs had no change.

If you do not need `ready`, an `AutomationCondition.eager()` on the downstream
asset also works, because an unchanged model is an observation and not a
materialization. It refreshes a downstream whose other input failed, which the
sensor does not.

## What is not here

- **Other commands.** Only `stel build` and `stel revoke` are run. `stel test`, `stel plan
  --pending` and `stel source freshness` are in the contract and not yet in the
  package; `share`, `intake`, `grants` and the recovery commands are outside
  the contract on purpose. If you call them yourself: `stel source freshness`
  exits 1 for a source that is missing, not only for one that is too old, and
  `stel plan --json` exits 0 and lists what a build would refuse in `refusals`.
  See [JSON results](reference.md#json-results).
- **Partitions.** `source_filter` and `read_filter` are passed through from run
  config; nothing maps a Dagster partition to them for you.
- **A production deployment.** The package is tested in process and against real
  stel on DuckDB. It has also run by hand in one self-hosted Dagster 1.13.35 on a
  single Windows machine: webserver, daemon and code server as separate processes,
  with DuckDB. It has not run on Dagster+, on a remote deployment, or under a
  container or Kubernetes run launcher.

## Related

- [JSON results](reference.md#json-results) and
  [Downstream assets](reference.md#downstream-assets): the contract this
  package reads.
- `integrations/conformance/`: the cases every orchestrator integration must
  pass, and the stub `stel` they run against.
- `examples/dbt_consumer/`: stel's emitted `sources.yml` in a dbt project.
