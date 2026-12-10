# ADR-0075: The Snowflake adapter declares only what a live account has shown

- **Status:** proposed
- **Date:** 2026-12-10
- **Prompted by:** #187 (ALE-305), theme ALE-50

This is a scoping record. No adapter code exists. Claims about Snowflake below
come from its public documentation read on the date above, not from a run
against an account; every one that a capability depends on is listed under
"Spikes that gate a capability" and is a live-test case before the capability
is declared (the rule in `CONTRIBUTING.md`: add a capability only after contract
tests cover it).

## Context

`WarehouseAdapter` (`adapters/base.py`) has 22 abstract members and a
`WarehouseCapability` enum of 21 values. DuckDB declares 17 of them, BigQuery 18
(it omits `TRANSACTIONS`, and adds `ICEBERG_TABLE_FORMAT` and
`POINT_IN_TIME_STATE_ABSENCE`). The compiler refuses a model whose required
capability is missing before any credential or remote call
(`compiler.py`, "cannot execute model ...; missing capabilities"), so an adapter
that declares too little is merely unusable and one that declares too much
corrupts data. `docs/reference.md` and `README.md` already name Snowflake as
"planned".

ALE-306 (multi-warehouse, constellations#72) is not a prerequisite. A Snowflake
adapter is a third choice for the one warehouse a project already names, so
state lives in the adapter's own schema as it does today (the analysis is on
#187). It becomes live only if one project mixes warehouses; nothing here
precludes that, because every state and ledger table is addressed through the
adapter. ALE-536 (warehouse-native store) is likewise independent: ADR-0051
keeps warehouse-native vector search a query-time read, and this adapter does
not add a `store: snowflake`.

## Decision

Build a Snowflake adapter as `type: snowflake`, in `adapters/snowflake.py`,
registered as a row in `_BUILTIN_ADAPTERS` (ADR-0066), behind a
`snowflake` extra, in leaf issues that each add capabilities only with the
live and fake-driven tests that prove them. The first release of the skeleton
declares an empty capability set. The positions below are the recommended
calls; the ones marked "open" in the issue split need the user.

### Capability matrix

| Contract item | What Snowflake gives | Position |
|---|---|---|
| Transactions | Multi-statement `BEGIN`/`COMMIT`; READ COMMITTED only. DDL (including CTAS) implicitly commits an open transaction. A failed DML rolls back only that statement unless `TRANSACTION_ABORT_ON_ERROR` is set, so a later `COMMIT` publishes the earlier statements. | Declare `TRANSACTIONS` only with `materialize_incremental_with_state`, setting `TRANSACTION_ABORT_ON_ERROR=TRUE` for the session and creating every staging object before `BEGIN`. A contract test must show that a failure in the second statement leaves neither row nor state. |
| Keyed upsert | `MERGE`. With duplicate source keys it errors by default (`ERROR_ON_NONDETERMINISTIC_MERGE=TRUE`). `PRIMARY KEY`/`UNIQUE` are informational and unenforced. | `ATOMIC_KEYED_UPSERT` via staging table + `MERGE`. stel already validates key non-null and unique before mutation (`validate_incremental_keys`); keep the parameter at its default so a violated check fails closed, never set it `FALSE`. |
| Full replace | `CREATE OR REPLACE TABLE` is one atomic DDL; `ALTER TABLE .. SWAP WITH` is an atomic metadata swap. Privileges stay with the object, so a swap or replace drops the grants a consumer role had unless `COPY GRANTS` is used. | `ATOMIC_FULL_REPLACE` via a transient staging table and a replace that keeps grants. The grant-preservation form (`CREATE OR REPLACE .. CLONE .. COPY GRANTS` versus swap) is a spike. A table the operator granted to a BI role must not silently lose access. |
| Schema change | `ALTER TABLE ADD COLUMN` is cheap and non-blocking; type narrowing is not possible in place. | `SCHEMA_EVOLUTION` for `append_new_columns`, `fail` and `ignore` through the shared `plan_schema_change`. Type drift uses `find_type_drift` with a Snowflake `compatible` predicate. |
| Identifier case | Unquoted names fold to UPPER CASE; quoted names are exact. stel emits lower-case names and `table_column_names` lower-cases. | Open decision Q1. Recommended: the SQLAlchemy-dialect rule, a name that is all lower-case and a plain identifier is stored as its upper-case folded form and read back lower-cased; a mixed-case name is quoted exactly; a table whose columns collide under the fold is refused. `quote_ident` always double-quotes, doubling embedded quotes, so a name is never interpolated bare. |
| Type mapping | All integers are `NUMBER(38,0)`; `FLOAT` is 64-bit; `TIMESTAMP_NTZ/LTZ/TZ`; `VARIANT`/`ARRAY`/`OBJECT` are semi-structured; `VECTOR(FLOAT, n)` exists, n up to 4096. | Scalars first: Int8-64 and UInt to `NUMBER(38,0)`, Float32/64 to `FLOAT`, Utf8 to `VARCHAR`, Boolean, Date, Time, Datetime to `TIMESTAMP_NTZ` (naive) or `TIMESTAMP_TZ` (zone-aware), Decimal up to precision 38. Anything else is refused before mutation by name, as `_bq_column_type` does. A Snowflake compatibility predicate treats `NUMBER(38,0)` as the target of every integer width so drift checks do not flag Int32 against Int64. Nested and vector types are a later leaf and a spike (below). |
| DataFrame load | No bulk-load path in the driver that avoids a stage: `PUT` a Parquet file to an internal stage, then `COPY INTO .. MATCH_BY_COLUMN_NAME`. The driver's `write_pandas` does exactly this but needs a pandas frame. | Write the Arrow table to Parquet from polars (core already depends on polars and pyarrow), `PUT` to a per-run temporary internal stage, `COPY INTO` the staging table, drop the stage in `finally`. No pandas. |
| DataFrame read | `fetch_arrow_batches()` and `fetch_arrow_all()` return PyArrow; result chunks stream from cloud storage. | `TABULAR_READS` through `query_df`. Streaming reads need the generation contract below. |
| Snapshot consistency | Each statement reads a consistent snapshot. `INFORMATION_SCHEMA.TABLES.LAST_ALTERED` moves on DML and DDL. Time Travel (`AT (TIMESTAMP => ..)`) is bounded by the table's retention (default 1 day; 0 for transient tables unless set). | `STREAMING_TABULAR_READS`, `TABULAR_PREDICATE_PUSHDOWN` and `ORDERED_TABULAR_READS` only when `TableReadSnapshot` can carry a generation fingerprint that changes when the table does and the contract tests (empty schema, multi-batch, early close, mid-stream failure, generation change) pass. `POINT_IN_TIME_STATE_ABSENCE` is not declared until a connect-time check proves retention covers the pinned instant, and fails closed when retention is 0. |
| Temp tables | `CREATE TEMPORARY TABLE` is session-scoped and dies with the connection; `TRANSIENT` has no Fail-safe. | Stage in `TRANSIENT` tables named `stel_staging__<table>` (the existing `STAGING_TABLE_PREFIX`, which `list_tables` already hides). A temporary table cannot be cloned to a permanent one, which is why staging is transient and not temporary. |
| Dry run and cost | No bytes-billed dry run; compute is billed by warehouse time. The driver can describe a statement's result columns without running it. | `dry_run_sql` through that describe call (spike: confirm it compiles without a scan). `estimate_query_bytes` keeps the base `None`, which the base contract defines as "the warehouse does not bill by bytes scanned". Cost control is `statement_timeout_seconds` and a stel `query_tag` in the profile; a resource monitor is the account administrator's. |
| Concurrency | `UPDATE`, `DELETE` and `MERGE` on one table queue behind each other for up to `LOCK_TIMEOUT` (default 43200 s) rather than failing; `INSERT` and `COPY` mostly run in parallel. Driver threadsafety allows a shared connection with a cursor per thread. | `supports_held_connection()` returns True, with a reconnect on session expiry. `SerializedAdapter` holds. A second `stel run` does not fail, it waits, so run-level assumptions (removal reconciliation against start-of-run state) are not protected. No writer claim in the first release; record the choice the way ADR-0074 does for MotherDuck. |
| Placeholders | `qmark` paramstyle binds server-side. | Use `qmark` so the `?` placeholders in `retrieval/coordination.py` and `pending.py` need no dialect branch. `coordination.py` uses `CURRENT_TIMESTAMP` and `SELECT ?, .. FROM (SELECT 1)`, which parse in Snowflake; a bound parameter in a select list is typed by the server, which is a spike. |
| Identity-scoped reads | A session can `USE ROLE`. | `supports_identity_scoped_connection()` is False (the base default) until a leaf maps `WarehouseIdentity.principal` to a role the operator holds and refuses composition, as `BigQueryAdapter.config_for_identity` does (ADR-0010). Fail closed first. |

### Capabilities the adapter must not declare early

`ICEBERG_TABLE_FORMAT` (no Snowflake-managed Iceberg support is planned),
`POINT_IN_TIME_STATE_ABSENCE` (retention check), `ORDERED_TABULAR_READS` and
`TABULAR_PREDICATE_PUSHDOWN` (until the read leaf), `TRANSACTIONS` and
`ATOMIC_PARENT_CHILD_REPLACE` / `ATOMIC_STATE_SCOPE_REPLACE` (until the
transactional leaf), `SQL_MODEL_MATERIALIZATION` /
`SQL_INCREMENTAL_MATERIALIZATION` / `SQL_SCHEMA_TESTS` (until the SQL leaf),
and any capability for embed or search until the vector spike shows a
`List[Float32]` round trip. Where a capability cannot express a limit (nested
dtypes), the write path refuses the dtype by name before mutation.

### Credentials

A strict `SnowflakeWarehouseConfig` (Pydantic v2, `extra="forbid"`,
`hide_input_in_errors=True`) with non-secret fields `account`, `user`, `role`,
`warehouse`, `database`, `schema`, and secret-bearing fields typed
`CredentialReference` with `repr=False, exclude=True`, accepting only an exact
`{{ env_var('NAME') }}` reference, using the `prepare_profile_input` and
protected-input pattern in `BigQueryWarehouseConfig` and the
`_GENERIC_SECRET_REFERENCE_FIELDS` guard in `registry.py`. `catalog` is the
database. Methods, in the order they should ship:

1. **Key pair** (`private_key` / `private_key_path`, optional
   `private_key_passphrase`): recommended default for service users and CI.
   The key value is revealed only when the driver connection is built.
2. **Programmatic access token** (PAT, via `token` or `token_file_path`):
   the driver documents a token parameter and a file path accepting a PAT, so
   a PAT needs no extra authenticator code. Whether Snowflake network policy
   requirements apply to a PAT is the account's, and goes in the docs.
3. **OAuth** (`authenticator: oauth` with a bearer `token`), same shape.
4. **Browser SSO** (`externalbrowser`): interactive developer use only. It
   opens a browser from a CLI process, so it must refuse under `stel mcp
   serve` and in a non-TTY run rather than hang (compare the ADC hang fixed
   in issue #365).
5. Password and MFA: not supported. A password in an environment variable is
   the weakest option and the one Snowflake is retiring for service users;
   refusing it is the safe default and can be revisited.

Nothing credential-shaped may reach a log, artifact, config dump, hash or
diagnostic: the account locator and user are not secrets but are kept out of
`run_results.json` fields that are not already profile-visible; driver
exception text is replaced by `sanitized_adapter_cause` plus the exception
class name, because driver errors embed SQL text and the query ID. Per
ADR-0012 the native detail may go only to an operator-named file. `query_tag`
carries a run identifier, never SQL or paths.

### Driver and extra

`snowflake-connector-python`, as `stel[snowflake]`, imported lazily inside the
adapter with an actionable install hint, as `_bigquery()` does. A dry
resolution against this repository's full-extras environment adds three
packages (`snowflake-connector-python` 5.3.0, `protobuf`, `tomlkit`);
Snowpark adds thirteen (including `boto3`, `botocore`, `pyopenssl`) and
`adbc-driver-snowflake` three (`adbc-driver-manager` plus the driver). The
connector's Arrow fetch needs PyArrow, which stel already requires, so the base
package is enough if a spike confirms Arrow fetch works without the driver's
`[pandas]` extra. The extra declares a `cryptography` and `certifi` floor
like the Google extras. The core install stays lean: nothing is imported at
config validation, and `tests/test_cli_import_budget.py` gains the adapter
module in `_WAREHOUSE_ADAPTERS`.

## Alternatives considered

### Snowpark

Snowpark's DataFrame API pushes work to Snowflake, which suits transforms that
live in the warehouse. stel moves Arrow batches and runs its own SQL and
Python in-process, so it would use Snowpark only as a thin wrapper over the
connector it depends on, and costs ten more packages (cloud SDKs among them)
for the lean-core rule's worst case. Ruled out for the adapter; a future
"transform runs in Snowflake" feature can revisit it on its own extra.

### ADBC (`adbc-driver-snowflake`)

Arrow-native and the lightest dependency set measured above. Ruled out for
now, not for ever: its auth coverage (key pair, PAT, OAuth, external browser)
and its result and bind behavior under stel's `?` placeholder, session
parameters (`TRANSACTION_ABORT_ON_ERROR`) and `PUT` staging were not
verified here, and a security-sensitive adapter should start on the driver
whose auth surface is documented in full and whose failure modes are the
widest known. Revisit when the adapter works: the driver is encapsulated in one
module, so a swap does not touch orchestration.

### Uppercase everything, or quote lower-case everything

Quoting everything lower-case is exact and simplest, but every hand-written
column in a `sql:` model (`select doc_id ..`) folds to `DOC_ID` and fails to
match, which is the first thing a dbt-snowflake user does. Folding everything
to upper case loses mixed-case column names that extraction schemas can
declare. The SQLAlchemy rule keeps both working at the cost of a collision
check; it is a recommendation, not a settled call (Q1).

### Register first, declare everything, fix later

The enum could be declared in bulk and gaps filed as bugs. Ruled out by
`CONTRIBUTING.md` ("never derive an adapter's capabilities from every enum
member") and by this table: three of the guarantees above have a documented
Snowflake behavior that silently breaks the contract (a failed DML in a
transaction does not abort it; a replace drops grants; a duplicate `MERGE` key
is an error only because of a default).

### A warehouse-native `store: snowflake` (Cortex Search) alongside

ALE-536 and ADR-0051 own that question; this record does not.

## Consequences

- Preflight and `stel plan` refuse any model on a Snowflake target whose
  required capability is not yet declared, naming it; the adapter is
  incrementally usable, not all-or-nothing.
- `tests/test_profile.py::test_unknown_warehouse_type_raises` uses
  `type: snowflake` as its unknown-type example and breaks when the type is
  registered; the first leaf changes that fixture to a name that stays unknown.
- `adapters/pending.py` dispatches on `DuckDBAdapter` and `BigQueryAdapter`
  with a fail-closed `else`; filtered pending plans stay refused on Snowflake
  until a leaf adds a branch. `cli.py`'s `writer-claim` text names BigQuery
  and MotherDuck only and needs a Snowflake sentence when the adapter ships.
- Internal-table names stay frozen (`STATE_TABLE` and the rest in
  `adapters/base.py`); under the case rule they are stored folded to upper
  case, and `stel migrate` is not involved because no Snowflake warehouse
  carries pre-#313 names.
- Per-run warehouse time, not bytes, is the cost; the reprocess guard and
  ADR-0034's cost threshold read `estimate_query_bytes`, which is `None`, so
  they do not price Snowflake queries. Documented, not worked around.
- A live Snowflake account is the user's to create; the default suite and CI
  must not need one, and gated tests skip, with a message, without it.

## Evidence

Read in this repository at `609c7975`: `adapters/base.py` (capability enum,
abstract set, `plan_schema_change`, `find_type_drift`, internal table names),
`adapters/duckdb.py` and `adapters/bigquery.py` (`capabilities()`),
`adapters/registry.py`, `adapters/serialized.py`, `adapters/pending.py`,
`compiler.py` (capability requirements), `execution/extraction.py`
(`TRANSACTIONS` selects the single-transaction publish), `config/profile.py`,
`credentials.py`, `retrieval/coordination.py`, `pyproject.toml`, and
`tests/test_adapter_invariants.py`, `test_bigquery_adapter.py`,
`test_profile.py`, `test_cli_import_budget.py`.

Read in Snowflake's documentation on 2026-12-10: transaction semantics (DDL
commits, READ COMMITTED, `LOCK_TIMEOUT`, per-statement DML rollback and
`TRANSACTION_ABORT_ON_ERROR`), `MERGE` determinism and
`ERROR_ON_NONDETERMINISTIC_MERGE`, and the Python connector API (Arrow fetch,
key-pair, OAuth and token parameters, `qmark` binding, `execute_string`,
`client_session_keep_alive`). Dependency weight: `uv pip install --dry-run`
into this repository's all-extras environment, same date.

### Spikes that gate a capability

Each is a credential-gated live test that records its result in this ADR's
amendment before the capability is declared: (1) failure of the second
statement in `BEGIN .. COMMIT` with and without `TRANSACTION_ABORT_ON_ERROR`;
(2) whether `TRUNCATE` and `COPY INTO` commit an open transaction (the docs
classify TRUNCATE as DML without saying); (3) grants after swap, replace and
clone with `COPY GRANTS`; (4) Arrow types returned for `VARIANT`, `ARRAY`,
`OBJECT`, `VECTOR`, and `NUMBER` of each precision; whether a Parquet list
loads into `VECTOR` or `ARRAY` and reads back as a numeric list; (5)
`LAST_ALTERED` resolution as a generation fingerprint, against Time Travel and
`RESULT_SCAN`; (6) describe-without-execute for `dry_run_sql`; (7) a bound
parameter in a select list; (8) Arrow fetch without the `[pandas]` extra;
(9) behavior of two overlapping `stel run`s.
