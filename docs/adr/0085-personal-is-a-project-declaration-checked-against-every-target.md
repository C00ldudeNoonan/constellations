# ADR-0085: `personal: true` is a project declaration, checked against whichever target the profile resolves

- **Status:** accepted
- **Date:** 2026-12-23
- **Prompted by:** #1037 (ALE-1146, theme ALE-1142); enforces part of
  [ADR-0082](0082-a-personal-server-reads-the-groups-context-as-an-mcp-client-and-interleaves-by-rank.md)

## Context

A personal stel project holds a person's own notes in a local DuckDB file
(`stel init --template personal`). ADR-0082 rules out reading or writing the
group's warehouse from it, and ADR-0074 records that an `md:` database has no
writer claim. Until now that isolation was a convention: the profile is plain
YAML, and one edited target sends every note into MotherDuck, BigQuery or an
object-store index, where the group's readers and tooling can see it.

The guard has to live somewhere, and three places were plausible.

## Decision

`personal: true` is a key of `stel_project.yml`. With it set, profile
resolution refuses a target whose warehouse is not a local DuckDB file, or
which has any retrieval store that is not local, with a `PersonalProjectError`
(a `ConfigError` and a `ProfileError`). Every command reaches a warehouse or
store through profile resolution, and it runs before source discovery,
credential lookup, adapter or store construction, and any write.

- Every store on the target is checked, not only `default`: any of them can be
  published to.
- A store type says whether it is local through
  `RetrievalStoreConfig.is_local()`, which is `False` unless the type overrides
  it. A third-party store fails closed.
- A LanceDB store is local only when its path and its `mirror` are both local
  paths. A mirror is a byte copy of every served generation, so one on an
  object store publishes the notes as surely as the primary would.
- The message names the setting, the profile and target, and the adapter or
  store type, never a path or credential: a path can carry a MotherDuck
  database or a bucket name.

## Alternatives

### A key on the profile's target

Ruled out. The profile is the operator-controlled file that varies per target,
and it is the file that gets pointed at a shared warehouse by mistake. A guard
beside the thing it guards is lost in the same edit: a target block copied from
a group profile carries no flag, and a new target starts without one. Whether a
project is personal is a property of its data, the notes it reads, which does
not change when a target is added.

### Implied by `mcp-upstream`

Ruled out. The upstream (ADR-0082) is optional and is itself a profile key: the
personal template ships without one, so the common case would be unprotected,
and removing the upstream would remove the guard with it. The two are
independent: a project can name an upstream without being personal.

### Check in `stel compile` only

Ruled out. `stel run`, `stel mcp serve` and the rest do not go through compile,
so the guard would be advisory. Profile resolution is the one path they all
share, which is also why `relation_schemas` is checked there (issue #941).

## Consequences

- A personal project cannot be moved to a shared warehouse by editing its
  profile alone; removing `personal: true` is a reviewed change to project
  YAML.
- A local DuckDB file can still sit on a synced or network-mounted folder. stel
  cannot see that, and the template's README says to keep `target/` out of
  such folders.
- An LLM or embedding provider still receives text, as it does for any project;
  `personal: true` governs where data is stored, not which providers it is
  sent to.
