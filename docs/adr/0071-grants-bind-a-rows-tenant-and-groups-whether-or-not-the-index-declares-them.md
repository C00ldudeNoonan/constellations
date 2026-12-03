# ADR-0071: Under grants, a row's `tenant_id` and `access_groups` bind whether or not the index declares them

- **Status:** accepted
- **Date:** 2026-12-03
- **Prompted by:** #857 (audit MCP-01)

## Context

A governed row carries `tenant_id` and `access_groups` as contract columns
(`docs/architecture/agent-context-v1.md`). The claims provider binds both on
every returned row, then the index's declared policy attributes. The grants
provider rechecked only the declared attributes. A model that declared
`access_groups` alone therefore served tenant B's rows to a subject granted
group `g1`, and one that declared only `tenant_id` served rows restricted to a
group the subject did not hold. The claims provider refused the same rows.

## Decision

The grants provider's `can_read` also holds a row's `tenant_id` and
`access_groups` to the subject's grants of the same name when the index does not
declare them. A row with a non-empty `tenant_id` needs a `tenant_id` grant
containing it; a row with a non-empty `access_groups` needs an `access_groups`
grant sharing a group. No grant of that name is a refusal. Both providers now
decide every row the same way; they differ only in where the subject's values
come from. A test enumerates the combinations.

The search prefilter is unchanged: it compiles from the declared attributes, so
the store is never asked about a column it may not carry. The recheck is where
the undeclared columns bind, so such a row is fetched and then refused.

## Alternatives

### Declared attributes are the whole policy under grants

Document it and warn at config validation. Ruled out because the same row is
refused under header claims, so switching to `--grants-relation`, which the docs
recommend, would silently widen access. Fail closed is the safer default for an
access-control difference nobody chose.

### Add the undeclared columns to the prefilter

Ruled out for now. It would make a store without the column fail the query, and
the recheck already closes the leak. The cost is recall: rows refused after
retrieval reduce the page, as other recheck refusals do.

## Consequences

- An operator whose rows carry `tenant_id` or `access_groups` but whose index
  declares neither must add `tenant_id` / `access_groups` grants for subjects
  who should read them, or declare the attributes so the prefilter matches.
- Rows with neither column set are unaffected.
