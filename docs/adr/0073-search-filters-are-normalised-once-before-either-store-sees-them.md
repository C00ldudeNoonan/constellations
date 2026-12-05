# ADR-0073: search filters are normalised once, before either store sees them

- **Status:** accepted
- **Date:** 2026-12-05
- **Prompted by:** #922 (audit SQL-02, SQL-03, SQL-05, SQL-06)

## Context

`search.py` treats the DuckDB and LanceDB stores as interchangeable. A
differential run of the audit's filters found three kinds of disagreement:
LanceDB compares floats by IEEE total order (`-0.0 < 0.0`), so a stored `-0.0`
fell out of `score ge 0`; each store refused a different set of literals (`""`
and INT64_MIN on LanceDB, a NUL on DuckDB, integers past 64 bits on LanceDB);
and LanceDB read a field named `null` or `exists` as a keyword.

## Decision

One rule per value, applied where both stores share the code. `coerce_scalar`
(search layer) and `RetrievalPredicate` (the store contract) refuse a NUL in a
string and an integer outside 64 bits with one message, and turn `-0.0` into
`0.0`. The LanceDB compiler, which is the store that differs, absorbs the rest:
it accepts an empty string, spells INT64_MIN as an expression, folds a stored
signed zero with `(field + 0.0)`, and quotes every field name with backticks.

## Alternatives

### Canonicalise `-0.0` when rows are written

Cleaner at query time, and keeps scalar indexes usable. Ruled out because it
changes stored data and the row fingerprint, so every existing LanceDB
collection would need a rebuild to be correct, and a row written by any other
path would silently reintroduce the bug. The query-side fold needs no rebuild.

### Refuse keyword attribute names in `SearchAttributeConfig`

Rejects a legal name at config time and breaks a project that already uses one.
Quoting makes the name work instead of forbidding it, and DuckDB already quotes.

### Refuse empty strings and INT64_MIN on both stores

Would make the stores agree by making a legitimate stored value unmatchable
everywhere. The values are valid; only LanceDB's literal spelling was wrong.

## Consequences

- A float filter on LanceDB cannot use a scalar index on that column. Float
  filter attributes are rare in governed queries; revisit if one is measured slow.
- A new store inherits the shared refusals from `RetrievalPredicate` and must
  pass `tests/test_retrieval_filter_parity.py`.
