# ADR-0077: The base install is the core engines only, and a first-party replacement never stands in for a security-sensitive parser or verifier

- **Status:** accepted
- **Date:** 2026-12-15
- **Prompted by:** #945 (ALE-625), closing the theme's done-when

## Context

The theme ALE-625 removed what a short first-party implementation could
replace: `faker` (ALE-627), `watchfiles` (ALE-628), `fpdf2` (ALE-629),
`datasketch` (ALE-630); and moved what only an optional feature uses:
`cryptography` (ALE-626), `anthropic` (ALE-631), with `langdetect` kept
(ALE-632). Measured on 2026-12-15 against v0.34.0, `uv pip install .` into a
clean Python 3.12 venv resolves 15 distributions (stel itself, the seven
declared packages, `tzdata` on Windows, and their transitive packages
`annotated-types`, `markupsafe`, `polars-runtime-32`, `pydantic-core`,
`typing-extensions`, `typing-inspection`); `import stel.cli` works there. Nothing
guarded that: one `dependencies` line added for a convenience would
land in every install unnoticed.

## Decision

1. The base `dependencies` are `click`, `pydantic`, `pyyaml`, `duckdb`,
   `polars`, `pyarrow` and `jinja2`, plus `tzdata` on Windows (there is no
   system IANA zone database, and `zoneinfo` and Polars need one). Each is
   imported by stel code; a base dependency declared only as a version floor
   for a package stel does not import goes in the extras that pull that
   package, never in base. A test pins the list and both rules.
2. A home-grown replacement is never used for a security-sensitive parser or
   verifier. The kept list is `pyjwt` (token verification), `pyyaml`,
   `beautifulsoup4`, `pypdf`, `presidio`, and `jinja2`'s sandbox. Parsers of
   untrusted input and cryptographic verifiers stay with maintained libraries
   that take advisories; replacement is reserved for code that only
   produces output (synthetic data, a polling loop, a PDF writer for
   synthetic invoices).

## Alternatives considered

### Replace every small dependency

Fewer packages to audit. Ruled out for the parsers above: a first-party
parser of hostile input is audit surface that nobody else is reading, which
is worse than a dependency with an advisory feed.

### Leave the list unpinned

The theme closed with no regression guard, so the next convenience import
would widen every install. Ruled out by the cost of one test.

## Consequences

Adding a base dependency now means editing the pin test and writing an ADR that
supersedes this one, which is the review the change should get. The floor-only pins that remain
(`anyio`, `certifi`, `soupsieve`) live in extras, where the package they
floor is pulled.
