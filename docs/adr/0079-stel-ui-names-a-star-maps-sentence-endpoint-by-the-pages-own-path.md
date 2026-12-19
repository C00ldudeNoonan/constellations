# ADR-0079: `stel ui` names a star map's sentence endpoint by the page's own path

- **Status:** accepted
- **Date:** 2026-12-18
- **Prompted by:** #958 (ALE-1011); builds on ADR-0031 and ADR-0076

## Context

ADR-0031 serves one map and one endpoint, `/_stel/source?concept=<id>`, from
`concept-cloud --serve`. `stel ui` serves many maps (ADR-0076), and the viewer
asked the same root path with a concept id and nothing else, so the server could
not tell which map's bundle (which concept ids, which context model) the id
belonged to.

## Decision

**The viewer asks a path under its own page**: a map served at
`/star_map/<name>.html` asks `/star_map/<name>/_stel/source` and
`/star_map/<name>/_stel/source/health`; served at the root by `--serve`, it
keeps `/_stel/source`. The server reads the map's validated bundle for each
request, so the closed set of ids and the model are that map's. The endpoint is
mounted only by `stel ui --sentences`; without it the paths are plain 404s.
Every ADR-0031 check applies, and the answering code is the same function
`--serve` uses (`answer_sentence`), so the two cannot drift.

## Alternatives rejected

**Read the map from the `Referer` header.** The browser decides whether to send
it, and a `Referrer-Policy` or an extension drops it; a lookup that sometimes
cannot say which map it is for is worse than one that always can. It would also
make the answer depend on a header an attacker's page can influence in
no-referrer variations.

**A `?map=<name>` query parameter on the old root path.** Works, but leaves the
viewer to know its own name, which it can only get from the same pathname, and
puts a second parameter on an endpoint ADR-0031 keeps to one.

**One endpoint for the whole UI that takes any concept id.** Rejected for the
reason ADR-0031 rejected query text: the closed set of concepts on one map is
what stops the endpoint being a search proxy over the corpus.

**On by default.** It builds `ContextService`, which reads the profile and the
warehouse, and writes a query-log row per click. `stel ui` is documented as
opening no warehouse connection, and that stays true unless asked.

## Consequences

- Maps exported before this change ask the root paths and get no button in
  `stel ui`; re-run `stel concept-cloud`. `--serve` is unaffected.
- The query-log client for a click in `stel ui` is still `stel concept-cloud`:
  the viewer is the same code, and the log's distinction is agent versus viewer.
- `stel ui --sentences` holds one `ContextService` for its lifetime and closes
  it with the server, which flushes the query log.
