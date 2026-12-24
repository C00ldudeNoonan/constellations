# ADR-0095: A share that holds a credential is refused, and an override travels as a claim

- **Status:** accepted
- **Date:** 2026-12-24
- **Prompted by:** #1087 (ALE-1246, theme ALE-1142); builds on
  [ADR-0083](0083-a-share-needs-the-persons-consent-and-the-orgs-permission-checked-on-each-side.md)
  and [ADR-0087](0087-a-share-lands-through-a-group-side-command-not-an-mcp-write-tool.md)

## Context

The baseline redaction finds contact details and account numbers. It has no
recognizer for API keys, tokens or passwords, and a policy's `redact` list can
only name Presidio entity types, so no policy could add one. A key pasted into a
note reached the group unless the author saw it in the dry run.

Sometimes redaction made it worse. In `postgres://app:Fake0(word@db.example.com`
it takes `word@db.example.com` for an email address, and what is left of the
password no longer looks like one.

stel 0.35.0 has shipped `share_submission/v1`, so files of that version exist
and groups run a stel that reads only that.

## Decision

**A share that looks like it holds a credential is refused, on both sides,
through one function**, `sharing/credentials.py`'s `screen_share`. It reads the
title and body as they were before redaction and as they are after it.

**The refusal shows kinds and line numbers, and none of the text.** It is raised
before the object the dry run prints from exists, so no print of it can be
forgotten. The dry run of a refused share therefore shows no body.

**A false positive is cleared with `--not-a-credential HASH`.** The hash is the
content hash, so it covers one text for one audience. Each command asks for it
again: `propose`, `propose --accept`, `send`, `intake` and `intake --accept`.

**The sender's override travels in the file, as `share_submission/v2`.** That is
v1 with a required `not_a_credential`, which gives the places and nothing else.
`stel share` writes v2 only when something was cleared, so every other share is
still v1. `stel intake` reads both.

**The claim clears nothing.** The group runs its own check, and its operator
passes the flag themselves. The claim is shown, and it is part of the review
hash. It matters most when the group finds nothing: the sender's redaction may
have left half a secret that only the sender's stel could recognize.

**The check is a list of shapes in this repo.** No dependency, and no entropy
score. `password = ...` is judged by its value, so placeholders, variable names
and ordinary words pass.

## Alternatives considered

### Redact the credential

One more recognizer, and nobody is stopped. Ruled out because the key is still
in the person's note and has to be replaced where it was issued. A quiet
`[API_KEY]` hides that. A pattern that matched only part of a key would also send
the rest.

### Remember the override in the ledger

The person would clear a finding once. Ruled out because `share_ledger/v1` is
strict and has shipped, so a new field needs a new version of a file that must
never be lost. Asking again at `send` also gives a second look after 24 hours.

### Add an optional field to `share_submission/v1`

Ruled out because 0.35.0 refuses unknown keys. The same file would be valid v1
to one stel and not to another. With v2, an older group is told that it cannot
read the version, which is right: it could not show the reviewer the claim.

### Write v2 always

One format to explain. Ruled out because no group on 0.35.0 could then accept
any share, for a field that is nearly always absent.

### Name the kinds in the claim

It would help the reviewer. Ruled out because the group would have to refuse a
kind it does not know, making each new pattern a format change, or print words
the sender chose.

### Refuse every long random-looking string

It would catch keys with no known shape. Ruled out because notes are full of
commit hashes, stel context ids and UUIDs. A check that is usually wrong teaches
people to pass the flag without reading.

## Consequences

- **It misses things.** A key with no known prefix that is not beside a word such
  as `token`, a password in a sentence, a secret split over two lines, or a
  password made of letters only after a colon all pass. The dry run still has to
  be read, and the docs say so.
- **A hex id assigned to a name such as `token` is refused**, because many real
  tokens look like that.
- **A proposal made before this check** is checked at `send`.
- **What has already landed is not checked again.**
- **The landed row does not record an override.** `stel_shares` refuses a changed
  set of columns, and existing relations would need a migration.
- **Redaction no longer asks the network for the public suffix list.** Presidio's
  email recognizer fetched it through tldextract. During a share it uses the copy
  tldextract ships, so an email address on a newer top-level domain can be
  missed until tldextract is upgraded. The `redact_pii` transform is unchanged.
