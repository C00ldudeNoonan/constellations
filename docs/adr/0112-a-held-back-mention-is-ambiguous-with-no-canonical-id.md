# ADR-0112: A mention the ordinary-word guard holds back is `ambiguous` with no canonical ID

- **Status:** proposed
- **Date:** 2026-12-31
- **Prompted by:** #1158 (ALE-1522, theme ALE-52)

## Context

`link_entities` links `low` to the ticker `LOW`, because `normalized` ignores
case, and `exact` still links `LOW` in an upper-case heading. The guard holds such
a mention back unless something shows the name is meant. #1158 asks that a
held-back mention be recorded with the outcome `ambiguous` and a reason.

**`ambiguous` already has readers.** Until now it meant that several canonical
IDs tie, with one row for each and the ID in `canonical_id`. Graph export and
`supersede_relations` drop those rows. Two readers do not: a star map draws
`matched` and `ambiguous` rows by default, and `link_namespace_counts` counts the
distinct `canonical_id` values of every status. With the ID in place, both would
go on counting `low` as the company, which is the fault the guard removes.

**A marker is text beside the mention.** `link_entities` reads mentions and
aliases. A mention row has the mention's text and its offsets, and not the
document.

## Decision

**A held-back mention has status `ambiguous`, a null `canonical_id`, a
`status_reason`, and the entity in `held_canonical_id`.** A reader that goes by
the ID sees no entity, and one that counts statuses sees a mention that was not
settled. The two columns exist only under `require_context`, so a table built
without the guard keeps its schema. `on_ambiguity: error` ignores these rows:
it is for ties in the alias table, and the guard is expected to hold mentions
back.

**The text comes from a model the project names,** `context_markers.documents`.
It is a reference dependency joined on the document, so an edited text re-links
that document only. A mention that is not at its offsets in that text gets no
marker, and the run logs how many there are.

**Only an alias that is not flagged vouches for another.** That holds even when a
marker let the flagged one link: `$LOW` in one sentence says nothing about "a new
low" in the next.

**`ALIAS_RESOLVER_VERSION` does not move.** It is in the `code_version` of every
alias-table model, so a bump would re-link projects that do not use the guard.
The guard's own version and the word list join the identity only under
`require_context`.

## Rejected

- **Keep the ID in `canonical_id`.** One column fewer, and every existing reader
  of `ambiguous` rows shows the wrong links.
- **A fourth status, `held_back`.** Clearer by itself, but the three statuses are
  a contract that projects pin with `accepted_values`, and #1158 asks for
  `ambiguous`. `status_reason` tells the two apart.
- **Have the detector put the surrounding text on each mention.** No second read
  of the documents, but `nlp_entities` does not write it, so every project would
  need its own transform before the guard could see a `$`.
- **Accept any `(LOW)`.** "Prices (low) fell" would link. The parentheses must
  follow another detected mention that is not flagged.
- **A downloaded word list or a frequency corpus.** Larger, with a licence and a
  provenance to carry in the wheel. The bundled list is written for stel, and a
  project can replace it.
- **Count an alias table's rows in `stel plan`.** A plan reads no model table. It
  says that it did not count them.

## Consequences

- A project transform that keeps `ambiguous` rows and calls
  `project_entity_link` fails on a held-back row, because that function refuses
  an empty `canonical_id`. That is the right outcome, and it is a new one for a
  project that turns the guard on.
- Turning on `require_context` for an incremental table adds columns, so it needs
  `--full-refresh` or `on_schema_change: append_new_columns`.
- The `documents` model is read whole on each run.
- A document that has a real name of the entity lets its "low" link too, unless
  the namespace matches `exact`.
