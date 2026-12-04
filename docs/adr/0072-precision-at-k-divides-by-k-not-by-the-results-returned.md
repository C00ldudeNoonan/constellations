# ADR-0072: `precision@k` divides by k, not by the number of results returned

- **Status:** accepted
- **Date:** 2026-12-04
- **Prompted by:** #876 (audit NUM-04)

## Context

`precision_at_k` divided the relevant hits in the top k by the number of results
returned. When fewer than k came back (text mode, filters, a small corpus) one
relevant result out of one returned scored 1.0 at `precision@10`, and 0.1 once
nine other results followed it. `stel eval --compare` therefore rewarded the
variant that returned less, and a `precision_at_10` threshold passed on an index
that returned one row. No document defined the formula.

## Decision

`precision@k` is hits in the top k divided by k. Missing slots count as misses.
An empty ranking is 0.0. This is the textbook definition (Manning et al.,
Introduction to Information Retrieval) and the one scikit-learn-style tooling
and TREC use.

## Alternatives

### Divide by the results returned

The previous behaviour. Ruled out because it measures the purity of whatever
came back, not retrieval quality: a variant improves by returning nothing it is
unsure of, which is the opposite of what a gate on precision is for. Recall,
hit rate and MRR already show whether the index finds the answer.

### Divide by min(k, number of relevant ids)

R-precision style. Ruled out as a second definition under the same name: it makes
`precision@10` for a query with two relevant ids a different quantity from the
same metric for a query with ten, and nobody reading a threshold would expect it.

## Consequences

- `precision@k` can no longer exceed (relevant ids) / k, so a threshold on it is
  bounded by the golden set: a query with two relevant ids cannot score above
  0.2 at `precision@10`. Set `precision_at_10` thresholds with that in mind, or
  gate on recall, hit rate or NDCG instead.
- Scores of `precision@k` for queries that returned fewer than k results fall.
  A previously passing precision threshold can now fail; that is the point.
- No artifact schema or fingerprint moves.
