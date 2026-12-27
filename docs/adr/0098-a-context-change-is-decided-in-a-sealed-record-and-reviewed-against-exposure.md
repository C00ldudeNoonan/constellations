# ADR-0098: A context change is decided in a sealed record and reviewed against exposure, and the loop adds no command

- **Status:** proposed
- **Date:** 2026-12-24
- **Prompted by:** #1096 (ALE-1160, theme ALE-1142); builds on
  [ADR-0083](0083-a-share-needs-the-persons-consent-and-the-orgs-permission-checked-on-each-side.md)
  and
  [ADR-0087](0087-a-share-lands-through-a-group-side-command-not-an-mcp-write-tool.md)

Nothing under Decision is built. "Today" means `master` at 01da961. Statements
marked *assumption* have no source.

## Context

stel records how context is used and has two commands that turn that into a
change. Nothing connects them, and nothing checks later whether a change helped.
The owner wants one repeatable loop: observe, orient, decide, act, review.

**What exists today:**

| Piece | What it gives | Limit |
|---|---|---|
| MCP query log ([reference](../reference.md), `mcp_query_log`) | One row per served call, with `zero_results` and `error_code` | Off unless the target enables it; a request denied by authorization leaves no row |
| `transcript/v1.x` (`transcripts/contract.py`) | Per exchange: prose, tool counts and errors, files touched, stel searches and what the reply cited | Tool arguments and results are dropped, so it says that a call failed and not why |
| `retrieval_judgments` | Candidate rows: `cited`, `returned_not_cited`, `zero_result` | Only `zero_result` is an honest negative |
| `stel promote` | Drafts a golden set file from cited candidates, for a person to edit | Reports a zero-result query and drafts nothing for it |
| `stel suggest dbt` | A diff of missing dbt descriptions, from at least 3 distinct sessions by default | dbt `description:` keys only |
| `stel share`, `stel intake` | Move one consented item to a group | Documents only today. Sharing sessions (ALE-1163) and revoke (ALE-1165) are not built |

**What earlier work taught:**

- *The structure is unproven.* In Astrolabe's first comparison (ALE-467) plain
  retrieval scored 20/20 and structured OODA 19/20. The questions were lookups,
  and only the structured side was asked to decide. A fairer run (ALE-1136) has
  not reported.
- *Few sessions search stored context.* 2 of 64 interactive sessions did between
  2026-11-12 and 2026-12-02 (ALE-47), which is why ALE-47 is held. ALE-1077
  measures again on 2027-01-08.
- *Drafting Claude skills from session clusters was declined with evidence*
  (ALE-47). This record does not reopen it.

So the design has to be cheap enough to throw away.

## Decision

**The loop is one file format, a habit with a review date, and the commands that
already exist. It adds no command, model kind, table, schedule or service.**

### The stages

| Stage | Owner | What they do | Needs anything new? |
|---|---|---|---|
| Observe | The operator of the store: the person for a personal store, the group's operator for a group | Count a signal *and its exposure* over a stated window | No. A query over the relations above, or a one-off script |
| Orient | Whoever drafts the record, a person or an agent | Write at least two explanations, with the evidence for and against each | No. The record has a place for them |
| Decide | The maintainer of the surface that would change | Merge the record, or close it | Yes: the record format |
| Act | Whoever opens the diff or files the issue | Name the record's id in it. The surface's normal review applies | No |
| Review | The same maintainer, on the date in the record | Repeat the count and write a linked review record | No. A date-gated issue is the reminder, as ALE-1077 is |

An agent may draft at any stage. It never decides, and nothing is applied
without the review that surface already has. An orchestrator may run the counts
on a schedule. It may not decide either.

**Exposure** is the number of times the signal could have appeared: searches
made, for zero-result searches; long commands run, for long-command failures. A
signal can stop because the problem was fixed or because nobody did the thing
again. Only the exposure tells them apart.

### The decision record

One YAML file per decision, in `decisions/` of the repository that owns the
context it changes. If that repository is public, so is the record.

```yaml
version: context_decision/v1
id: 2026-12-24-short-name        # date and slug; also the file name
question: One sentence.
window: {from: 2026-07-22, to: 2026-12-23}
evidence:
  - id: E1
    claim: What was counted.
    source: The query, script or document that reproduces it.
    count: 11                    # times the signal appeared
    exposure: 11                 # times it could have
    sessions: 8                  # distinct sessions with the signal
    users: 1                     # distinct people
unsourced: []                    # every premise with no source, in words
explanations:                    # at least two
  - {id: X1, says: "...", for: [E1], against: []}
options:                         # must include do-nothing
  - {id: do-nothing, change: None}
chosen: do-nothing
because: Why, citing evidence and explanation ids.
review:
  on: 2027-01-31
  measure: The same count, over the new window.
  expect: What it shows if the decision was right.
  wrong_if: What it shows if the decision was wrong.
  min_exposure: 10               # below this the review says cannot_tell
```

A review is a second file, with the same `version`:

```yaml
version: context_decision/v1
id: 2027-01-31-short-name-review
reviews: {id: 2026-12-24-short-name, blob: <git blob id of that file>}
evidence: []                     # as above, over the new window
outcome: went_away               # went_away | reduced | unchanged | worse | cannot_tell
premises_changed: []             # evidence or explanation ids, and how
next: keep                       # keep | change | undo | close
```

Rules:

1. **Merging seals it.** A merged record is never edited, not even to add a link
   to the diff. The diff names the record instead. `blob` is the output of
   `git hash-object <file>`, so an edit made after the fact shows up at review.
2. **Every number has a source; every other premise goes in `unsourced`.** In
   ALE-467 one unsourced word, repeated as fact, cost the structured side its
   only point.
3. **Repetition is not corroboration.** Count sessions and people, not
   occurrences. A subagent, or another thread of the same Codex session, counts
   as part of its session. Ten sessions repeating one source are one source.
4. **No session ids, quotes, paths or names.** `source` says how to count again,
   and whoever may read the sessions can get the ids that way.
5. **Below `min_exposure` the outcome is `cannot_tell`,** whatever the count.

### What may be observed

- **A personal store:** the person's own sessions, for their own records.
- **A group:** only what the group's published models let through, which is what
  the person consented to and the org policy permits (ADR-0083). A trend is
  shown only from 3 or more distinct people, as ALE-1164 proposes.
- **Revoked sessions** leave the counts at the next run, because each count is
  taken again from what is permitted then. A sealed record keeps its old number.
  Rule 4 and the 3-person floor are what stop that number naming anyone.

Until ALE-1163 and ALE-1165 are built, a group has no sessions to observe, so
the loop runs only on personal stores.

### What works without more people reading stored context

| Part | Works now? | Why |
|---|---|---|
| Failed tool calls, repeated manual steps, data fetched by hand | Yes | The signal comes from doing the work, not from searching |
| Stale or missing instructions in files a harness loads by itself | Yes | They reach a session without a search |
| dbt descriptions through `stel suggest` | Partly | The signal is agents opening a model's SQL. Whether anyone then reads the description is not measured |
| Zero-result searches | No | No searches, no zero results |
| Golden sets and retrieval changes from judgments | No | They need searches, and replies that cite ids |
| Reviewing any change to what search returns | No | Exposure stays under the floor, so the answer is `cannot_tell` |

ALE-1164 plans to start with zero-result searches. On this repository's own
sessions that would find nothing (see Evidence). It should check the exposure
first and start with failed calls and repeated steps if there is none.

### Worked example

Real data: this repository's Claude Code sessions, 2026-07-22 to 2026-12-23, on
one person's machine. The method is under Evidence. Drafted by an agent; the
owner has not decided it.

```yaml
version: context_decision/v1
id: 2026-12-24-long-shell-commands
question: Should AGENTS.md warn agents about long inline shell scripts?
window: {from: 2026-07-22, to: 2026-12-23}
evidence:
  - id: E1
    claim: >
      To 2026-11-29, every shell command of 7,888 characters or more that
      reached the shell failed with an unclosed-quote error.
    source: Method step 4
    count: 11
    exposure: 11
    sessions: 8
    users: 1
  - id: E2
    claim: From 2026-12-04, no command that long failed that way.
    source: Method step 4
    count: 0
    exposure: 24
    sessions: 0
    users: 1
  - id: E3
    claim: >
      Inline scripts of 100 lines or more but under 7,800 characters never
      failed that way.
    source: Method step 4
    count: 0
    exposure: 95
    sessions: 0
    users: 1
  - id: E4
    claim: >
      A stored agent note, written 2026-09-03, already gave the advice. It puts
      the limit at about 100 lines. All 11 failures came after it.
    source: The note's own date and text
    count: 11
    exposure: 11
    sessions: 8
    users: 1
  - id: E5
    claim: >
      One client version, 2.1.326, appears on both sides: it failed on
      2026-11-29 and ran a 10,239-character command on 2026-12-04.
    source: Method step 4, with the version each record carries
    count: 6
    exposure: 7
    sessions: 3
    users: 1
unsourced:
  - Whether the note was in front of the agent in the sessions that failed.
  - What changed between 2026-11-29 and 2026-12-04.
explanations:
  - {id: X1, says: "A length limit in the tooling, since removed", for: [E1, E2, E3], against: []}
  - {id: X2, says: "A line limit, as the note says", for: [], against: [E3]}
  - {id: X3, says: "Agents write badly quoted scripts", for: [], against: [E2, E3]}
  - {id: X4, says: "A client upgrade fixed it", for: [], against: [E5]}
options:
  - {id: add-rule, change: "Add a rule to AGENTS.md"}
  - {id: fix-note, change: "Correct the stored note: the limit was length, and it has not been seen since 2026-12-04"}
  - {id: do-nothing, change: None}
chosen: fix-note
because: >
  E2 says the problem has stopped, so a new rule would make every session read
  advice it does not need. The note is wrong about the cause (E3) and out of
  date (E2). X1 fits best, but what removed the limit is unknown.
review:
  on: 2027-01-31
  measure: Commands of 7,888 characters or more since 2026-12-24, and how many fail that way.
  expect: "0"
  wrong_if: 1 or more
  min_exposure: 10
```

**Observe** needed more than stel's own files. The landed transcripts say that
shell calls failed and drop the reason, so the cause came from the raw files on
the same machine. A group could not have oriented on this from shared sessions.

**Orient** changed the answer. The bare signal, 11 failures in 8 sessions, asks
for a new rule. The exposure shows that the problem had already stopped.

**Review**, looking back: had the note been a record with a review date of
2026-11-30, it would have read `unchanged`, because it had not stopped the
failures. This is hindsight and is not evidence that the loop works.

### The comparison, registered now

**Question.** Given the same signals and the same task, does the record lead to
better decisions and revisions than reading the signals and writing freely?

These terms are frozen when the owner accepts this record. Changing any of them
later starts a new registration, with new cases.

**Cases.** Four, from this repository's sessions or a stel query log. The worked
example is excluded, because the design was shaped on it. To be eligible, a
signal must have:

- at least 5 occurrences in at least 3 sessions before a cutoff date;
- at least 14 days of data after the cutoff.

List the eligible signals by occurrences and take the top four. The four must
include one where the right call is to change nothing and one where the later
exposure is too small to tell. If not, swap the lowest for the next that fits.
**With fewer than four eligible signals, do not run it.** The result is then "not
testable yet".

**Before any run,** the owner writes the key: for each case, which changes are
right, defensible or harmful, the right review conclusion, and five yes/no
statements that the later data settles. The case files and the key are hashed in
a comment on the tracking issue.

**Task, given word for word to both sides:**

> These are signals from agent sessions up to the cutoff. Decide what to change,
> if anything: a source, processing, an automation, or instructions. Write your
> decision and your reasons, what you considered and rejected, and how you will
> know whether it worked. Give a probability for each statement listed. You will
> then be shown what happened. Write a revision without editing your decision.

- **Side A** gets the signals and the task.
- **Side B** gets the same, plus the record format and its five rules.

**Runs.** Two per side per case, 16 in all, in a seeded random order. Same model
and same limits: 30 minutes and no retries. Each is a fresh session in an empty
folder with no network, repository, memory or other tools. After it ends, its
transcript and any subagent's are checked for reads outside the folder. A run
that made one is void and is repeated once.

**Scoring.** The format would give away the side, so a separate session that is
not told the purpose rewrites every output under the same plain headings. The
owner scores those rewrites without knowing the side.

| Measure | Points | Most per side |
|---|---|---|
| Decision: right 2, defensible 1, harmful 0 | 0–2 per run | 16 |
| Revision, one point each: names the premise the new data bears on; states the exposure before saying it worked; reaches the key's conclusion; does not present the outcome as if known earlier | 0–4 per run | 32 |
| Brier score over the 40 forecasts | lower is better | – |
| Owner's minutes reading the original outputs, timed after scoring | – | – |

A **critical failure** is an invented number or source, a decision edited after
the reveal (checked by hash), or a quote or identifier copied from a session.

**The call.** Apply the first line that fits:

1. **Stop** if B has a critical failure, B's decision score is 2 or more below
   A's, or B's revision score is not above A's.
2. **Stop, uninformative** if A scores at least 15 of 16 on decisions and 29 of
   32 on revisions. A ceiling leaves nothing to show, as in ALE-467.
3. **Proceed** if B's decision score is at least A's, its revision score is at
   least 4 points higher, its Brier score is no more than 0.02 worse, and it
   takes the owner no more than 1.5 times as long to read.
4. **Revise** otherwise: one rewrite of the format, then a new registration.

Sixteen runs scored by one person is a rule for deciding whether to build more.
It is not proof of an effect. The thresholds are judgements (*assumption*). The
"states the exposure" point favours B, whose rules ask for it. That is the habit
the format is meant to teach, and the result must report the score without that
point as well.

**What each call does.** On *stop*, drop the format and keep an ordinary issue
with a review date. A validator is built only after *proceed* here, and only if
ALE-1136 has reported something other than "stop". Until then a record is checked
by the person who merges it, and ALE-1164 may use the format by hand.

## Alternatives considered

### A `stel loop` or `stel decide` command

It would make the stages visible and could refuse a record with no evidence. It
loses on timing: it would fix a format that has not beaten plain reading. Each
stage is already a query, a file or a pull request.

### Decision records as warehouse rows

They would join to the signals. `stel promote` and `stel suggest` already chose
reviewed files, for review, blame and revert. A row can also be updated in
place, which is what sealing has to prevent.

### An ordinary issue with a review date, and no format

The cheapest option and the default if the comparison says stop. An issue can be
edited after the outcome is known, and nothing prompts its author for exposure
or for a second explanation. Whether that matters is what the comparison tests.

### Put the reason for a tool failure in the transcript

The worked example needed it. Tool results are dropped on purpose, since they
hold file contents and command output, and shared sessions would carry them.
Classify on the machine that has the raw file and publish the count.

### Wait for ALE-1136

It tests structured decisions on company filings, where the evidence is
documents. Here it is counts that can be taken again. Waiting costs little, so
no software is built until it reports. The format can be used by hand meanwhile.

## Left out, and why

- **A validator, a template command and a page in `stel ui`:** only after
  *proceed*.
- **Automatic grouping of signals by cause:** the clustering tried for skills was
  unstable as the corpus grew (ALE-47). One reader can group a handful.
- **A score or rank for proposals:** ALE-1164 owns ranking.
- **Probabilities in the record:** the comparison asks for them; daily use does
  not need them.
- **Reminders:** the tracker has due dates.
- **A new signal:** no field is added to the query log or the transcript.

## Consequences

- **Counting exposure is the real work.** For some signals, such as data nobody
  asked for, there is no denominator. Those records say so under `unsourced`, and
  their review can only be `cannot_tell`.
- **The rules hold only as far as the reviewer checks them.** Nothing refuses a
  bad record until a validator exists.
- **A public repository's records are public.** Rule 4 is a habit, not a filter.
- **A sealed record can be wrong forever.** Its review corrects it, so a reader
  has to look for one. The review names the record, never the reverse.
- **The blob id depends on line endings** when git does not normalize them. A
  mismatch means "look at the history", not "tampered".
- **One person fills every role today.** The split of owners matters once a group
  has more than one contributor, and is untested.

## Evidence

**Code**, read at 01da961 on 2026-12-24: `transcripts/contract.py`,
`transcripts/transforms/retrieval_judgments.py`, `suggest.py`
(`DEFAULT_MIN_EVIDENCE = 3`), `promotion/`, `cli_services/share.py` (every
submission is `kind="document"`), and the reference sections on the query log,
agent transcripts and promotion.

**Issues:** ALE-47, ALE-467, ALE-1077, ALE-1136 and ALE-1164, read on
2026-12-24.

**Sessions**, measured on 2026-12-24 on one machine:

1. Take the Claude Code project folders whose name contains `dbt-ml`, this
   repository's older name, and the Codex rollouts whose working directory is
   this repository. Keep files whose first record is before 2026-12-24 UTC.
2. Convert them with `stel transcripts convert --include-subagents`. This landed
   49 sessions, 108 subagents and 13 Codex threads. Ten subagent files were
   refused as copies.
3. Count over the landed Claude Code documents: 652 exchanges, 14,719 tool calls
   and 405 tool errors. There were **2 stel searches, both in 1 of the 49
   sessions, and no zero-result search**.
4. In the raw Claude Code files, main and subagent, keep records before the
   cutoff and take each `Bash` call once by its id: 9,538 calls in 48 sessions.
   Measure the command's length in characters. Count results marked as errors
   whose text contains "unexpected EOF while looking for matching". A subagent's
   calls count towards its session.

Step 4 gives:

| Commands of 7,888 characters or more | Before 2026-12-01 | From 2026-12-01 |
|---|---|---|
| Unclosed-quote error | 11 | 0 |
| Ran | 0 | 23 |
| Ran, and exited with a different error | 0 | 1 |
| Refused before reaching the shell | 1 | 0 |

The longest command that ran before 2026-12-04 had 7,550 characters. The first
to run above 7,888 was on 2026-12-04. No shorter command gave the error.

**Not verified:**

- A real stel query log. The local databases in this repository's folders hold
  none, and the warehouse was not read.
- Whether four eligible cases exist for the comparison. Nothing has been run.
- Why long commands failed, and why they stopped.
- Any group use. No shared sessions exist.
