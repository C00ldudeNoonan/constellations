# ADR-0107: A rule matches a session's recorded facts, and the sender states only what the group's rules ask

- **Status:** proposed
- **Date:** 2026-12-30
- **Prompted by:** #1137 (ALE-1166, theme ALE-1142), its first half; fills in the
  `repo` and `workflow` matchers of
  [ADR-0083](0083-a-share-needs-the-persons-consent-and-the-orgs-permission-checked-on-each-side.md),
  and builds on
  [ADR-0087](0087-a-share-lands-through-a-group-side-command-not-an-mcp-write-tool.md)
  and
  [ADR-0093](0093-a-session-is-shared-as-one-findings-file-and-its-sources-are-the-whole-sessions.md)

## Context

ADR-0083 lists the matchers of a sharing rule and settles how rules combine and
what a missing fact does. `session` and `kind` shipped; a policy with `repo` or
`workflow` was refused at load. The transcript has recorded both since v1.3.

It leaves open what a value looks like, what a session with several values
means, and how the group gets facts that only the person's machine has. Four
facts about the code bear on that:

- A session is several documents: its own, and one for each subagent or thread.
  Each has its own repository and workflows.
- A document whose folders are in two repositories records
  `several_repositories` and names neither.
- `share_submission/v3` holds no repository and no workflow, and neither does
  the landed row. The policy is asked at arrival and again at every build.
- `project_path` is the first folder a session worked in. A later one is not kept
  and nothing says that there was one.

## Decision

**The version stays `sharing_policy/v1`.** ADR-0083 defined these matchers as
part of v1, and every stel that reads v1 refuses a matcher it does not know. A
policy that uses neither keeps its `policy_version`.

**A fact is the whole session's, or it is not known.** It is the union over the
documents that ADR-0093 reads for sources. One gap in one of them makes the fact
unknown, never a shorter list.

**A `deny` or `hold` needs one of a session's values, and an `allow` needs all of
them, in one rule.** What was done in the second repository is in the share too,
and neither side permits anything by default.

**A value is exact, or a beginning and a final `*`.** Case is not compared. The `*`
stands for anything, `/` included. A repository value that no recorded identity
could equal is refused at load: a URL, a folder, `acme/platform` without its host.

**A host without a dot settles nothing.** `github-work/acme/platform` comes from an
alias in an SSH config and can be any server. When the rest of the name fits, the
rule cannot be checked.

**The sender's file states a fact only if an org rule matches on it.** It is then
a `share_submission/v4`, the fact is stated whole, the dry run marks it as sent, and
the accepted hash covers it. Otherwise the file is still a v3. The group cannot
check what is stated, and says so in the review. What is not stated is unknown, so
a sender who skips the check is refused by a `deny`.

**The landed row keeps what was stated**, as JSON text in one nullable column,
`session_facts`. A relation from an earlier stel gains it when a row first needs it.

**Left out, and refused at load:**

- `project`. A `deny` on a folder would miss a session that started in another
  one, and nothing in the transcript shows it.
- `require`. ADR-0083 lets it apply only where the person was shown the rule before
  the session, and nothing records that. Every share is also the person's own
  command today, so there is nothing for it to turn on.
- `direction: in`. ADR-0083 puts it in the personal server, as a preference over
  search results. It shares no code with this.
- `topic`, which needs a classifier with a measured miss rate.

`redact` and `notify` stay settings of a rule, as ADR-0083 has them, and not actions.
`notify` prints who to tell. stel sends nothing.

## Alternatives considered

### Send every session's facts, whatever the policy asks

Simpler, and a rule added later could be asked of what has already landed. It
gives the group the name of every private repository and command of everyone who
shares, for rules it may never write.

### An `allow` that needs only one value

The usual reading, and it does not trip over `/clear`. A session that moved from
an allowed repository to a private one would then be allowed, with nothing said.

### Call it `sharing_policy/v2`

It would mark the change. Every policy would have to be edited or two versions
read, and an old stel refuses the file either way.

### Regular expressions, or `*` in the middle

More can be said. A pattern that is slightly wrong still loads, and in a `deny`
that is a leak nobody sees. An org's policy also runs on other people's machines.

### Stop a `*` at `/`, as a shell does

`gitlab.com/acme/*` would then not cover `gitlab.com/acme/data/etl`, and the `deny`
that someone wrote for all of `acme` would miss it.

### Two array columns in the landing relation

Easier to query. BigQuery has no null array, so "not stated" would come back as
"ran no workflow", and a `deny` would let it through.

## Consequences

- **A new org `deny` on a repository unpublishes every session that did not state
  one**, because its rows cannot be checked. The rows stay. The senders have to
  send them again.
- **An `allow` on a workflow has to list the everyday commands too**, or end in `*`.
- **A false statement is not caught.** The operator vouches for the sender
  (ADR-0087), and this adds nothing to that.
- **A `deny` is as good as the recorded name.** A fork, a second host name or a
  renamed repository is another repository to a rule.
- **Everyone who shares has to upgrade before the org adds such a rule.** stel
  0.36.0 finds the policy invalid, and shares nothing.
- **An org's rules name its repositories and workflows** to everyone who can read
  its policy through the MCP server.
- **Landing the first row with facts adds a column**, and `stel intake` of 0.36.0
  then refuses the relation.
