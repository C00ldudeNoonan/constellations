# __PROJECT_NAME__: notes people share with their group

Someone keeps notes in their own personal project. They share one with this
group, whoever runs this project accepts it, and the group's agents can find it.

## Before anyone shares

Tell the people who will use this:

- **Withdrawing a share waits for the operator.** There is no way to take text
  back at once. The group's agents can find it until the operator accepts the
  withdrawal file. It is deleted when the operator then runs `stel revoke`.
- **Delete share files by hand.** A share travels as a file with the full text in
  it. stel cannot reach the copies in a mailbox, a chat or a downloads folder.
- **Taking a share back is final.** This project refuses it from then on.
- **Redaction misses things.** It looks for patterns such as email addresses and
  card numbers. It does not look for passwords or API keys. Read the text.
- **The operator vouches for the sender.** `--from` is whatever the operator
  types. Nothing checks it, so accept a file only from someone you can identify.

The operator is also the only person who reads the text before other people's
agents do. It can hold instructions written for those agents.

## Set up

Accepting a share needs the `pii` extra and its language model, and serving the
index needs `mcp`. In a project environment:

```bash
uv add 'stel[pii,mcp]'
uv run python -m spacy download en_core_web_sm
```

Then edit `sharing.yml`. It allows notes to be shared with the access group
`team`. Change that to a group your readers hold.

## Share a note

**The person who wrote it** works in their own project, made with
`stel init mine --template personal`. It needs a `sharing.yml` of its own, which
can be two lines:

```yaml
version: sharing_policy/v1
rules: []
```

First they see exactly what would be shared, and accept it by its hash:

```bash
stel share propose notes/retries.md --access-group team --org-policy ../__PROJECT_NAME__/sharing.yml
stel share propose notes/retries.md --access-group team --org-policy ../__PROJECT_NAME__/sharing.yml --accept HASH
```

That starts a 24-hour hold. After it, they write the file:

```bash
stel share send notes/retries.md --org-policy ../__PROJECT_NAME__/sharing.yml --output ../retries.json
```

**The operator** works in this project. The first command shows the text and
writes nothing. The second accepts exactly that text:

```bash
stel intake ../retries.json --from ana --target local
stel intake ../retries.json --from ana --target local --accept HASH
stel run
stel test
```

Then both delete the file. Before the first share is accepted, `stel run` stops
with `cannot read 'stel_shares'`, because `stel intake` has not made it yet.

## Search it

`stel search` refuses this index, because the command line has no verified
reader. Search it through the MCP server, which needs to know the reader's
groups. For Claude Code, from this directory:

```bash
claude mcp add __PROJECT_NAME__ -e STEL_MCP_PRINCIPAL_ID=ben -e STEL_MCP_ACCESS_GROUPS=team -- stel --project-dir "$PWD" mcp serve
```

A reader without the group finds nothing. These variables are for one person
on their own machine: whoever sets them decides what they can read. For a server
that several people use, verify their tokens and give them groups with
`stel grants`, as the stel MCP guide describes.

## Take one back

The person writes a withdrawal, and hands it over like the share:

```bash
stel share withdraw notes/retries.md --output ../withdrawal.json
```

The operator reviews it, accepts it and deletes what was built from it:

```bash
stel intake ../withdrawal.json --from ana --target local
stel intake ../withdrawal.json --from ana --target local --accept HASH
stel revoke --target local
```

Search and the MCP server stop returning the share when the withdrawal is
accepted, and a server that is already running within 5 seconds. A summary built
from it is left out too, until `stel revoke` ends.

`stel revoke` does the deleting. It builds every model that reads the shares,
looks for the share in all of them, and exits 1 if a copy is left. It
also writes a notice to `.stel/revocations/`, which you hand to the person: stel
sends it to nobody.

## Change the policy

`stel run` checks every accepted share against `sharing.yml` as it is now:

- **A share the policy no longer allows** leaves the index. `stel run` names it
  and says why. Its row stays in `stel_shares`, so restoring the rule brings it
  back on the next run.
- **A missing or invalid `sharing.yml`** publishes nothing, which empties the
  index until it is fixed.
- **A new `redact` type** also applies to shares accepted before it, and needs the
  `pii` extra wherever you build.
- **A new `hold`** does not remove a share. Accepting it released the hold.

A build does not look again at the records a share named with `--source`. That
is checked when the share is accepted.

- **A new rule on a `repo` or `workflow`** cannot be checked for a session that was
  accepted before anyone asked. A `deny` takes all of those out, and their rows
  stay. The person can send the session again.

## Share what an agent session found

The same path carries a person's findings from an agent session, once
`sharing.yml` has the rule for sessions that is commented out in it. The person
writes a note with one `## ` section per finding, each opening with a line like
`Exchanges: 4, 7`, and proposes it with
`stel share propose FINDINGS --session LANDED`. Every group record the session
used travels with it and is checked here. See "Share an agent session" in the
reference.

A rule can also match on the repository a session worked in and the workflows it
ran. The sender's file then states them, and nothing here can check that they are
true. See "Rules on a repository or workflow" in the reference.

## See which sessions used the same records

A search hit from a shared session has a `shared_session` in its `entities`. An
agent can pass that `entity_id` to the MCP server's `get_entity_neighbors`, with
`hops` set to 2, to get the records the session used and the other sessions that
used them.

A reader is told only of sessions and records they may read. It joins sessions by
the group's own records and not by files, because a share does not say which files
a session touched.

## What gets built

```
stel_shares (written by `stel intake`)
  └─ raw_shares
       └─ document_registry   <- checks sharing.yml
            └─ passages
                 └─ document_chunks
                      ├─ chunk_embeddings ─ shares_search
                      ├─ session_links   <- names the session of a passage
                      └─ session_map     <- which session used which record
```

`stel_shares` and `raw_shares` hold every accepted share, including those the
policy no longer allows. Give your readers `shares_search` through the MCP
server, and not the warehouse itself.

To add this to a project you already have, copy `sharing.yml`, `sources/`,
`models/` and `transforms/` into it. Rename any model whose name you already use.

The text of each share goes to the embedding provider. It starts as
`deterministic`, which runs on this machine and does not rank by meaning. See
the comment in `models/chunk_embeddings.yml`.
