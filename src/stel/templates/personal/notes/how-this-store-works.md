# How this store works

A sample note. Delete it once your own notes are in this folder.

## What gets indexed

Every markdown file under `notes/`, in any subfolder. stel reads the file,
strips YAML frontmatter if there is any, splits the body into passages at
`##` and `###` headings, and publishes the passages to a search index inside
`target/personal.duckdb`. Nothing else on this machine is read, and with the
embedding provider this project starts with, nothing is sent anywhere.

## What a note needs

Nothing. The title is the first `# ` heading, or the file name when a note
has none. Headings are optional too: a short note is one passage, and a long
note without headings is split at paragraph boundaries into passages with no
section.

## Keeping it current

Run `stel run` after you write. Only notes whose content changed are read
again, so a run over a large folder with one edited note takes about as long
as a run over that one note. Delete a note and its passages leave the index
on the next run.
