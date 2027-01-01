"""The stel project every conformance case is about.

Three models in a chain, `notes` -> `totals` -> `digest`, and one declared
downstream for each. stel's own tests build this project to make the stub's
recordings, and the cases marked **R** in ADR-0096 run real stel on it, so the
two cannot describe different projects.

Only the standard library: an integration's environment has no stel in it.

A variant reads the shares a group's people sent, in place of a folder: the same
three models, in a project where `stel revoke` has something to do.
"""

from __future__ import annotations

import json
from pathlib import Path

MODELS = ("notes", "totals", "digest")
# Each declared downstream, and the one model it reads.
DOWNSTREAMS = {"notes_board": "notes", "totals_mart": "totals", "digest_mail": "digest"}
PROJECT_NAME = "shop"
TARGET = "dev"

_PASSING_TEST = "- not_null: note_id"
_FAILING_TEST = "- matches_regex: {column: note_id, pattern: '^z'}"

# What `totals` does is read from a file at run time, so one project can raise,
# hang and recover without its code, and therefore its code_version, changing.
_TOTALS = '''\
import json
import os
import pathlib
import signal
import time

_CONTROL = pathlib.Path(__file__).resolve().parent.parent / "control"


def run(deps):
    orders = _CONTROL / "totals.json"
    control = json.loads(orders.read_text(encoding="utf-8")) if orders.exists() else {}
    if control.get("raise"):
        raise ValueError("totals was told to fail")
    if control.get("signal"):
        signal.raise_signal(signal.SIGINT)
    if control.get("hang"):
        (_CONTROL / "pid").write_text(str(os.getpid()), encoding="utf-8")
        (_CONTROL / "started").write_text("", encoding="utf-8")
        while not (_CONTROL / "released").exists():
            time.sleep(0.05)
    return deps["notes"].select("note_id")
'''


_RETRIEVAL = """\
      retrieval:
        default: primary
        allow_public_indexes: true
        stores:
          primary:
            type: lancedb
            path: target/lancedb
            collection_template: '{project}__{target}__{collection}'
"""
_SEARCH = """\
version: 2
models:
  - name: notes_search
    depends_on: [ref('notes')]
    materialization: incremental
    search:
      access: public
      store: primary
      collection: context
      id_field: note_id
      document_id_field: note_id
      chunk_id_field: note_id
      text_fields: [note_id]
      return_text_fields: [note_id]
      vector:
        field: embedding
        dimensions: 2
        metric: cosine
        search: exact
        embedding:
          provider: fixture
          model: deterministic-2d-v1
          provider_contract_version: 2
          provider_implementation: tests:v1
          semantic_config_fingerprint: deterministic-2d-v1
          dimensions: 2
      query:
        modes: [vector]
        consistency: strong
      on_index_change: fail
      batch_size: 2
"""


def _files(*, guard: bool, failing_test: bool) -> dict[str, str]:
    downstream = "".join(
        f"  - name: {name}\n    type: other\n    depends_on: [ref('{model}')]\n"
        for name, model in DOWNSTREAMS.items()
    )
    deletion = "      on_source_deletion: guard\n" if guard else ""
    test = _FAILING_TEST if failing_test else _PASSING_TEST
    return {
        "stel_project.yml": (
            f"name: {PROJECT_NAME}\nversion: '0.1.0'\nprofile: {PROJECT_NAME}\n"
            f"downstream:\n{downstream}"
        ),
        "profiles.yml": (
            f"{PROJECT_NAME}:\n  target: dev\n  outputs:\n    dev:\n      warehouse:\n"
            "        type: duckdb\n        path: ./target/db.duckdb\n        schema: main\n"
        ),
        "sources/src.yml": (
            "version: 2\nsources:\n  - name: docs\n    path: data/docs\n"
            "    file_pattern: '*.json'\n"
        ),
        "models/notes.yml": (
            "version: 2\nmodels:\n  - name: notes\n    source: ref('docs')\n"
            "    materialization: incremental\n"
            f"    extraction:\n{deletion}      backend: json\n      options:\n"
            "        fields: [note_id]\n"
            f"    tests:\n      {test}\n"
        ),
        "models/totals.yml": _transform("totals", "notes"),
        "models/digest.yml": _transform("digest", "totals"),
        "transforms/totals.py": _TOTALS,
        "transforms/digest.py": "def run(deps):\n    return deps['totals']\n",
        "data/docs/d0.json": json.dumps({"note_id": "n0"}),
        "data/docs/d1.json": json.dumps({"note_id": "n1"}),
    }


def _transform(name: str, upstream: str) -> str:
    return (
        f"version: 2\nmodels:\n  - name: {name}\n    depends_on: [ref('{upstream}')]\n"
        "    materialization: full\n"
        f"    transform:\n      type: python\n      module: transforms.{name}\n"
    )


def write_project(root: Path, *, guard: bool = False, failing_test: bool = False) -> None:
    """Write the project. `guard` makes `notes` refuse a source deletion until a
    person approves it; `failing_test` gives `notes` a test its rows fail."""
    for name, text in _files(guard=guard, failing_test=failing_test).items():
        _write(root / name, text)


def read_shares(root: Path) -> None:
    """Make `notes` hold the landed shares instead of the documents of a folder."""
    source = root / "sources" / "src.yml"
    _write(
        source,
        "version: 2\nsources:\n  - name: docs\n    path: warehouse://stel_shares\n"
        "    key_column: share_id\n",
    )
    for name in ("models/notes.yml", "transforms/totals.py"):
        path = root / name
        _write(path, path.read_text(encoding="utf-8").replace("note_id", "share_id"))
    _write(
        root / "sharing.yml",
        "version: sharing_policy/v1\nrules:\n  - id: notes\n    direction: out\n"
        "    match:\n      kind: [document]\n    action: allow\n    access_groups: [team]\n",
    )


def fix_test(root: Path) -> None:
    """Correct the test, with no new data."""
    path = root / "models" / "notes.yml"
    text = path.read_text(encoding="utf-8")
    _write(path, text.replace(_FAILING_TEST, _PASSING_TEST))


def tell_totals(root: Path, **orders: bool) -> None:
    """`raise=True`, `hang=True`, `signal=True`, or nothing to make it pass again."""
    _write(root / "control" / "totals.json", json.dumps(orders))
    for leftover in ("started", "pid", "released"):
        (root / "control" / leftover).unlink(missing_ok=True)


def release_totals(root: Path) -> None:
    """Let a hanging `totals`, and any that would hang after it, go on."""
    _write(root / "control" / "released", "")


def delete_a_document(root: Path) -> None:
    (root / "data" / "docs" / "d1.json").unlink()


def break_the_project(root: Path) -> None:
    _write(root / "models" / "notes.yml", "version: 2\nmodels:\n  - nme: notes\n")


def add_search_model(root: Path) -> None:
    """A search index over `notes`, which moves the project to the serving manifest."""
    profile = root / "profiles.yml"
    _write(profile, profile.read_text(encoding="utf-8") + _RETRIEVAL)
    _write(root / "models" / "search.yml", _SEARCH)


def started_file(root: Path) -> Path:
    """Appears once a hanging `totals` is running."""
    return root / "control" / "started"


def pid_file(root: Path) -> Path:
    """Holds the pid of the stel process that is hanging."""
    return root / "control" / "pid"


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
