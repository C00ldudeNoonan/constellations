"""Every process-global registry in stel is restored between tests (issue #1147).

`tests/conftest.py` restores the ones it lists. This reads stel's source for the
rest, so a new registry fails here and not in whichever test runs after the one
that changed it.

What counts is a module-level name that starts with an empty container, that a
function rebinds with `global`, or that code in its module changes in place. Three
kinds of state are out of its sight: a registry kept on a class, a change made only
through another module, and a `functools` cache, which holds results a test can
recompute.
"""

from __future__ import annotations

import ast
import sys
from collections.abc import Iterator
from copy import deepcopy
from pathlib import Path

from stel.providers.registry import list_inference_providers
from tests.conftest import RESTORED_STATE, restore_process_state

SRC = Path(__file__).resolve().parents[1] / "src"

# Process state that is deliberately left as a test leaves it, with the reason.
EXEMPT = {
    ("stel.execution.extraction", "_swept_stale_fetch_dirs"): (
        "restoring it would sweep the machine's temp directory again in every test "
        "that runs a project; the tests of the sweep reset it themselves"
    ),
}

_CONTAINER_CALLS = frozenset(
    {
        "Counter",
        "OrderedDict",
        "WeakKeyDictionary",
        "WeakSet",
        "WeakValueDictionary",
        "defaultdict",
        "deque",
        "dict",
        "list",
        "set",
    }
)
_MUTATORS = frozenset(
    {
        "add",
        "append",
        "clear",
        "discard",
        "extend",
        "insert",
        "pop",
        "popitem",
        "remove",
        "setdefault",
        "update",
    }
)


def _starts_empty(value: ast.expr) -> bool:
    """An empty container, or a literal that holds one."""
    match value:
        case ast.Dict(values=items) | ast.List(elts=items):
            return not items or any(_starts_empty(item) for item in items)
        case ast.Call(func=ast.Name(id=name) | ast.Attribute(attr=name)):
            return name in _CONTAINER_CALLS and all(
                isinstance(arg, ast.Name) for arg in value.args
            )
    return False


def _module_values(tree: ast.Module) -> Iterator[tuple[str, ast.expr]]:
    for node in tree.body:
        match node:
            case ast.Assign(targets=[ast.Name(id=name)], value=value):
                yield name, value
            case ast.AnnAssign(target=ast.Name(id=name), value=ast.expr() as value):
                yield name, value


def _changed_names(tree: ast.Module) -> Iterator[str]:
    for node in ast.walk(tree):
        match node:
            case ast.Global(names=names):
                yield from names
            case ast.Subscript(value=ast.Name(id=name), ctx=ast.Store() | ast.Del()):
                yield name
            case ast.Call(func=ast.Attribute(value=ast.Name(id=name), attr=attr)) if (
                attr in _MUTATORS
            ):
                yield name


def _process_state(source: str) -> set[str]:
    tree = ast.parse(source)
    values = dict(_module_values(tree))
    empty = {name for name, value in values.items() if _starts_empty(value)}
    return empty | (values.keys() & set(_changed_names(tree)))


def test_every_registry_in_stel_is_restored_or_exempt() -> None:
    found = {
        (".".join(path.relative_to(SRC).with_suffix("").parts), name)
        for path in sorted((SRC / "stel").rglob("*.py"))
        for name in _process_state(path.read_text(encoding="utf-8"))
    }
    restored = {(module, name) for module, names in RESTORED_STATE.items() for name in names}

    assert found - restored - EXEMPT.keys() == set(), (
        "stel gained process-global state that no fixture restores: add it to "
        "RESTORED_STATE in tests/conftest.py, or to EXEMPT here with the reason"
    )
    assert (restored | EXEMPT.keys()) - found == set(), "listed, but no longer in stel"


def test_whatever_a_test_leaves_in_a_registry_is_undone() -> None:
    """Changed in place, then replaced by another object: both are undone."""
    places = [
        (sys.modules[module], name) for module, names in RESTORED_STATE.items() for name in names
    ]
    before = [
        (value, deepcopy(value) if isinstance(value, dict) else value)
        for value in (getattr(module, name) for module, name in places)
    ]

    for module, name in places:
        value = getattr(module, name)
        if isinstance(value, dict):
            for held in value.values():
                if isinstance(held, dict):
                    held["left-by-a-test"] = object()
            value["left-by-a-test"] = object()
        setattr(module, name, object())
    restore_process_state()

    for (module, name), (value, contents) in zip(places, before, strict=True):
        assert getattr(module, name) is value, f"{module.__name__}.{name}"
        assert value == contents, f"{module.__name__}.{name}"
    # Restoring runs before this test too, so one that only emptied them would pass.
    assert "anthropic" in list_inference_providers()
