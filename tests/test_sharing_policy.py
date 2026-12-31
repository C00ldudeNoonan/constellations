"""The `sharing_policy/v1` loader (issue #1057, ADR-0083 and ADR-0087).

What it cannot enforce it must refuse, and a refusal must not repeat the file.
"""
from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import yaml

from stel.config import ConfigError
from stel.config.sharing import (
    SHARING_POLICY_FILENAME,
    PolicyLayer,
    SharingPolicy,
    SharingPolicyError,
    load_sharing_policy,
    parse_sharing_policy,
    read_sharing_policy_document,
    sharing_policy_document,
)

# Stands for anything private a policy could hold. No error may contain it.
SECRET = "falcon-acquisition"

ORG_POLICY = """\
version: sharing_policy/v1
rules:
  - id: platform
    direction: out
    match:
      session: [s-2, s-1]
      kind: [session]
    action: allow
    content: transcript
    access_groups: [platform, eng]
    redact: [PERSON]
    notify: [person, admin]
  - id: no-documents
    direction: out
    match:
      kind: [document]
    action: deny
"""


def _parse(text: str, layer: PolicyLayer = "org") -> SharingPolicy:
    return parse_sharing_policy(text, layer=layer, origin=Path("sharing.yml"))


def _policy(*rules: dict[str, Any]) -> str:
    return yaml.safe_dump({"version": "sharing_policy/v1", "rules": list(rules)})


def _rule(**settings: Any) -> dict[str, Any]:
    return {"id": "r1", "direction": "out", "action": "deny", **settings}


def _allow(**settings: Any) -> dict[str, Any]:
    return _rule(action="allow", access_groups=["eng"], **settings)


def _refused(text: str, layer: PolicyLayer = "org") -> str:
    with pytest.raises(SharingPolicyError) as caught:
        _parse(text, layer)
    assert caught.value.problem == "invalid"
    message = str(caught.value)
    assert SECRET not in message
    return message


def test_a_policy_loads_with_its_layer_and_refs(tmp_path: Path) -> None:
    path = tmp_path / SHARING_POLICY_FILENAME
    path.write_text(ORG_POLICY, encoding="utf-8")

    policy = load_sharing_policy(path, layer="org")

    assert [policy.policy_ref(rule) for rule in policy.rules] == [
        "org:platform",
        "org:no-documents",
    ]
    assert policy.rules[0].sessions == ("s-1", "s-2")
    assert policy.rules[0].access_groups == ("eng", "platform")


def test_no_rules_is_a_policy_but_a_missing_list_is_not() -> None:
    assert _parse("version: sharing_policy/v1\nrules: []\n").rules == ()
    assert "[rules]" in _refused("version: sharing_policy/v1\n")
    assert "`rules` has no value" in _refused("version: sharing_policy/v1\nrules:\n")
    assert "mapping" in _refused("")


# --- what is refused --------------------------------------------------------


@pytest.mark.parametrize("version", ["sharing_policy/v2", SECRET, 1, None])
def test_an_unknown_version_is_refused_first(version: object) -> None:
    message = _refused(yaml.safe_dump({"version": version, SECRET: 1}))
    assert "`version` must be sharing_policy/v1" in message
    assert len(message.splitlines()) == 2


def test_an_unimplemented_matcher_is_refused_by_name() -> None:
    message = _refused(_policy(_rule(match={"topic": [SECRET], "session": ["s-1"]})))
    assert "does not implement matching on `topic`" in message


@pytest.mark.parametrize("layer", ["person", "org"])
def test_require_is_refused_by_name(layer: PolicyLayer) -> None:
    message = _refused(_policy(_rule(action="require", match={"repo": [SECRET]})), layer)
    assert "does not implement the action `require`" in message


@pytest.mark.parametrize("layer", ["person", "org"])
def test_direction_in_is_refused_by_name(layer: PolicyLayer) -> None:
    """An ignored `in` rule would let through what its author meant to withhold."""
    message = _refused(_policy(_rule(direction="in")), layer)
    assert "does not implement `direction: in`" in message


@pytest.mark.parametrize(
    ("rule", "expected"),
    [
        (_rule(**{SECRET: "x"}), "[rules.0] Extra inputs are not permitted"),
        (_rule(match={SECRET: ["x"], "kind": ["session"]}), "[rules.0.match] Extra inputs"),
        ({**_rule(), 4111111111111111: "x"}, "[rules.0] Keys should be strings"),
        (_rule(id=f"{SECRET} spaced"), "[rules.0.id]"),
        (_rule(action=SECRET), "[rules.0.action]"),
        (_rule(direction=SECRET), "[rules.0.direction]"),
        ({"id": "r1", "action": "deny"}, "[rules.0.direction] Field required"),
        (_rule(match={"session": [f"{SECRET}/../x"]}), "[rules.0.match.session.0]"),
        (_rule(match={"session": SECRET}), "[rules.0.match.session]"),
        (_rule(match={"kind": ["findings"]}), "[rules.0.match.kind.0]"),
        (_rule(redact=[SECRET]), "[rules.0.redact.0]"),
        (_rule(notify=[SECRET]), "[rules.0.notify.0]"),
        (_rule(action="allow", access_groups=[" "]), "[rules.0.access_groups.0]"),
        (_rule(action="allow", access_groups=[]), "[rules.0.access_groups]"),
    ],
)
def test_a_bad_value_is_located_and_never_repeated(rule: dict[Any, Any], expected: str) -> None:
    message = _refused(_policy(rule))
    assert expected in message
    assert "4111111111111111" not in message


@pytest.mark.parametrize(
    "match",
    ["match:", "match: {}", "match: {session: }", "match: {session: []}", "match: {kind: }",
     "match: {repo: }", "match: {workflow: []}"],
)
def test_an_emptied_match_does_not_become_match_everything(match: str) -> None:
    """`session:` with its values deleted is YAML null. Read as "not set" it
    would turn an `allow` for one session into one for all of them."""
    _refused(
        "version: sharing_policy/v1\nrules:\n  - id: r1\n    direction: out\n"
        f"    action: allow\n    access_groups: [eng]\n    {match}\n"
    )


def test_a_setting_with_no_effect_is_refused() -> None:
    assert "`access_groups` belongs to the org's policy" in _refused(_policy(_allow()), "person")
    assert "must list `access_groups`" in _refused(_policy(_rule(action="allow")))
    for action in ("deny", "hold"):
        assert "`content`, `access_groups` limits what an `allow`" in _refused(
            _policy(_rule(action=action, content="transcript", access_groups=["eng"]))
        )
    assert "covers documents only" in _refused(
        _policy(_allow(match={"kind": ["document"]}, content="transcript"))
    )


def test_two_rules_cannot_share_an_id() -> None:
    assert "[rules.1.id] another rule has this `id`" in _refused(
        _policy(_rule(id=SECRET), _rule(id=SECRET))
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (f"version: [{SECRET}", "not valid YAML"),
        (f"version: !{SECRET} x", "not valid YAML"),
        (f"rules: *{SECRET}", "aliases"),
        (f"{SECRET}: 1\n{SECRET}: 2\n", "2:1 a key appears twice"),
        (f"version: !!int {SECRET}", "could not be constructed"),
        ("[" * 5000, "sharing.yml"),
    ],
)
def test_broken_yaml_is_refused_without_quoting_it(text: str, expected: str) -> None:
    assert expected in _refused(text)


def test_aliases_are_refused_before_they_expand() -> None:
    """Nested merge keys take PyYAML exponential time to build (issue #1022)."""
    levels = "\n".join(
        f"  a{n}: &a{n} {{<<: [*a{n - 1}, *a{n - 1}]}}" for n in range(1, 40)
    )
    assert "aliases" in _refused(f"x:\n  a0: &a0 {{k: v}}\n{levels}\n")


# --- the file ----------------------------------------------------------------


def _problem_of(path: Path) -> str:
    with pytest.raises(SharingPolicyError) as caught:
        load_sharing_policy(path, layer="person")
    assert SECRET not in str(caught.value)
    # Every command already reports a ConfigError and exits 2.
    assert isinstance(caught.value, ConfigError)
    return caught.value.problem


def test_a_missing_file_and_a_directory_are_told_apart(tmp_path: Path) -> None:
    assert _problem_of(tmp_path / SHARING_POLICY_FILENAME) == "missing"
    (tmp_path / SHARING_POLICY_FILENAME).mkdir()
    assert _problem_of(tmp_path / SHARING_POLICY_FILENAME) == "unreadable"


def test_an_undecodable_file_is_invalid(tmp_path: Path) -> None:
    path = tmp_path / SHARING_POLICY_FILENAME
    path.write_bytes(SECRET.encode() + b"\xff")
    assert _problem_of(path) == "invalid"


def test_a_read_failure_is_unreadable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / SHARING_POLICY_FILENAME
    path.write_text(ORG_POLICY, encoding="utf-8")

    def refuse(self: Path, **_: object) -> str:
        raise PermissionError(13, SECRET)

    monkeypatch.setattr(Path, "read_text", refuse)
    assert _problem_of(path) == "unreadable"


@pytest.mark.parametrize("target_exists", [True, False])
def test_a_symlink_is_refused(tmp_path: Path, target_exists: bool) -> None:
    target = tmp_path / "elsewhere.yml"
    if target_exists:
        target.write_text(ORG_POLICY, encoding="utf-8")
    link = tmp_path / SHARING_POLICY_FILENAME
    try:
        link.symlink_to(target)
    except (NotImplementedError, OSError):
        pytest.skip("symlinks are unavailable on this platform")
    assert _problem_of(link) == "unreadable"


def test_a_link_is_refused_where_symlinks_cannot_be_made(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same guard on a machine that cannot create a symlink (Windows
    without the privilege), where the test above skips."""
    path = tmp_path / SHARING_POLICY_FILENAME
    path.write_text(ORG_POLICY, encoding="utf-8")
    monkeypatch.setattr("stel.config.sharing.is_link", lambda candidate: candidate == path)
    assert _problem_of(path) == "unreadable"


def test_a_junction_is_refused(
    tmp_path: Path, make_junction: Callable[[Path, Path], None]
) -> None:
    target = tmp_path / "elsewhere"
    target.mkdir()
    make_junction(tmp_path / SHARING_POLICY_FILENAME, target)
    assert _problem_of(tmp_path / SHARING_POLICY_FILENAME) == "unreadable"


# --- policy_version ----------------------------------------------------------

REFORMATTED = """\
# The same policy, written differently.
rules:
- action: deny
  match: {kind: [document]}
  direction: "out"
  id: no-documents
- {id: platform, notify: [admin, person], redact: [PERSON], content: transcript,
   access_groups: [eng, platform], action: allow, direction: out,
   match: {kind: [session], session: [s-1, s-2]}}
version: 'sharing_policy/v1'
"""


def test_policy_version_ignores_how_the_file_is_written(tmp_path: Path) -> None:
    expected = _parse(ORG_POLICY).policy_version
    # Pinned: it is recorded beside every share the policy allowed.
    assert expected == (
        "2bbff6cc5d767b010732f11e0b8a28dcd199f2aa30c7d4e0eba342847bb61cff"
    )
    assert _parse(REFORMATTED).policy_version == expected

    path = tmp_path / SHARING_POLICY_FILENAME
    for text in (ORG_POLICY, ORG_POLICY.replace("\n", "\r\n"), "\ufeff" + ORG_POLICY):
        assert _parse(text).policy_version == expected
        path.write_bytes(text.encode("utf-8"))
        assert load_sharing_policy(path, layer="org").policy_version == expected


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("s-2", "s-3"),
        ("kind: [document]", "kind: [session]"),
        ("action: deny", "action: hold"),
        ("content: transcript", "content: findings"),
        ("[platform, eng]", "[platform]"),
        ("[PERSON]", "[PERSON, US_SSN]"),
        ("[person, admin]", "[person]"),
        ("id: platform", "id: platforms"),
    ],
)
def test_policy_version_changes_with_what_the_policy_says(old: str, new: str) -> None:
    changed = ORG_POLICY.replace(old, new)
    assert changed != ORG_POLICY
    assert _parse(changed).policy_version != _parse(ORG_POLICY).policy_version


def test_the_documented_policy_loads_and_does_what_the_reference_says() -> None:
    reference = Path(__file__).parents[1] / "docs" / "reference.md"
    section = reference.read_text(encoding="utf-8").split("\n## Sharing policy\n")[1]
    policy = _parse(section.split("```yaml\n")[1].split("```")[0])

    assert [(rule.id, rule.action, rule.kinds) for rule in policy.rules] == [
        ("platform-sessions", "allow", ("session",)),
        ("platform-notes", "allow", ("document",)),
        ("incident-review", "deny", ("session",)),
        ("release-review", "hold", ("session",)),
    ]
    assert policy.rules[3].repositories == ("github.com/acme/platform",)
    assert policy.rules[3].workflows == ("release", "release-*")


def test_a_policy_sent_as_data_is_the_same_policy() -> None:
    """The group's server sends the document and the version (issue #1070). The
    receiver hashes what it read, so the two have to agree through JSON."""
    policy = _parse(ORG_POLICY)
    sent = json.loads(json.dumps(sharing_policy_document(policy)))
    assert read_sharing_policy_document(sent, layer="org", origin="from a server") == replace(
        policy, rules=tuple(sorted(policy.rules, key=lambda rule: rule.id))
    )


def test_a_policy_sent_as_data_is_validated_like_a_file_and_never_quoted() -> None:
    secret = "distinctive-policy-text"
    rule = {"id": "a", "direction": "out", "action": "deny"}
    for rules, reason in (
        ([{**rule, secret: 1}], "[rules.0]"),
        ([{**rule, "match": {"topic": [secret]}}], "does not implement matching on `topic`"),
        ([{**rule, "match": {"repo": [secret]}}], "[rules.0.match.repo.0]"),
        ([{**rule, "match": {"workflow": [f"/{secret}"]}}], "[rules.0.match.workflow.0]"),
        ([{**rule, "match": {"kind": [secret]}}], "[rules.0.match.kind.0]"),
        ([{**rule, "action": "allow"}], "must list `access_groups`"),
        ([rule, rule], "another rule has this `id`"),
        ([{**rule, "id": f"{secret} {n}"} for n in range(500)], "and 480 more"),
    ):
        with pytest.raises(SharingPolicyError) as raised:
            read_sharing_policy_document(
                {"version": "sharing_policy/v1", "rules": rules}, layer="org", origin="from x"
            )
        assert reason in str(raised.value)
        assert secret not in str(raised.value)
        assert raised.value.problem == "invalid"
