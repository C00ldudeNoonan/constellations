"""The `sharing_policy/v1` document: what one side lets leave a personal store
(issue #1057, ADR-0083 and ADR-0087).

Two layers use the same file, `sharing.yml`: the person's, in their personal
project, and the org's, in the group's project. `stel.sharing.evaluate` decides
a share from both. Loading is where a policy is refused, and everything it
cannot enforce is refused rather than ignored, because an ignored `deny` is a
leak: unknown keys, matchers and actions this version does not implement, and
settings that would have no effect where they are written.

A policy can name people, projects and sessions, and an org policy is read on
other people's machines, so no error here repeats what the file says. Messages
give the file, the position and the names stel itself defines; an unknown key
is reported by position only.
"""
from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal, Self

import yaml
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    model_validator,
)

from ..hashing import canonical_fingerprint
from ..paths import is_link
from ..transcripts.contract import (
    REPOSITORY_IDENTITY_PATTERN,
    SESSION_ID_PATTERN,
    WORKFLOW_NAME_PATTERN,
)
from .loader import ConfigError, _validate_config_file
from .yaml_diagnostics import (
    YAML_LOAD_FAILURES,
    ConfigPath,
    DuplicateKeyError,
    YamlDocument,
    format_yaml_load_failure,
    parse_yaml_document,
)

SHARING_POLICY_FILENAME = "sharing.yml"
SHARING_POLICY_VERSION = "sharing_policy/v1"

# Frozen: `policy_version` is recorded beside what a policy allowed, so a
# changed domain orphans it. Pinned in tests/test_frozen_names.py.
_POLICY_VERSION_DOMAIN = "stel-sharing-policy"
_POLICY_VERSION_DIGEST_SIZE = 32

PolicyLayer = Literal["person", "org"]
ShareKind = Literal["session", "document"]
SessionContent = Literal["findings", "transcript"]
NoticeRecipient = Literal["person", "admin"]
PolicyProblem = Literal["missing", "invalid", "stale", "unreadable"]
MatchField = Literal["kind", "session", "repo", "workflow"]

DEFAULT_CONTENT: SessionContent = "findings"

_MAX_PROBLEMS_SHOWN = 20

# Why a matcher a reader may expect is refused by name (ADR-0107).
_REFUSED_MATCHERS = {
    "topic": "this version of stel does not implement matching on `topic`",
    "project": (
        "stel does not match on `project`: a landed transcript keeps only the first folder "
        "a session worked in, so a rule about another one would miss it. Use `repo`"
    ),
}

_REPOSITORY = re.compile(REPOSITORY_IDENTITY_PATTERN)
_WORKFLOW = re.compile(WORKFLOW_NAME_PATTERN)


def _in_canonical_order[T: str](values: tuple[T, ...]) -> tuple[T, ...]:
    """A field's values mean "any of these", so order and repeats say nothing."""
    return tuple(sorted(set(values)))


type _AnyOf[T: str] = Annotated[
    tuple[T, ...], Field(min_length=1), AfterValidator(_in_canonical_order)
]


def _repository_pattern(value: str) -> str:
    """`github.com/acme/platform`, or a beginning of one and a `*`.

    Everything that could never equal a recorded identity is refused, because a
    `deny` that matches nothing looks like one that works."""
    text = value.lower()
    host, _, path = text.partition("/")
    # Whatever the `*` stands for, one more letter has to make an identity.
    identity = f"{text[:-1]}x" if text.endswith("*") else text
    if (
        not value.isascii()
        or _REPOSITORY.fullmatch(identity) is None
        or text.endswith(".git")
        # `acme/platform` would be read as the host `acme`.
        or ("." not in host and "/" not in path)
    ):
        raise ValueError(
            "name a repository as `host/owner/name`, such as `github.com/acme/platform`: "
            "not a URL, a folder or a name without its host. It may end in `*`"
        )
    return text


def _workflow_pattern(value: str) -> str:
    text = value.lower()
    if not value.isascii() or (
        text != "*" and _WORKFLOW.fullmatch(text.removesuffix("*")) is None
    ):
        raise ValueError(
            "name a workflow as a transcript does, such as `release` or `acme:release`, "
            "without a leading `/`. It may end in `*`"
        )
    return text


RepositoryPattern = Annotated[str, AfterValidator(_repository_pattern)]
WorkflowPattern = Annotated[str, AfterValidator(_workflow_pattern)]
RuleId = Annotated[
    str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
]
SessionId = Annotated[str, StringConstraints(pattern=SESSION_ID_PATTERN)]
# Group names are the operator's own, compared exactly, so only what cannot be
# a deliberate name is refused: blank, or with space or control characters at
# either end.
AccessGroup = Annotated[str, StringConstraints(pattern=r"^[^\s\p{C}](?:[^\p{C}]*[^\s\p{C}])?$")]
EntityType = Annotated[str, StringConstraints(pattern=r"^[A-Z][A-Z0-9_]*$")]


class _PolicyModel(BaseModel):
    # `hide_input_in_errors`: a ValidationError that escapes the formatter
    # below still must not print the policy.
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    @model_validator(mode="before")
    @classmethod
    def _no_empty_settings(cls, data: Any) -> Any:
        # `match:` or `session:` with nothing after it is YAML null. Read as
        # "not set", an `allow` for one session becomes one for every session.
        if isinstance(data, dict):
            empty = [name for name in cls.model_fields if name in data and data[name] is None]
            if empty:
                raise ValueError(
                    f"{_quoted(empty)} has no value; give it one or remove the key"
                )
        return data


class RuleMatch(_PolicyModel):
    """What a rule applies to. Fields combine with AND, a field's values with OR."""

    session: _AnyOf[SessionId] | None = None
    kind: _AnyOf[ShareKind] | None = None
    # A trailing `*` stands for any ending, `/` included. Lowercase: an identity
    # is recorded that way, and a workflow's case is not compared.
    repo: _AnyOf[RepositoryPattern] | None = None
    workflow: _AnyOf[WorkflowPattern] | None = None

    @model_validator(mode="before")
    @classmethod
    def _only_implemented_matchers(cls, data: Any) -> Any:
        if isinstance(data, dict):
            reasons = [reason for name, reason in _REFUSED_MATCHERS.items() if name in data]
            if reasons:
                raise ValueError(
                    f"{'; '.join(reasons)}. The policy is refused rather than read without "
                    "the rule"
                )
        return data

    @model_validator(mode="after")
    def _names_something(self) -> Self:
        if all(getattr(self, name) is None for name in type(self).model_fields):
            raise ValueError(
                "`match` names nothing; name a `session`, `kind`, `repo` or `workflow`, or "
                "remove `match` for a rule that applies to everything"
            )
        return self


class SharingRule(_PolicyModel):
    id: RuleId
    direction: Literal["out"]
    match: RuleMatch | None = None
    action: Literal["allow", "hold", "deny"]
    content: SessionContent | None = None
    access_groups: _AnyOf[AccessGroup] | None = None
    redact: _AnyOf[EntityType] | None = None
    notify: _AnyOf[NoticeRecipient] | None = None

    @model_validator(mode="before")
    @classmethod
    def _only_implemented_rules(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        if data.get("action") == "require":
            raise ValueError(
                "this version of stel does not implement the action `require`: it holds only "
                "for a session whose person was shown the rule first, and nothing records that"
            )
        if data.get("direction") == "in":
            raise ValueError(
                "this version of stel does not implement `direction: in`; it refuses "
                "the policy rather than ignore the rule. In an org policy it never "
                "applies: grants decide what a person's sessions can read"
            )
        return data

    @model_validator(mode="after")
    def _settings_have_an_effect(self) -> Self:
        if self.action != "allow":
            inert = [
                name for name in ("content", "access_groups") if getattr(self, name) is not None
            ]
            if inert:
                raise ValueError(
                    f"{_quoted(inert)} limits what an `allow` permits and has no effect on "
                    "a `deny` or `hold`, which covers all content and every audience"
                )
        elif self.content is not None and "session" not in self.kinds:
            raise ValueError(
                "`content` chooses between a session's findings and its transcript, and "
                "this rule covers documents only"
            )
        return self

    @property
    def kinds(self) -> tuple[ShareKind, ...]:
        """The kinds this rule covers. A document needs an `allow` that says so
        (ADR-0087), so a policy written for sessions never permits one; a `deny`
        or `hold` that names no kind covers both."""
        if self.match is not None and self.match.kind is not None:
            return self.match.kind
        return ("session",) if self.action == "allow" else ("document", "session")

    @property
    def sessions(self) -> tuple[str, ...] | None:
        """The sessions this rule names, or None when it covers any."""
        return None if self.match is None else self.match.session

    @property
    def repositories(self) -> tuple[str, ...] | None:
        return None if self.match is None else self.match.repo

    @property
    def workflows(self) -> tuple[str, ...] | None:
        return None if self.match is None else self.match.workflow


class SharingPolicyDocument(_PolicyModel):
    version: Literal["sharing_policy/v1"]
    # Required, so an empty file or a policy whose rules were lost is an error.
    # `rules: []` says "no rules" and is valid.
    rules: tuple[SharingRule, ...]


@dataclass(frozen=True)
class SharingPolicy:
    """One layer's loaded policy. Only `parse_sharing_policy` builds one: the
    checks that depend on the layer happen there."""

    layer: PolicyLayer
    policy_version: str
    rules: tuple[SharingRule, ...]

    def policy_ref(self, rule: SharingRule) -> str:
        return f"{self.layer}:{rule.id}"

    def sessions_matched_on(self, field: Literal["repo", "workflow"]) -> bool:
        """Whether a rule that covers sessions needs this fact about one."""
        return any(
            rule.match is not None
            and getattr(rule.match, field) is not None
            and "session" in rule.kinds
            for rule in self.rules
        )


class SharingPolicyError(ConfigError):
    """A policy that cannot be used. `problem` is what to pass the evaluator,
    which shares nothing: `PolicyUnavailable(error.problem)`."""

    def __init__(self, message: str, problem: PolicyProblem) -> None:
        super().__init__(message)
        self.problem = problem


def load_sharing_policy(path: Path, *, layer: PolicyLayer) -> SharingPolicy:
    """Read one layer's policy from a regular, non-symlink file."""
    try:
        if not path.exists(follow_symlinks=False):
            raise SharingPolicyError(
                f"No sharing policy at {path}. Without one the {layer} side permits "
                "nothing, so nothing can be shared",
                "missing",
            )
        # `is_link` too: `_validate_config_file` does not know a Windows junction.
        if is_link(path):
            raise SharingPolicyError(
                f"Refusing to load sharing policy {path}: it is a link. Use a regular file",
                "unreadable",
            )
        _validate_config_file(path, allowed_root=path.parent, description="Sharing policy")
        text = path.read_text(encoding="utf-8")
    except SharingPolicyError:
        raise
    except ConfigError as error:
        raise SharingPolicyError(str(error), "unreadable") from None
    except UnicodeDecodeError as error:
        raise SharingPolicyError(format_yaml_load_failure(path, error), "invalid") from None
    except OSError as error:
        raise SharingPolicyError(
            f"Could not read sharing policy {path} ({type(error).__name__})", "unreadable"
        ) from None
    return parse_sharing_policy(text, layer=layer, origin=path)


def parse_sharing_policy(text: str, *, layer: PolicyLayer, origin: Path) -> SharingPolicy:
    """Validate a policy's text. `origin` is only named in errors."""
    document = _parse_yaml(text, origin)
    if not isinstance(document.data, dict):
        raise _invalid(origin, ["  the file must hold a mapping with `version` and `rules`"])

    def describe(location: ConfigPath, message: str, error_type: str) -> str:
        position = document.position_of(location, error_type)
        named = _named_location(location, error_type)
        return f"  {position.line}:{position.column} [{named}] {message}"

    return _validated(document.data, layer=layer, origin=origin, describe=describe)


def sharing_policy_document(policy: SharingPolicy) -> dict[str, Any]:
    """What a policy says, as JSON values, for sending to another machine.

    The content `policy_version` hashes, so `read_sharing_policy_document` on
    the other side arrives at the same version. Nothing of the file itself is
    in it: comments and layout stay where they were written."""
    return _canonical(
        SharingPolicyDocument(version=SHARING_POLICY_VERSION, rules=policy.rules)
    )


def read_sharing_policy_document(
    document: Mapping[str, Any], *, layer: PolicyLayer, origin: str
) -> SharingPolicy:
    """Validate a policy that arrived as data, as strictly as a file.

    `origin` is only named in errors, which say what is wrong and where, and
    repeat nothing the document says."""

    def describe(location: ConfigPath, message: str, error_type: str) -> str:
        return f"  [{_named_location(location, error_type)}] {message}"

    return _validated(document, layer=layer, origin=origin, describe=describe)


def _validated(
    data: Mapping[str, Any],
    *,
    layer: PolicyLayer,
    origin: Path | str,
    describe: Callable[[ConfigPath, str, str], str],
) -> SharingPolicy:
    if data.get("version") != SHARING_POLICY_VERSION:
        # Before anything else: under another version every other complaint
        # would be about a schema the file was not written for.
        raise _invalid(
            origin,
            [
                describe(
                    ("version",),
                    f"`version` must be {SHARING_POLICY_VERSION}, the only version this "
                    "stel reads",
                    "value_error",
                )
            ],
        )
    try:
        parsed = SharingPolicyDocument.model_validate(data)
    except ValidationError as error:
        problems = [
            describe(detail["loc"], detail["msg"], detail["type"])
            for detail in error.errors(
                include_url=False, include_context=False, include_input=False
            )
        ]
        raise _invalid(origin, problems) from None
    problems = [
        describe(location, message, "value_error")
        for location, message in _layer_problems(parsed.rules, layer)
    ]
    if problems:
        raise _invalid(origin, problems)
    return SharingPolicy(
        layer=layer, policy_version=_policy_version(parsed), rules=parsed.rules
    )


def _parse_yaml(text: str, origin: Path) -> YamlDocument:
    try:
        # An org policy arrives from elsewhere, and nested aliases or merge keys
        # expand without limit while PyYAML builds them (issue #1022). They also
        # hide what a rule says from the person reviewing it.
        if any(isinstance(event, yaml.AliasEvent) for event in yaml.parse(text)):
            raise _invalid(origin, ["  YAML aliases (`*name`) are not allowed in a policy"])
        return parse_yaml_document(text)
    except yaml.YAMLError as error:
        # Never PyYAML's own text, nor the duplicated key: both quote the file.
        problem = (
            "a key appears twice in one mapping"
            if isinstance(error, DuplicateKeyError)
            else "not valid YAML"
        )
        mark = getattr(error, "problem_mark", None)
        where = "" if mark is None else f"{mark.line + 1}:{mark.column + 1} "
        raise _invalid(origin, [f"  {where}{problem}"]) from None
    except YAML_LOAD_FAILURES as error:
        raise SharingPolicyError(format_yaml_load_failure(origin, error), "invalid") from None


def _layer_problems(
    rules: tuple[SharingRule, ...], layer: PolicyLayer
) -> list[tuple[ConfigPath, str]]:
    """What is wrong with rules that are each valid alone."""
    problems: list[tuple[ConfigPath, str]] = []
    seen: set[str] = set()
    for index, rule in enumerate(rules):
        if rule.id in seen:
            problems.append(
                (("rules", index, "id"), "another rule has this `id`; it must name one rule")
            )
        seen.add(rule.id)
        if layer == "person" and rule.access_groups is not None:
            problems.append(
                (
                    ("rules", index, "access_groups"),
                    "`access_groups` belongs to the org's policy; in a personal one it "
                    "would limit nothing",
                )
            )
        if layer == "org" and rule.action == "allow" and rule.access_groups is None:
            problems.append(
                (
                    ("rules", index),
                    "an org `allow` must list `access_groups`, the widest audience it permits",
                )
            )
    return problems


def _policy_version(document: SharingPolicyDocument) -> str:
    """Hash what the policy says, not how the file is written.

    From the validated values, so layout, comments, key order and line endings
    cannot reach it."""
    return canonical_fingerprint(
        _canonical(document),
        domain=_POLICY_VERSION_DOMAIN,
        digest_size=_POLICY_VERSION_DIGEST_SIZE,
    )


def _canonical(document: SharingPolicyDocument) -> dict[str, Any]:
    """JSON values. Rules have no order, so they are sorted by id."""
    content = document.model_dump(mode="json", exclude_none=True)
    content["rules"].sort(key=lambda rule: rule["id"])
    return content


def _invalid(origin: Path | str, problems: list[str]) -> SharingPolicyError:
    # A policy from another machine can be wrong in more places than are worth
    # printing.
    shown = problems[:_MAX_PROBLEMS_SHOWN]
    if len(problems) > len(shown):
        shown.append(f"  and {len(problems) - len(shown)} more")
    return SharingPolicyError(
        "\n".join([f"Invalid sharing policy {origin}:", *shown]), "invalid"
    )


def _named_location(location: ConfigPath, error_type: str) -> str:
    # An unknown key is the file's text, not a name stel defines.
    named = location[:-1] if error_type in ("extra_forbidden", "invalid_key") else location
    return ".".join(str(part) for part in named) or "top level"


def _quoted(names: list[str]) -> str:
    return ", ".join(f"`{name}`" for name in names)
