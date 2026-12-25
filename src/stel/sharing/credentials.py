"""Whether a share holds a credential, on both sides (issue #1087, ADR-0095).

A credential is refused and never redacted: a key someone pasted into a note
has to be replaced, and a quiet `[REDACTED]` would hide that. Both `stel share`
and `stel intake` decide through `screen_share`, so they cannot drift.

It matches shapes and misses things. No finding, message or exception here
holds the matched text.
"""
from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass

_MAX_SHOWN = 10

# Every repeat over text that one failed match can hand to the next is bounded.
# The group scans a stranger's file, so no input may take quadratic time.
_GAP = r"[^\S\n]{0,20}"


@dataclass(frozen=True)
class CredentialFinding:
    kind: str
    # Counted from 1 in the body that is shared. None means the title.
    line: int | None


class CredentialError(Exception):
    """The text may hold a credential. The message names kinds and lines only."""


def screen_share(
    *,
    original: tuple[str, str],
    redacted: tuple[str, str],
    content_hash: str,
    not_a_credential: str | None,
    body_name: str,
    lines_before_body: int,
) -> tuple[CredentialFinding, ...]:
    """Refuse a share that may hold a credential, unless this exact one was cleared.

    `original` and `redacted` are each a title and a body. Both are read:
    redaction can take a bite out of a secret and leave the rest unrecognizable.
    Returns the findings that `not_a_credential` cleared, which the caller must
    show.
    """
    findings = tuple(dict.fromkeys((*find_credentials(*original), *find_credentials(*redacted))))
    if not findings or not_a_credential == content_hash:
        return findings
    found = "\n".join(
        f"  {line}"
        for line in describe(findings, body_name=body_name, lines_before_body=lines_before_body)
    )
    stale = (
        ""
        if not_a_credential is None
        else "\n--not-a-credential names other content than this, so it does not apply."
    )
    raise CredentialError(
        f"it looks like it holds a credential:\n{found}\n"
        "The text is not shown here. If it is a real one, replace it where it was issued, then "
        f"take it out of the text.{stale}\n"
        "If it is not a credential, run the same command again with:\n"
        f"  --not-a-credential {content_hash}"
    )


def describe(
    findings: Sequence[CredentialFinding], *, body_name: str, lines_before_body: int
) -> list[str]:
    shown = [
        f"{found.kind}, "
        + (
            "in the title"
            if found.line is None
            else f"line {found.line + lines_before_body} of the {body_name}"
        )
        for found in findings[:_MAX_SHOWN]
    ]
    if len(findings) > _MAX_SHOWN:
        shown.append(f"and {len(findings) - _MAX_SHOWN} more")
    return shown


def find_credentials(title: str, body: str) -> tuple[CredentialFinding, ...]:
    in_title = (CredentialFinding(kind, None) for kind, _ in _scan(title))
    in_body = (CredentialFinding(kind, line) for kind, line in _scan(body))
    return tuple(dict.fromkeys((*in_title, *in_body)))


def _scan(text: str) -> list[tuple[str, int]]:
    # An invisible character would split a key, and so would the `\n` that JSON
    # writes for a newline. Neither change moves a line.
    text = "".join(char for char in text if unicodedata.category(char) != "Cf")
    text = re.sub(r"\\[nrt]", "  ", text)
    found: list[tuple[str, int]] = []
    for kind, pattern, is_secret in _SHAPES:
        line, counted_to = 1, 0
        for match in pattern.finditer(text):
            if not is_secret(match):
                continue
            line += text.count("\n", counted_to, match.start())
            counted_to = match.start()
            found.append((kind, line))
    return sorted(set(found), key=lambda item: (item[1], item[0]))


def _filled_in(match: re.Match[str]) -> bool:
    """Not `sk-ant-xxxxxxxx`, as documentation writes one."""
    return re.search(r"[xX]{8}", match[0]) is None


def _always(match: re.Match[str]) -> bool:
    return True


def _unbroken(match: re.Match[str]) -> bool:
    """Not a slug that starts the same way, such as `sk-learn-gradient-boosting`."""
    return _filled_in(match) and re.search(r"[A-Za-z0-9]{16}", match[0]) is not None


def _aws_secret(match: re.Match[str]) -> bool:
    """Forty characters with no prefix of their own, so only near a word for one."""
    value = match[0]
    mixed = all(re.search(kind, value) for kind in ("[a-z]", "[A-Z]", "[0-9]"))
    before = match.string[max(0, match.start() - 200) : match.start()]
    return mixed and re.search(r"(?i)aws|secret", before) is not None


def _bearer(match: re.Match[str]) -> bool:
    return _filled_in(match) and any(char.isdigit() for char in match["secret"])


def _url_password(match: re.Match[str]) -> bool:
    return not _is_placeholder(match["secret"])


def _private_key_field(match: re.Match[str]) -> bool:
    return not _is_placeholder(match["secret"])


# --- `password = ...` ---------------------------------------------------------

_SECRET_NAME = (
    r"pass(?:word|wd|phrase|code)|pwd|secret|token|credential"
    r"|(?:api|access|secret|private|signing|encryption|auth|account)[ _.\-]?key(?:_base)?"
)
_ASSIGNMENT = re.compile(
    rf"(?P<name>{_SECRET_NAME})\d{{0,2}}"
    # What closes the name: a quote, Markdown emphasis or an index.
    rf"[\\\"'`*_\])]{{0,4}}{_GAP}"
    # `name: type =` first, or the type would be read as the value.
    rf"(?P<sep>:{_GAP}[a-z_][\w.\[\]| ]{{0,40}}?=(?![=~])|:=|=>|=(?![=~])|:(?!:)|\|)"
    rf"\*{{0,2}}{_GAP}"
    # Looked at and not consumed, so that a value can be the next name.
    r"(?=(?P<placeholder><[^<>\n]{1,100}>|\$\{\{?[^{}:\n]{0,100}\}|\{\{[^{}\n]{0,100}\}\})"
    r"|[bfru]{0,2}\\{0,3}(?P<quote>[\"'`])(?P<quoted>(?:(?!(?P=quote))[^\n]){1,200})(?P=quote)"
    r"|(?P<bare>\S{1,200})(?P<rest>[^\n]{0,80}))",
    re.IGNORECASE,
)
_CLOSERS = "\\\"'`\u201c\u201d\u2018\u2019,;.)*|"
# Said about a password, not one. Compared in lower case.
_NOT_VALUES = frozenset(
    "required optional none null true false string unset unknown empty missing disabled enabled "
    "undefined hidden masked encrypted expired invalid incorrect default input value prompt "
    "argon2 argon2id bcrypt scrypt sha256 sha512 base64 oauth2 1password".split()
)
_PLACEHOLDER_WORDS = frozenset(
    "your example changeme placeholder redacted".split()
)
_PLACEHOLDERS = frozenset(
    "password passwd pass pwd pw secret token key change-me change_me todo tbd".split()
)
_WORDS = re.compile(r"[^\W\d_]+(?:[-_./'\u2019][^\W\d_]+)*")
_URL_OR_PATH = re.compile(
    r"[a-z][a-z0-9+.\-]{0,30}://|projects/|(?:~|\.{1,2})?/[\w.\-]+/|[a-z]:\\", re.IGNORECASE
)
# A variable, an attribute, a call or an index, when it is not in quotes.
_REFERENCE = re.compile(
    r"[A-Za-z_][\w.]*[\[(].*|[A-Za-z_]+(?:\.[A-Za-z_]+)+|\$[A-Za-z_]+|\$[A-Z_][A-Z0-9_]*"
)
# `90-day`, and `ADR-0083`.
_COUNT_OR_ISSUE = re.compile(r"\d+-[a-z]+|[A-Z]+-\d+")


def _assigned(match: re.Match[str]) -> bool:
    if match["placeholder"]:
        return False
    quoted = match["quoted"] is not None
    value = match["quoted"] if quoted else match["bare"].strip(_CLOSERS)
    password = match["name"].lower().startswith(("pass", "pwd"))
    equals = match["sep"].endswith(("=", "=>"))
    if len(value) < 4 or _is_placeholder(value) or value.lower() in _NOT_VALUES:
        return False
    if _URL_OR_PATH.match(value) or _COUNT_OR_ISSUE.fullmatch(value):
        return False
    if not quoted and _REFERENCE.fullmatch(value):
        return False
    # `DB_PASSWORD`, in quotes or not, names where the value is kept.
    if "_" in value and re.search(rf"(?i)(?:{_SECRET_NAME})\d{{0,2}}(?:_\d+)?$", value):
        return False
    if re.search(r"\s", value):
        return equals or match["name"].lower() == "passphrase"
    if _WORDS.fullmatch(value):
        return _secret_words(value, match, password=password, quoted=quoted, equals=equals)
    if not password:
        return any(_random_looking(part) for part in re.split(r"[-_./+]", value))
    if value.isdigit():
        return len(value) >= 6
    if not any(char.isalnum() for char in value) or re.fullmatch(r"[\d.,:%/\-]+", value):
        return False
    if equals or quoted:
        return True
    return len(value) >= 6 and (_alone(match) or _letters_and_digits(value))


def _secret_words(
    value: str, match: re.Match[str], *, password: bool, quoted: bool, equals: bool
) -> bool:
    """A value of letters only. Mostly an ordinary word, so only a clear one counts."""
    parts = re.split(r"[-_./'\u2019]", value)
    if max(len(part) for part in parts) >= 24:
        return True
    if not password or any(part.lower() in _PLACEHOLDERS for part in parts):
        return False
    if quoted:
        return len(value) >= 6
    variable = "_" in value or re.search(r"[a-z][A-Z]", value) is not None
    return equals and len(value) >= 8 and not variable and _alone(match)


def _alone(match: re.Match[str]) -> bool:
    return re.match(r"[\s\"'`*,;)]*(?:$|#|//|\|)", match["rest"]) is not None


def _letters_and_digits(value: str) -> bool:
    return any(char.isalpha() for char in value) and any(char.isdigit() for char in value)


def _random_looking(part: str) -> bool:
    return len(part) >= 8 and _letters_and_digits(part)


def _is_placeholder(value: str) -> bool:
    if value.lower() in _PLACEHOLDERS or re.search(r"[xX]{8}", value):
        return True
    if re.fullmatch(
        r"[xX]{3,}|[*.\u2026]+|<.*>?|\$?\{.*\}|\$\(.*|\[[^\]]*\]?|%\w+%|%\(.*"
        r"|\$[A-Za-z_]+|\$[A-Z_][A-Z0-9_]*",
        value,
    ):
        # A shell default is a value: `${DB_PASSWORD:-hunter2}`.
        return re.match(r"\$\{\w+:-[^}]", value) is None
    return not _PLACEHOLDER_WORDS.isdisjoint(re.split(r"[-_.\s]", value.lower()))


_SHAPES: tuple[tuple[str, re.Pattern[str], Callable[[re.Match[str]], bool]], ...] = (
    ("Anthropic API key", re.compile(r"sk-ant-[A-Za-z0-9_\-]{20,}"), _filled_in),
    (
        "OpenAI-style API key",
        re.compile(
            r"(?<![A-Za-z0-9])sk-(?!ant-)(?:[A-Za-z0-9]{32,}|[a-z]{2,12}-[A-Za-z0-9_\-]{20,})"
        ),
        _unbroken,
    ),
    (
        "AWS access key id",
        re.compile(r"(?<![A-Za-z0-9])(?:AKIA|ASIA)[A-Z0-9]{16}(?![A-Za-z0-9])"),
        _filled_in,
    ),
    (
        "AWS secret access key",
        re.compile(r"(?<![A-Za-z0-9/+=_\-])[A-Za-z0-9/+]{40}(?![A-Za-z0-9/+=_\-])"),
        _aws_secret,
    ),
    (
        "GitHub token",
        re.compile(r"gh[pousr]_[A-Za-z0-9_]{36,}|github_pat_[A-Za-z0-9_]{22,}"),
        _filled_in,
    ),
    (
        "GitLab token",
        re.compile(r"(?<![A-Za-z0-9])glpat-[A-Za-z0-9_\-]{20,}"),
        _filled_in,
    ),
    (
        "Stripe key",
        re.compile(r"(?<![A-Za-z0-9])[sr]k_(?:live|test)_[A-Za-z0-9]{16,}"),
        _filled_in,
    ),
    ("npm token", re.compile(r"(?<![A-Za-z0-9])npm_[A-Za-z0-9]{36}"), _filled_in),
    ("PyPI token", re.compile(r"(?<![A-Za-z0-9])pypi-AgE[A-Za-z0-9_\-]{40,}"), _filled_in),
    ("Hugging Face token", re.compile(r"(?<![A-Za-z0-9])hf_[A-Za-z0-9]{30,}"), _filled_in),
    (
        "SendGrid API key",
        re.compile(r"(?<![A-Za-z0-9])SG\.[A-Za-z0-9_\-]{22}\.[A-Za-z0-9_\-]{43}"),
        _filled_in,
    ),
    ("Google API key", re.compile(r"AIza[A-Za-z0-9_\-]{35}"), _filled_in),
    ("Slack token", re.compile(r"xox[abeoprs]-[A-Za-z0-9\-]{10,}"), _filled_in),
    (
        "Slack webhook",
        re.compile(r"hooks\.slack\.com/(?:services|workflows|triggers)/[A-Za-z0-9/_\-]{20,}"),
        _filled_in,
    ),
    (
        "Discord webhook",
        re.compile(
            r"discord(?:app)?\.com/api(?:/v\d{1,3})?/webhooks/\d{1,30}/[A-Za-z0-9_\-]{20,}"
        ),
        _filled_in,
    ),
    (
        "private key",
        re.compile(r"-----BEGIN [A-Z0-9 ]{0,40}PRIVATE KEY(?: BLOCK)?-----"),
        _always,
    ),
    (
        "service-account key",
        re.compile(
            r"[\"']private_key\\{0,3}[\"']\s{0,20}:\s{0,20}\\{0,3}[\"']"
            r"(?P<secret>[^\"'\\]{1,100})"
        ),
        _private_key_field,
    ),
    (
        "JSON web token",
        re.compile(
            r"(?<![A-Za-z0-9])eyJ[A-Za-z0-9_\-]{8,1000}\.eyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}"
        ),
        _always,
    ),
    (
        "bearer token",
        re.compile(r"\bbearer[^\S\n]{1,20}(?P<secret>[A-Za-z0-9._~+/\-]{20,})", re.IGNORECASE),
        _bearer,
    ),
    (
        "password in a URL",
        re.compile(
            r"[a-z][a-z0-9+.\-]{0,30}://[^\s/:@]{0,200}:(?P<secret>[^\s/@]{1,500})@",
            re.IGNORECASE,
        ),
        _url_password,
    ),
    ("password, secret or token assignment", _ASSIGNMENT, _assigned),
)
