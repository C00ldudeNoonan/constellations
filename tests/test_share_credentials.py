"""What counts as a credential in a share (issue #1087, ADR-0095).

That each side refuses each shape is in test_share.py and test_intake.py.
"""
from __future__ import annotations

import time

import pytest

from stel.sharing.credentials import CredentialError, find_credentials, screen_share
from stel.sharing.submission import MAX_TEXT_BYTES
from tests.support_credentials import SHAPES, Shape, every_shape

_ASSIGNMENT = SHAPES["assignment"].kind
_FAKE = "fake0value"
_HEX = "0123456789abcdef"


@every_shape
def test_each_shape_is_found_by_its_own_rule(shape: Shape) -> None:
    found = find_credentials("Title", f"One\nTwo {shape.written}\n")
    assert shape.kind in {finding.kind for finding in found}
    assert shape.value not in repr(found)


def test_a_finding_names_the_title_or_the_line() -> None:
    text = SHAPES["github"].value
    found = find_credentials(text, f"One\n\n{text}\n{text}\nFive\n{text}")
    assert [finding.line for finding in found] == [None, 3, 4, 6]


@pytest.mark.parametrize(
    "text",
    [
        "password: " + _FAKE,
        "**Password:** `" + _FAKE + "`",
        "| password | " + _FAKE + " |",
        "DB_PASSWORD=" + "correcthorse",
        '"password": "' + "correct-horse" + '"',
        'passphrase: "' + "correct horse battery" + '"',
        'password: str = "' + _FAKE + '"',
        "PGPASSWORD=" + _FAKE,
        "password = password = " + _FAKE,
        "Password: " + _FAKE + ", then rotate it",
        "password=${DB_PASSWORD:-" + _FAKE + "}",
        "client_secret: '" + "Fake0Value" + "'",
        "AccountKey=" + "Fake0Value" * 3 + "==",
        "api token: " + _HEX * 2,
        # Invisible inside the name, and a space that is not a space.
        "pass\u200bword:\u00a0" + _FAKE,
        # A newline as JSON writes it, so the name does not start a word.
        '"env": "A=1\\nTOKEN=' + "Fake0Value" + '"',
    ],
)
def test_ways_to_write_an_assignment(text: str) -> None:
    assert _ASSIGNMENT in {finding.kind for finding in find_credentials("", text)}


@pytest.mark.parametrize(
    "text",
    [
        # Ids and hashes.
        "commit " + _HEX * 2 + _HEX[:8],
        "context id " + _HEX * 2 + " and sha256 " + _HEX * 4,
        "550e8400-e29b-41d4-a716-446655440000",
        "The AWS secret moved in commit " + _HEX * 2 + _HEX[:8],
        # Placeholders.
        "password = <your password>",
        "password = ${DB_PASSWORD}",
        "password = $DB_PASSWORD",
        "password: '{{ env_var(\"DB_PASSWORD\") }}'",
        "password: ****",
        "password = [EMAIL_ADDRESS]",
        "api_key: your-api-key-1234",
        "sk-" + "ant-" + "x" * 30,
        "postgres" + "://user:password@localhost/db",
        "postgres" + "://user:<password>@localhost/db",
        "postgres" + "://user:${DB_PASSWORD}@localhost/db",
        # Prose.
        "The password rotates every 90 days, and the token is in the vault.",
        "Token: the smallest unit a model reads",
        "Password: 90-day rotation",
        "password: see 1Password",
        "password: required",
        "password: argon2id hashes",
        "| token | count |",
        "Use bearer authentication-and-authorization-headers",
        # Code that names a secret and does not hold it.
        "password = getpass.getpass()",
        "password = os.environ['DB_PASSWORD']",
        "api_key=settings.api_key",
        "password: str | None = None",
        "`password`: `DB_PASSWORD_2`",
        "max_tokens = 4096",
        "token = 0.75",
        "if token == 'fake0value':",
        "password_file: /run/secrets/db",
        "secret: projects/p-12345678/secrets/db",
        "token: claude-opus-5-6",
        "sk-" + "learn-gradient-boosting-regressor-notes",
    ],
)
def test_ordinary_text_is_not_a_credential(text: str) -> None:
    assert find_credentials(text, text) == ()


@pytest.mark.parametrize(
    "unit",
    ["a", "eyJ", "eyJaaaaaaaa.", "x://a:", "password=", "password|", "token=${{", "token=a.a"],
)
def test_a_hostile_file_does_not_take_quadratic_time(unit: str) -> None:
    """The group scans a stranger's text. Quadratic would be minutes at this size."""
    text = (unit * MAX_TEXT_BYTES)[:MAX_TEXT_BYTES]
    started = time.perf_counter()
    find_credentials("", text)
    assert time.perf_counter() - started < 30


@pytest.mark.parametrize("where", ["original", "redacted"])
def test_the_text_is_read_before_and_after_redaction(where: str) -> None:
    texts = {"original": ("T", "clean"), "redacted": ("T", "clean")}
    texts[where] = ("T", "\n".join([SHAPES["github"].value] * 12))
    with pytest.raises(CredentialError) as refused:
        screen_share(
            **texts, content_hash="a" * 32, not_a_credential=None, body_name="note",
            lines_before_body=2,
        )
    assert "line 3 of the note" in str(refused.value)
    assert "and 2 more" in str(refused.value)
