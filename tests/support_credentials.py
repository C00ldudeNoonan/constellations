"""Fake credentials for the tests of both sides of a share (issue #1087).

Every value is joined from parts when the tests run, so that no secret scanner
reads one out of this file. None of them was ever issued.
"""
from __future__ import annotations

import traceback
from dataclasses import dataclass

import pytest
from click.testing import Result


def _fake(length: int) -> str:
    """Obviously not random, with what a real one has: both cases and digits."""
    return ("Fake0Value" * 20)[:length]


@dataclass(frozen=True)
class Shape:
    kind: str
    # What must never be printed.
    value: str
    # How a note would hold it. `{}` is the value.
    text: str = "{}"

    @property
    def written(self) -> str:
        return self.text.replace("{}", self.value)


def everything_printed(result: Result) -> str:
    """The output, and the traceback of whatever ended the command."""
    if result.exc_info is None:
        return result.output + result.stderr
    raised = "".join(traceback.format_exception(*result.exc_info))
    return result.output + result.stderr + raised


# The baseline takes `word@db.example.com` for an email address and leaves the
# first half, which has no shape any more.
HALF_REDACTED = "Fake0("
HALF_REDACTED_URL = "postgres" + f"://app:{HALF_REDACTED}word@db.example.com/orders"

_URL = "://"
_KEY_LINE = "-----{} PRIVATE KEY-----"

SHAPES = {
    "anthropic": Shape("Anthropic API key", "sk-" + "ant-api03-" + _fake(40)),
    "openai": Shape("OpenAI-style API key", "sk-" + _fake(40)),
    "openai-project": Shape("OpenAI-style API key", "sk-" + "proj-" + _fake(40)),
    "aws-id": Shape("AWS access key id", "AK" + "IA" + "FAKE0VALUE" + "FAKE00"),
    "aws-secret": Shape("AWS secret access key", _fake(40), "The AWS secret is\n{}"),
    "github": Shape("GitHub token", "gh" + "p_" + _fake(36)),
    "github-fine-grained": Shape("GitHub token", "github" + "_pat_" + _fake(40)),
    "gitlab": Shape("GitLab token", "gl" + "pat-" + _fake(20)),
    "stripe": Shape("Stripe key", "sk" + "_live_" + _fake(24)),
    "npm": Shape("npm token", "np" + "m_" + _fake(36)),
    "pypi": Shape("PyPI token", "py" + "pi-AgE" + _fake(60)),
    "hugging-face": Shape("Hugging Face token", "h" + "f_" + _fake(34)),
    "sendgrid": Shape("SendGrid API key", ".".join(("S" + "G", _fake(22), _fake(43)))),
    "google": Shape("Google API key", "AI" + "za" + _fake(35)),
    "slack-token": Shape("Slack token", "xo" + "xb-" + _fake(30)),
    "slack-webhook": Shape(
        "Slack webhook",
        "T0FAKE/B0FAKE/" + _fake(24),
        "https" + _URL + "hooks.slack" + ".com/services/{}",
    ),
    "discord-webhook": Shape(
        "Discord webhook", _fake(60), "https" + _URL + "discord" + ".com/api/webhooks/123456/{}"
    ),
    "private-key": Shape(
        "private key", _fake(64), f"{_KEY_LINE.format('BEGIN')}\n{{}}\n{_KEY_LINE.format('END')}"
    ),
    "service-account": Shape(
        "service-account key",
        _fake(64),
        '{"type": "service_account", "private_key": "{}"}',
    ),
    "jwt": Shape(
        "JSON web token",
        ".".join(("ey" + "J" + _fake(20), "ey" + "J" + _fake(40), _fake(43))),
    ),
    "bearer": Shape("bearer token", _fake(32), "Authorization: Bearer {}"),
    "url-password": Shape(
        "password in a URL", "Fake0-value", "postgres" + _URL + "app:{}@db.example.com/orders"
    ),
    "assignment": Shape(
        "password, secret or token assignment", "fake0value", "password" + " = {}"
    ),
}

every_shape = pytest.mark.parametrize("shape", SHAPES.values(), ids=SHAPES.keys())
