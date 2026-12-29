"""What is kept between runs, in Prefect variables.

Prefect has no "latest materialization" to ask for, so the two versions a build
is compared with are kept here: the `data_version` each model was last reported
with, and the inputs each downstream was last refreshed from. One variable
holds one of them: a variable holds 5,000 characters, which a project's whole
list could outgrow, and two targets never write to the same one.

Each is written after the thing it records has succeeded. A run that dies
between the two reports or refreshes once more, and never once too few.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Literal

from prefect.variables import Variable

Kind = Literal["reported", "delivered"]
_READABLE_CHARACTERS = 120


def variable_name(kind: Kind, scope: str, name: str) -> str:
    """Prefect allows lowercase letters, digits, `-` and `_`. The readable part
    can therefore be the same for two names, and the digest cannot."""
    digest = hashlib.sha256(json.dumps([scope, name]).encode("utf-8")).hexdigest()[:12]
    readable = re.sub(r"[^a-z0-9]+", "_", f"{scope}_{name}".lower())[:_READABLE_CHARACTERS]
    return f"stel_{kind}_{readable}_{digest}"


def recall(kind: Kind, scope: str, name: str) -> str | None:
    value = Variable.get(variable_name(kind, scope, name))
    version = value.get("version") if isinstance(value, dict) else None
    # Anything else was put there by hand: nothing is known, so report again.
    return version if isinstance(version, str) else None


def remember(kind: Kind, scope: str, name: str, version: str) -> None:
    Variable.set(
        variable_name(kind, scope, name),
        {"project": scope, "name": name, "version": version},
        tags=["stel"],
        overwrite=True,
    )
