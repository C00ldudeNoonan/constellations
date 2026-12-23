"""Whether this process may open a browser for a person to sign in (ALE-992).

A warehouse authenticator that opens a browser (Snowflake `externalbrowser`)
blocks until someone completes it. Under `stel mcp serve` nobody is watching
that process, so the first warehouse call would hang until the client's own
timeout, which is the failure issue #365 fixed for gcloud. The serving code
both `stel mcp serve` and the FastMCP Gateway entrypoint go through
(`mcp_server/server.py`) records the refusal here once (ALE-1069); an adapter
asks before it builds a connection. A module of its own, importing nothing, so the CLI can set it
without loading an adapter.
"""
from __future__ import annotations

_refused = False


def refuse_interactive_auth() -> None:
    """Mark this process as one where nobody can complete a browser sign-in."""
    global _refused
    _refused = True


def allow_interactive_auth() -> None:
    """Undo `refuse_interactive_auth`; tests restore the process default."""
    global _refused
    _refused = False


def interactive_auth_refused() -> bool:
    return _refused
