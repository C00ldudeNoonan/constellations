"""Connect the SDK's in-process `Client` to stel's FastMCP server (ALE-960).

`mcp.Client` connects in-process to the SDK's own server classes, and a
`fastmcp.FastMCP` is not one: it wraps one. The wrapped low-level server is
what FastMCP's own in-memory transport connects to, so the tests connect to it
the same way, through FastMCP's request handling and middleware, rather than
switching to FastMCP's client, whose results are shaped differently from the
SDK types these tests assert on.
"""

from typing import Any


def in_process(app: Any) -> Any:
    """The server object `mcp.Client(...)` connects to for `app`."""
    return app._mcp_server
