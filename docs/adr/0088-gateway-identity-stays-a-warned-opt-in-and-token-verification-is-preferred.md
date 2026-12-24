# ADR-0088: the FastMCP Gateway's identity header stays an explicit, warned opt-in, and token verification is the recommended source

- **Status:** accepted
- **Date:** 2026-12-24
- **Prompted by:** #1074 (ALE-1064, theme ALE-1058), audit finding GW-11

## Context

Behind the FastMCP Gateway, stel can take the caller from `horizon-user-email`,
the header the gateway sets once its own Authentication has admitted someone
(`STEL_MCP_TRUST_GATEWAY_IDENTITY=true`). stel cannot tell who wrote that
header. With the gateway's Authentication off, or on any route that reaches the
server without passing the gateway, a caller can name any subject and read what
that subject was granted. Email addresses are easy to guess, so grants limit
what a forged subject reads and do not stop the forgery.

The 2026-12 audit could not settle this from code, because it depends on what
the gateway does. ALE-1182 then checked a live deploy.

## Decision

Keep the mode. It is off unless the operator sets the variable, it refuses to
start without `STEL_MCP_GRANTS_RELATION`, and it cannot be combined with token
verification. The server logs a warning each time it is built in this mode,
naming the condition it depends on: the gateway's Authentication is on.
`docs/mcp.md` recommends stel's own token verification first and states the
condition beside the mode.

## Alternatives considered

### Remove the mode and require token verification

The strongest option: stel would verify every caller itself. It lost because
token verification needs an authorization server that issues tokens for this
deployment, and the gateway's own sign-in is the reason to use the gateway for
someone who does not run one. The owner chose to allow the gateway's identity
when the entrypoint was built (ALE-960).

### Also require something only the gateway can supply

A shared secret header, or an assertion signed by the gateway, would turn the
header into something stel verifies. The gateway's published deployment page
describes neither a signed assertion nor a way to add a header to what it
forwards. A secret that clients send instead proves only that the client has
the secret, not that the gateway set the identity. If the gateway publishes
either one, take it, and revisit this ADR.

### Detect that the gateway's Authentication is off, and refuse

Nothing stel receives says so. The gateway also probes a server with no
identity while Authentication is on, so a request without the header is not a
sign that it is off.

## Consequences

- The boundary is a setting in the gateway's console that stel cannot see.
  Turning Authentication off there silently removes caller identity; the
  startup warning is the only reminder stel can give.
- The mode is safe only where every request comes through the gateway. Running
  the same `server.py` elsewhere with the variable set is not authentication.
- That the gateway drops a client's own copy of the header was observed, not
  promised. Repeat the ALE-1182 check before relying on this mode for data that
  matters, and after a change to the gateway.

## Evidence

- ALE-1182, 2026-12-24, stel at `e50f294` with fastmcp 4.2.11, on a live
  gateway with Authentication on. A signed-in caller with no grant forged a
  granted address in `horizon-user-email`: as is, in mixed case, sent twice,
  and with `horizon-actor-email`. Every form was answered
  `not_found_or_denied`, so the forged subject did not reach stel. With no
  gateway in front, the same forged header returned the document.
- `gofastmcp.com/deployment/fastmcp-cloud`, read 2026-12-24: Authentication
  admits only authenticated users in the organization. The page describes no
  identity header, signed assertion or added header.
