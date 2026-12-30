"""Adapter failures that a command's JSON result can classify (ADR-0096).

They are not in `base.py`: every LLM extraction's `code_version` covers that
module's source, so a line there re-keys rows that are already published
(`tests/test_release_identity_gate.py`).
"""

from __future__ import annotations

from .base import AdapterError


class RelationMissingError(AdapterError):
    """A read named a relation the warehouse says is not there. Raised only by an
    adapter whose client tells that apart from a relation it may not read, so a
    `warehouse://` source can report a missing root (issue #1139)."""


class CodedAdapterError(AdapterError):
    """A failure whose message is stel's own fixed text, with a stable code.

    The message may be copied into a command's JSON result (ADR-0096), so it
    must never quote the warehouse client, a credential or its variable's name.
    """

    def __init__(self, message: str, *, code: str) -> None:
        super().__init__(message)
        self.code = code


class WarehouseBusyError(CodedAdapterError):
    """Another process holds the warehouse, so the same command may work later."""

    def __init__(self, message: str, *, code: str, action: str) -> None:
        super().__init__(message, code=code)
        self.action = action


class WriterClaimRetainedError(CodedAdapterError):
    """The writer claim was left in place, because releasing it could not be proven safe."""
