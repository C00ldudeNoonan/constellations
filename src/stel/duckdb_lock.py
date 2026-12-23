"""Tell a DuckDB file that another process holds from one that cannot be opened (#996).

The warehouse adapter and the DuckDB retrieval store both open such a file, often
the same one. The answer is a bool because DuckDB's own message carries the file's
path and the holder's executable, pid and user, which must not reach an error.
"""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path


def held_by_another_process(message: str, path: Path) -> bool:
    """Whether DuckDB's failed open of `path` was a lock conflict.

    DuckDB raises `IOException` for a held file, a missing one, a denied one and
    one that is not a database, so the type cannot answer this.
    """
    if sys.platform == "win32":
        return _windows_sharing_violation(path)
    return names_a_held_lock(message, path)


def names_a_held_lock(message: str, path: Path) -> bool:
    """Read DuckDB's POSIX message, which it writes itself, in English.

    Probing the file instead is not safe there: closing any descriptor on a file
    drops every `fcntl` lock this process holds on it. The path is removed first
    because it is the user's text, not DuckDB's.
    """
    return "Conflicting lock is held in" in message.replace(str(path), "")


if sys.platform == "win32":

    def _windows_sharing_violation(path: Path) -> bool:
        """Ask Windows for the error code behind the failed open.

        The message is no use here: its reason is in the system's language, and
        DuckDB lists the processes that have the file open whatever the reason
        was. The probe shares everything, so it cannot itself lock anyone out
        by denying them access, and it opens only a file that already exists.
        """
        from ctypes import wintypes

        generic_read_write = 0x80000000 | 0x40000000
        share_read_write_delete = 0x1 | 0x2 | 0x4
        open_existing = 3
        error_sharing_violation = 32

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateFileW.argtypes = [
            wintypes.LPCWSTR,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.LPVOID,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.HANDLE,
        ]
        kernel32.CreateFileW.restype = wintypes.HANDLE
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]

        handle = kernel32.CreateFileW(
            str(path), generic_read_write, share_read_write_delete, None, open_existing, 0, None
        )
        if handle == wintypes.HANDLE(-1).value:
            return ctypes.get_last_error() == error_sharing_violation
        kernel32.CloseHandle(handle)
        return False
