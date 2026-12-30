"""Start stel, read what it prints, and stop all of it when asked.

stel may be started through a wrapper (`uv run stel`), and a transform may
start programs of its own, so stopping the process that was started is not
enough: an abandoned one keeps writing (ADR-0096, "Stopping"). The child gets a
process group of its own, and a stop signals the group: SIGINT once, then
SIGTERM, then a kill, and it does not return while any of the group is running.
On Windows the group is a job object and the polite signal is Ctrl+Break.

Nothing here imports an orchestrator or stel.
"""

from __future__ import annotations

import contextlib
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import IO

_POLL_SECONDS = 0.1
# After a kill nothing can refuse, so this only bounds how long the system takes.
_KILL_WAIT_SECONDS = 10.0
_DRAIN_SECONDS = 5.0


@dataclass(frozen=True)
class Completed:
    exit_code: int
    stdout: str


def run(
    command: Sequence[str],
    *,
    on_stderr_line: Callable[[str], None],
    stop_grace_seconds: float,
) -> Completed:
    """Run `command` to its end and return its exit code and stdout.

    stderr is passed on a line at a time while the command runs, from the
    calling thread. If this call is interrupted, by an exception of any kind
    raised in the calling thread, the whole process tree is stopped before the
    exception continues.
    """
    tree = _Tree(command)
    process = tree.process
    assert process.stdout is not None and process.stderr is not None
    stdout: list[str] = []
    stderr: queue.SimpleQueue[str] = queue.SimpleQueue()
    readers = [
        threading.Thread(target=_drain, args=(process.stdout, stdout.append), daemon=True),
        threading.Thread(target=_drain, args=(process.stderr, stderr.put), daemon=True),
    ]
    for reader in readers:
        reader.start()
    try:
        # A short poll, so that an interrupt raised in this thread is seen
        # promptly on every platform.
        while process.poll() is None:
            _deliver(stderr, on_stderr_line)
            time.sleep(_POLL_SECONDS)
    except BaseException:
        tree.stop(stop_grace_seconds)
        raise
    finally:
        tree.close()
    for reader in readers:
        # Bounded: a program stel left running may still hold the pipe open.
        reader.join(timeout=_DRAIN_SECONDS)
    _deliver(stderr, on_stderr_line)
    return Completed(exit_code=process.returncode, stdout="".join(stdout))


def _deliver(lines: queue.SimpleQueue[str], deliver: Callable[[str], None]) -> None:
    while not lines.empty():
        deliver(lines.get().rstrip("\r\n"))


def _drain(stream: IO[str], deliver: Callable[[str], None]) -> None:
    with stream:
        for line in stream:
            deliver(line)


def _popen(
    command: Sequence[str], *, creationflags: int, start_new_session: bool
) -> subprocess.Popen[str]:
    return subprocess.Popen(
        list(command),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=creationflags,
        start_new_session=start_new_session,
    )


if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes

    class _Tree:
        """The command and everything it starts, held in a Windows job object."""

        def __init__(self, command: Sequence[str]) -> None:
            self.process = _popen(
                command,
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
                start_new_session=False,
            )
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.CreateJobObjectW.restype = wintypes.HANDLE
            kernel32.CreateJobObjectW.argtypes = (wintypes.LPVOID, wintypes.LPCWSTR)
            kernel32.OpenProcess.restype = wintypes.HANDLE
            kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
            kernel32.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
            kernel32.TerminateJobObject.argtypes = (wintypes.HANDLE, wintypes.UINT)
            kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
            self._kernel32 = kernel32
            self._job = kernel32.CreateJobObjectW(None, None)
            # PROCESS_SET_QUOTA | PROCESS_TERMINATE: what joining a job needs.
            handle = kernel32.OpenProcess(0x0100 | 0x0001, False, self.process.pid)
            if self._job and handle:
                kernel32.AssignProcessToJobObject(self._job, handle)
            if handle:
                kernel32.CloseHandle(handle)

        def stop(self, grace_seconds: float) -> None:
            # Windows cannot send SIGINT to another process group. Ctrl+Break is
            # what it can send, and a program that does not handle it ends at once.
            with contextlib.suppress(OSError):
                self.process.send_signal(signal.CTRL_BREAK_EVENT)
            with contextlib.suppress(subprocess.TimeoutExpired):
                self.process.wait(timeout=grace_seconds)
            # The job holds every process the command started, including one that
            # outlived it, which a walk from the command's pid would not find.
            if self._job:
                self._kernel32.TerminateJobObject(self._job, 1)
            if self.process.poll() is None:
                self.process.kill()
            self.process.wait(timeout=_KILL_WAIT_SECONDS)

        def close(self) -> None:
            if self._job:
                self._kernel32.CloseHandle(self._job)
                self._job = None

else:

    class _Tree:
        """The command and everything it starts, as one process group."""

        def __init__(self, command: Sequence[str]) -> None:
            # A session of its own makes the command the leader of a new group.
            self.process = _popen(command, creationflags=0, start_new_session=True)
            self._group = self.process.pid

        def stop(self, grace_seconds: float) -> None:
            for polite in (signal.SIGINT, signal.SIGTERM):
                self._signal(polite)
                if self._is_gone(grace_seconds):
                    return
            self._signal(signal.SIGKILL)
            self._is_gone(_KILL_WAIT_SECONDS)

        def close(self) -> None:
            return None

        def _signal(self, number: int) -> None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(self._group, number)

        def _is_gone(self, seconds: float) -> bool:
            deadline = time.monotonic() + seconds
            while True:
                self.process.poll()  # reap the command, or the group never empties
                try:
                    os.killpg(self._group, 0)
                except ProcessLookupError:
                    return True
                except PermissionError:
                    pass
                if time.monotonic() >= deadline:
                    return False
                time.sleep(_POLL_SECONDS)
