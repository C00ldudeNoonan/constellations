"""Start a server on a free port, and be sure that it is the one answering.

A port found free is released before the server binds it. A server that another
test worker starts can take it in between, and a check that something accepts
connections there then passes against the wrong server.
"""
from __future__ import annotations

import socket
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

_ATTEMPTS = 3
# Uvicorn writes this once it holds the port. When the port is taken it exits.
_LISTENING = "Uvicorn running on"


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def _wait_until_listening(process: subprocess.Popen[Any], log: Path, seconds: float) -> bool:
    """False when the server exited instead."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if _LISTENING in log.read_text(encoding="utf-8", errors="replace"):
            return True
        if process.poll() is not None:
            return False
        time.sleep(0.2)
    process.kill()
    process.wait()
    raise AssertionError(f"the server never listened:\n{_tail(log)}")


def _tail(log: Path) -> str:
    return log.read_text(encoding="utf-8", errors="replace")[-4000:]


def start_on_free_port(
    start: Callable[[int, Any], subprocess.Popen[Any]], log: Path, *, seconds: float
) -> tuple[int, subprocess.Popen[Any]]:
    """The port and the process of a server that `start(port, stderr)` runs."""
    for _ in range(_ATTEMPTS):
        port = _free_port()
        with log.open("w", encoding="utf-8") as stderr:
            process = start(port, stderr)
        if _wait_until_listening(process, log, seconds):
            return port, process
    raise AssertionError(f"the server exited early {_ATTEMPTS} times:\n{_tail(log)}")
