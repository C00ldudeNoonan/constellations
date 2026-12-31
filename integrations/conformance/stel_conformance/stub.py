"""A stand-in for the `stel` command, started the way an integration starts stel.

    python stub.py STATE_DIR <the arguments stel was given>

`STATE_DIR/script.json` says what to do. `{"replies": [...]}` replays recorded
results, one for each call; `{"real": [...]}` hands over to a real stel. Either
way the arguments of every call are appended to `STATE_DIR/calls.jsonl` first,
which is how a case knows what an integration really ran.

Only the standard library, and nothing from this package: it runs as a script.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, NoReturn

_NO_REPLY_LEFT = 97
_GRANDCHILD = """\
import signal
import time

for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
    if hasattr(signal, name):
        signal.signal(getattr(signal, name), signal.SIG_IGN)
print("ready", flush=True)
time.sleep(600)
"""


def main() -> NoReturn:
    state = Path(sys.argv[1])
    arguments = sys.argv[2:]
    script = json.loads((state / "script.json").read_text(encoding="utf-8"))
    calls = state / "calls.jsonl"
    index = len(calls.read_text(encoding="utf-8").splitlines()) if calls.exists() else 0
    _append(calls, arguments)
    if "real" in script:
        _hand_over([*script["real"], *arguments])
    replies = script["replies"]
    if index >= len(replies) and not script.get("repeat_last"):
        sys.stderr.write(f"stub: call {index + 1} has no reply left\n")
        sys.exit(_NO_REPLY_LEFT)
    reply = replies[min(index, len(replies) - 1)]
    sys.stderr.write(reply.get("stderr", ""))
    behavior = reply.get("behavior")
    if behavior == "hang":
        _hang(state, reply)
    if behavior == "wait":
        # A build that is running when another one starts.
        (state / "started").write_text("", encoding="utf-8")
        while not (state / "released").exists():
            time.sleep(0.05)
    if behavior == "cut":
        # A killed process: half a document, and no chance to finish it.
        sys.stdout.write(reply["stdout"][: len(reply["stdout"]) // 2])
        sys.stdout.flush()
        os._exit(reply["exit_code"])
    sys.stdout.write(reply["stdout"])
    sys.stdout.flush()
    sys.exit(reply["exit_code"])


def _hand_over(command: list[str]) -> NoReturn:
    if os.name == "nt":
        # No exec on Windows: it would return to the caller at once.
        sys.exit(subprocess.call(command))
    os.execvp(command[0], command)


def _hang(state: Path, reply: dict[str, Any]) -> NoReturn:
    """Run until signalled, with a child that ignores every signal it can."""
    child = subprocess.Popen(
        [sys.executable, "-c", _GRANDCHILD], stdout=subprocess.PIPE, text=True
    )
    assert child.stdout is not None
    child.stdout.readline()
    (state / "grandchild.pid").write_text(str(child.pid), encoding="utf-8")

    def interrupted(number: int, _frame: object) -> None:
        _append(state / "signals.jsonl", signal.Signals(number).name)
        sys.stdout.write(reply["stdout"])
        sys.stdout.flush()
        os._exit(reply["exit_code"])

    def terminated(number: int, _frame: object) -> None:
        _append(state / "signals.jsonl", signal.Signals(number).name)
        os._exit(143)

    signal.signal(signal.SIGINT, interrupted)
    signal.signal(signal.SIGTERM, terminated)
    if hasattr(signal, "SIGBREAK"):
        # What Windows can deliver to a process group in place of SIGINT.
        signal.signal(signal.SIGBREAK, interrupted)
    (state / "started").write_text("", encoding="utf-8")
    while True:
        time.sleep(0.05)


def _append(path: Path, value: object) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value) + "\n")


if __name__ == "__main__":
    main()
