"""Subprocess helper: argument lists only (never a shell), abortable, bounded stderr in errors."""

from __future__ import annotations

import subprocess
import tempfile
import time
from collections.abc import Callable, Sequence
from pathlib import Path

from .errors import MediaError

AbortCheck = Callable[[], None]


def run(
    args: Sequence[str | Path],
    *,
    check_abort: AbortCheck | None = None,
    timeout_s: float = 1800.0,
    what: str | None = None,
    retryable: bool = False,
) -> str:
    """Runs a command, polling `check_abort` (which raises to stop). Returns stdout."""
    return run_full(args, check_abort=check_abort, timeout_s=timeout_s, what=what, retryable=retryable)[0]


def run_full(
    args: Sequence[str | Path],
    *,
    check_abort: AbortCheck | None = None,
    timeout_s: float = 1800.0,
    what: str | None = None,
    retryable: bool = False,
) -> tuple[str, str]:
    """Like `run` but returns (stdout, stderr)."""
    argv = [str(a) for a in args]
    label = what or Path(argv[0]).name
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        try:
            proc = subprocess.Popen(argv, stdout=out, stderr=err, stdin=subprocess.DEVNULL)
        except OSError as exc:
            raise MediaError(f"{label}: cannot start ({exc.strerror})", retryable=retryable) from exc
        deadline = time.monotonic() + timeout_s
        try:
            while True:
                try:
                    code = proc.wait(timeout=0.5)
                    break
                except subprocess.TimeoutExpired:
                    pass
                if check_abort:
                    check_abort()
                if time.monotonic() > deadline:
                    raise MediaError(f"{label}: timed out after {timeout_s:.0f}s", retryable=True)
        except BaseException:
            _kill(proc)
            raise
        out.seek(0)
        err.seek(0)
        stdout = out.read().decode("utf-8", "replace")
        stderr = err.read().decode("utf-8", "replace")
    if code != 0:
        tail = stderr.strip().splitlines()[-6:]
        raise MediaError(f"{label} exited with {code}: {' | '.join(tail)[:1500]}", retryable=retryable)
    return stdout, stderr


def _kill(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
