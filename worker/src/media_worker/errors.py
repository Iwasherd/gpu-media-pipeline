"""Exception types shared by the loop, the protocol client and the steps, plus failure classification."""

from __future__ import annotations


class ApiError(Exception):
    """A non-2xx answer from the pipeline API (`{"error":{"code","message"}}`)."""

    def __init__(self, status: int, code: str, message: str):
        super().__init__(f"{status} {code}: {message}")
        self.status = status
        self.code = code
        self.message = message


class Unauthorized(ApiError):
    pass


class LeaseLost(ApiError):
    pass


class TaskNotFound(ApiError):
    pass


class OutputMissing(ApiError):
    pass


class TransientError(Exception):
    """Network failure or 5xx that survived the client's retries."""


class TaskAborted(Exception):
    """The running step must stop (lease lost, cancelled, or the worker is shutting down)."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class StepError(Exception):
    """A step failed; `retryable` tells the server whether another attempt may help."""

    def __init__(self, message: str, *, retryable: bool):
        super().__init__(message)
        self.retryable = retryable


class ComfyError(StepError):
    pass


class MediaError(StepError):
    """ffmpeg/ffprobe/Chrome failed."""


_TRANSIENT_MARKERS = ("out of memory", "outofmemory", "cuda error", "allocation on device", "connection")


def classify_failure(exc: BaseException) -> tuple[str, bool]:
    """(error message, retryable) for `POST /tasks/:id/fail`.

    - explicit `StepError`s carry their own flag;
    - invalid task input never gets better on retry;
    - network/API trouble and GPU out-of-memory are transient;
    - anything else is treated as a deterministic bug (not retryable), so a
      broken render does not burn three GPU attempts.
    """
    from .protocol import InvalidTask  # local import: protocol has no dependency on errors

    message = str(exc) or exc.__class__.__name__
    if isinstance(exc, StepError):
        return message, exc.retryable
    if isinstance(exc, InvalidTask):
        return f"invalid task: {message}", False
    if isinstance(exc, (TransientError, ApiError, TimeoutError, ConnectionError)):
        return message, True
    if isinstance(exc, MemoryError):
        return "worker out of memory", True
    lowered = message.lower()
    if any(marker in lowered for marker in _TRANSIENT_MARKERS):
        return message, True
    return f"{exc.__class__.__name__}: {message}", False
