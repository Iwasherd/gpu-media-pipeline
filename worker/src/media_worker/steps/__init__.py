"""Render steps: keyframe, clip and compose.

A step receives a `StepContext` (the parsed TaskInput, downloaded input files,
a private work directory, the config, the progress reporter and the ComfyUI /
Chrome / remote image adapters) and returns a `StepResult` mapping output names to local
files plus completion meta. Steps never talk to the pipeline API.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from ..errors import StepError
from ..protocol import InvalidTask, TaskInput, require_stage_code

if TYPE_CHECKING:
    from ..chrome import ChromeRenderer
    from ..comfy import ComfyClient
    from ..config import Config
    from ..remote_image import RemoteImageClient


class Reporter(Protocol):
    def stage(self, text: str, progress: float | None = None, *, code: str) -> None: ...

    def progress(self, value: float) -> None: ...

    def check_abort(self) -> None: ...


class NullReporter:
    """Reporter for local runs and tests: optional printing, never aborts."""

    def __init__(self, echo: Callable[[str], None] | None = None):
        self._echo = echo
        self.stages: list[str] = []
        self.stage_codes: list[str] = []
        self.last_progress = 0.0

    def stage(self, text: str, progress: float | None = None, *, code: str) -> None:
        self.stage_codes.append(require_stage_code(code))
        self.stages.append(text)
        if progress is not None:
            self.last_progress = progress
        if self._echo:
            self._echo(f"[{self.last_progress:5.1%}] {text}")

    def progress(self, value: float) -> None:
        self.last_progress = value

    def check_abort(self) -> None:
        return None


@dataclass
class StepContext:
    task_id: str
    task_input: TaskInput
    inputs: dict[str, Path]
    work_dir: Path
    config: Config
    reporter: Reporter
    comfy: ComfyClient | None = None
    chrome: ChromeRenderer | None = None
    remote: RemoteImageClient | None = None
    attempt: int = 1  # the server's attempt number (1-based); offsets retry seeds

    def input_path(self, name: str, *, what: str | None = None) -> Path:
        path = self.inputs.get(name)
        if path is None:
            raise InvalidTask(f"missing input {name!r}" + (f" ({what})" if what else ""))
        return path

    def require_comfy(self) -> ComfyClient:
        if self.comfy is None:
            raise StepError("ComfyUI is not configured on this worker", retryable=True)
        return self.comfy

    def require_chrome(self) -> ChromeRenderer:
        if self.chrome is None:
            raise StepError("Chrome is not configured on this worker", retryable=True)
        return self.chrome

    def require_remote(self) -> RemoteImageClient:
        if self.remote is None:
            # The server only routes remote keyframes to workers advertising `remote_image`.
            raise StepError("remote image generation is not configured on this worker (no API key)", retryable=False)
        return self.remote

    def sub_progress(self, start: float, end: float) -> Callable[[float], None]:
        """Maps a 0..1 callback onto [start, end] of the task progress."""

        def report(value: float) -> None:
            self.reporter.progress(start + (end - start) * min(1.0, max(0.0, value)))

        return report


@dataclass
class StepResult:
    files: dict[str, Path]
    meta: dict[str, Any] = field(default_factory=dict)


def run_step(ctx: StepContext) -> StepResult:
    """Dispatches on the task kind."""
    kind = ctx.task_input.kind
    if kind == "keyframe":
        from .keyframe import run_keyframe

        return run_keyframe(ctx)
    if kind == "clip":
        from .clip import run_clip

        return run_clip(ctx)
    if kind == "compose":
        from .compose import run_compose

        return run_compose(ctx)
    raise InvalidTask(f"unknown task kind {kind!r}")
