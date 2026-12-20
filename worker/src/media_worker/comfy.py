"""ComfyUI HTTP client: submit a graph, wait with progress/abort, fetch images, free models, clean up.

Graphs themselves are built in `graphs.py` (pure).
"""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from .errors import ComfyError, TaskAborted
from .graphs import Graph, output_node_ids

log = logging.getLogger(__name__)

UPLOAD_SUBFOLDER = "pipeline"


@dataclass(frozen=True)
class ImageRef:
    filename: str
    subfolder: str
    type: str


def execution_failure(history_entry: dict[str, Any]) -> ComfyError | None:
    """A ComfyError for a finished-with-error history entry, else None (pure)."""
    status = history_entry.get("status") or {}
    if status.get("status_str") != "error" and not any(
        isinstance(m, list) and m and m[0] in ("execution_error", "execution_interrupted") for m in status.get("messages") or []
    ):
        return None
    for message in reversed(status.get("messages") or []):
        if not isinstance(message, list) or len(message) < 2:
            continue
        kind, data = message[0], message[1] if isinstance(message[1], dict) else {}
        if kind == "execution_interrupted":
            return ComfyError("ComfyUI execution was interrupted", retryable=True)
        if kind == "execution_error":
            etype = str(data.get("exception_type", ""))
            emsg = str(data.get("exception_message", "")).strip().splitlines()
            node = data.get("node_type", "?")
            text = f"ComfyUI error at {node}: {etype} {emsg[0] if emsg else ''}".strip()
            lowered = (etype + " " + " ".join(emsg)).lower()
            transient = "outofmemory" in lowered or "out of memory" in lowered or "cuda" in lowered
            return ComfyError(("ComfyUI OOM at " + str(node)) if "memory" in lowered else text, retryable=transient)
    return ComfyError("ComfyUI reported an error", retryable=True)


def validation_failure(response: httpx.Response) -> ComfyError:
    """A 400 from POST /prompt: the graph is invalid (missing model file, unknown node)."""
    try:
        body = response.json()
    except ValueError:
        return ComfyError(f"ComfyUI rejected the prompt ({response.status_code})", retryable=False)
    parts = []
    err = body.get("error") if isinstance(body, dict) else None
    if isinstance(err, dict) and err.get("message"):
        parts.append(str(err["message"]))
    for node_id, node in (body.get("node_errors") or {}).items():
        for e in node.get("errors", [])[:2]:
            parts.append(f"{node.get('class_type', node_id)}: {e.get('message', '')} {e.get('details', '')}".strip())
    return ComfyError("ComfyUI rejected the prompt: " + "; ".join(parts)[:1500], retryable=False)


def images_of(outputs: dict[str, Any], node_ids: list[str]) -> list[ImageRef]:
    refs: list[ImageRef] = []
    for nid in node_ids:
        for image in (outputs.get(nid) or {}).get("images", []):
            refs.append(ImageRef(filename=image["filename"], subfolder=image.get("subfolder", ""), type=image.get("type", "output")))
    return refs


class ComfyClient:
    def __init__(
        self,
        base_url: str,
        *,
        comfyui_dir: Path | None = None,
        timeout_s: float = 30.0,
        transport: httpx.BaseTransport | None = None,
        poll_s: float = 1.0,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self._http = httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout_s, transport=transport)
        self._dir = comfyui_dir
        self._poll = poll_s
        self._sleep = sleep
        self._family: str | None = None
        self.client_id = f"media-worker-{uuid.uuid4()}"

    def close(self) -> None:
        self._http.close()

    # ----- health / memory --------------------------------------------------------------

    def system_stats(self) -> dict[str, Any] | None:
        try:
            response = self._http.get("/system_stats", timeout=5.0)
            if response.status_code == 200:
                return response.json()
        except (httpx.HTTPError, ValueError):
            pass
        return None

    def free(self) -> None:
        try:
            self._http.post("/free", json={"unload_models": True, "free_memory": True})
        except httpx.HTTPError as exc:
            log.warning("ComfyUI /free failed: %s", exc.__class__.__name__)

    def ensure_family(self, family: str) -> None:
        """Unload models when switching model families (image <-> video), not after every task."""
        if self._family is not None and self._family != family:
            log.info("switching ComfyUI model family %s -> %s: freeing models", self._family, family)
            self.free()
        self._family = family

    # ----- files ---------------------------------------------------------------------------

    def upload_image(self, path: Path, name: str) -> str:
        """Uploads into ComfyUI/input/pipeline and returns the LoadImage name."""
        try:
            with path.open("rb") as fh:
                response = self._http.post(
                    "/upload/image",
                    files={"image": (name, fh, "image/png")},
                    data={"type": "input", "subfolder": UPLOAD_SUBFOLDER, "overwrite": "true"},
                    timeout=120.0,
                )
        except httpx.HTTPError as exc:
            raise ComfyError(f"ComfyUI upload failed: {exc.__class__.__name__}", retryable=True) from exc
        if response.status_code != 200:
            raise ComfyError(f"ComfyUI upload failed with {response.status_code}", retryable=True)
        body = response.json()
        sub = body.get("subfolder") or ""
        return f"{sub}/{body['name']}" if sub else body["name"]

    def download_image(self, ref: ImageRef, dest: Path) -> Path:
        try:
            response = self._http.get("/view", params={"filename": ref.filename, "subfolder": ref.subfolder, "type": ref.type}, timeout=120.0)
        except httpx.HTTPError as exc:
            raise ComfyError(f"ComfyUI download failed: {exc.__class__.__name__}", retryable=True) from exc
        if response.status_code != 200:
            raise ComfyError(f"ComfyUI /view returned {response.status_code}", retryable=True)
        dest.write_bytes(response.content)
        return dest

    def cleanup(self, refs: list[ImageRef], uploaded: list[str], prompt_id: str | None = None) -> None:
        """Deletes our temp outputs and uploads when the ComfyUI directory is known (same machine)."""
        if prompt_id:
            try:
                self._http.post("/history", json={"delete": [prompt_id]})
            except httpx.HTTPError:
                pass
        if self._dir is None:
            return
        targets = [self._dir / r.type / r.subfolder / r.filename for r in refs if r.type == "temp"]
        targets += [self._dir / "input" / name for name in uploaded if name.startswith(UPLOAD_SUBFOLDER + "/")]
        for target in targets:
            try:
                resolved = target.resolve()
                if not resolved.is_relative_to(self._dir.resolve()):
                    continue
                resolved.unlink(missing_ok=True)
            except OSError as exc:
                log.debug("cleanup of %s failed: %s", target.name, exc)

    # ----- prompts ---------------------------------------------------------------------------

    def submit(self, graph: Graph) -> str:
        try:
            response = self._http.post("/prompt", json={"prompt": graph, "client_id": self.client_id})
        except httpx.HTTPError as exc:
            raise ComfyError(f"ComfyUI is unreachable: {exc.__class__.__name__}", retryable=True) from exc
        if response.status_code == 400:
            raise validation_failure(response)
        if response.status_code != 200:
            raise ComfyError(f"ComfyUI /prompt returned {response.status_code}", retryable=True)
        return response.json()["prompt_id"]

    def history(self, prompt_id: str) -> dict[str, Any] | None:
        response = self._http.get(f"/history/{prompt_id}")
        response.raise_for_status()
        return response.json().get(prompt_id)

    def in_queue(self, prompt_id: str) -> bool:
        response = self._http.get("/queue")
        response.raise_for_status()
        body = response.json()
        items = (body.get("queue_running") or []) + (body.get("queue_pending") or [])
        return any(len(item) > 1 and item[1] == prompt_id for item in items)

    def cancel(self, prompt_id: str) -> None:
        """Stops our prompt only: targeted interrupt when running, delete when still queued."""
        for path, body in (("/interrupt", {"prompt_id": prompt_id}), ("/queue", {"delete": [prompt_id]})):
            try:
                self._http.post(path, json=body, timeout=10.0)
            except httpx.HTTPError as exc:
                log.warning("ComfyUI %s failed: %s", path, exc.__class__.__name__)

    def run(
        self,
        graph: Graph,
        *,
        family: str,
        check_abort: Callable[[], None] | None = None,
        on_progress: Callable[[float], None] | None = None,
        expected_s: float = 60.0,
        timeout_s: float = 1800.0,
    ) -> tuple[str, list[ImageRef]]:
        """Runs a graph to completion; returns (prompt id, output images in output-node order)."""
        self.ensure_family(family)
        prompt_id = self.submit(graph)
        started = time.monotonic()
        polls = 0
        missing = 0
        try:
            while True:
                if check_abort:
                    check_abort()
                elapsed = time.monotonic() - started
                if elapsed > timeout_s:
                    self.cancel(prompt_id)
                    raise ComfyError(f"ComfyUI prompt timed out after {timeout_s:.0f}s", retryable=True)
                try:
                    entry = self.history(prompt_id)
                    polls += 1
                    if entry is None and polls % 10 == 0:
                        missing = 0 if self.in_queue(prompt_id) else missing + 1
                        if missing >= 2:
                            raise ComfyError("ComfyUI lost the prompt (restarted?)", retryable=True)
                except httpx.HTTPError as exc:
                    raise ComfyError(f"ComfyUI is unreachable: {exc.__class__.__name__}", retryable=True) from exc
                if entry is not None:
                    # ComfyUI writes the history entry once the prompt has finished.
                    failure = execution_failure(entry)
                    if failure is not None:
                        raise failure
                    return prompt_id, images_of(entry.get("outputs") or {}, output_node_ids(graph))
                if on_progress:
                    on_progress(min(0.95, elapsed / max(1.0, expected_s)))
                self._sleep(self._poll)
        except TaskAborted:
            log.info("aborting ComfyUI prompt %s", prompt_id)
            self.cancel(prompt_id)
            raise
