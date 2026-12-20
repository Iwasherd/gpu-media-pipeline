"""HTTP client for `/api/worker/*` and the presigned media URLs.

- Retries network errors, 429 and 5xx with exponential backoff; 4xx are raised
  at once as typed `ApiError`s.
- The `Authorization` header only goes to the pipeline API, never to presigned
  URLs, and neither the token nor presigned query strings are ever logged.
"""

from __future__ import annotations

import json
import logging
import random
import time
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from .errors import ApiError, LeaseLost, OutputMissing, TaskNotFound, TransientError, Unauthorized
from .protocol import MAX_ERROR_CHARS, MAX_STAGE_CHARS, Task, parse_task_lenient, require_stage_code, truncate

log = logging.getLogger(__name__)

# httpx logs every request URL at INFO, presigned query strings included: keep those loggers quiet.
for _name in ("httpx", "httpcore"):
    if logging.getLogger(_name).level < logging.WARNING:
        logging.getLogger(_name).setLevel(logging.WARNING)

CHUNK = 1024 * 1024
AbortCheck = Callable[[], None]


def redact_url(url: str) -> str:
    """Scheme, host and path only: presigned query strings are credentials."""
    parts = urlsplit(url)
    return f"{parts.scheme}://{parts.netloc}{parts.path}"


def backoff_delay(attempt: int, *, base: float = 0.5, cap: float = 30.0, jitter: float = 0.2) -> float:
    delay = min(cap, base * (2**attempt))
    return delay * (1 + random.uniform(-jitter, jitter)) if jitter else delay


def is_retryable_status(status: int) -> bool:
    return status == 429 or status >= 500


def api_error_from(response: httpx.Response) -> ApiError:
    code, message = f"http_{response.status_code}", response.reason_phrase or "error"
    try:
        body = response.json()
        err = body.get("error") if isinstance(body, dict) else None
        if isinstance(err, dict):
            code = str(err.get("code") or code)
            message = str(err.get("message") or message)
    except (ValueError, json.JSONDecodeError):
        pass
    status = response.status_code
    if status == 401:
        return Unauthorized(status, code, message)
    if status == 409 and code == "lease_lost":
        return LeaseLost(status, code, message)
    if status == 404:
        return TaskNotFound(status, code, message)
    if status == 422 and code == "output_missing":
        return OutputMissing(status, code, message)
    return ApiError(status, code, message)


class PipelineClient:
    def __init__(
        self,
        base_url: str,
        token: str,
        *,
        timeout_s: float = 30.0,
        max_retries: int = 5,
        transport: httpx.BaseTransport | None = None,
        media_transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        user_agent: str = "media-worker",
    ):
        self._timeout = timeout_s
        self._max_retries = max_retries
        self._sleep = sleep
        self._api = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Worker {token}", "User-Agent": user_agent, "Accept": "application/json"},
            timeout=timeout_s,
            transport=transport,
            follow_redirects=False,
        )
        self._media = httpx.Client(
            timeout=httpx.Timeout(timeout_s, read=300.0, write=300.0),
            transport=media_transport,
            headers={"User-Agent": user_agent},
            follow_redirects=True,
        )

    def __repr__(self) -> str:
        return f"PipelineClient(base_url={str(self._api.base_url)!r})"

    def close(self) -> None:
        self._api.close()
        self._media.close()

    # ----- core --------------------------------------------------------------------

    def _request(self, method: str, path: str, body: dict[str, Any] | None, *, timeout: float | None = None) -> httpx.Response:
        last_error: Exception | None = None
        for attempt in range(self._max_retries + 1):
            try:
                response = self._api.request(method, path, json=body, timeout=timeout or self._timeout)
            except httpx.TransportError as exc:
                last_error = exc
                log.warning("%s %s failed (%s), attempt %d", method, path, exc.__class__.__name__, attempt + 1)
            else:
                if response.status_code < 400:
                    return response
                if not is_retryable_status(response.status_code):
                    raise api_error_from(response)
                last_error = api_error_from(response)
                log.warning("%s %s -> %d, attempt %d", method, path, response.status_code, attempt + 1)
            if attempt < self._max_retries:
                self._sleep(backoff_delay(attempt))
        raise TransientError(f"{method} {path} failed after {self._max_retries + 1} attempts: {last_error}")

    # ----- protocol calls ------------------------------------------------------------

    def claim(self, capabilities: list[str], version: str, wait_s: int, state: str = "online") -> dict[str, Any] | None:
        """Raw claim body (so the loop can fail a malformed task by id), or None on 204.

        The body carries a fresh `claim_key`, and `_request` resends the same body on a retry, so a
        claim whose response was lost returns the lease it already took instead of leasing (and
        spending an attempt on) another task.
        """
        body = {"capabilities": capabilities, "version": version, "wait_s": wait_s, "state": state, "claim_key": uuid.uuid4().hex}
        response = self._request("POST", "/claim", body, timeout=wait_s + 15.0)
        if response.status_code == 204 or not response.content:
            return None
        return response.json()

    def claim_task(self, capabilities: list[str], version: str, wait_s: int, state: str = "online") -> Task | None:
        raw = self.claim(capabilities, version, wait_s, state)
        if raw is None:
            return None
        _, task, error = parse_task_lenient(raw)
        if error is not None:
            raise error
        return task

    def heartbeat(self, capabilities: list[str], version: str, state: str) -> None:
        self._request("POST", "/heartbeat", {"capabilities": capabilities, "version": version, "state": state})

    def task_heartbeat(
        self, task_id: str, progress: float, stage: str, stage_code: str | None = None, *, attempt: int | None = None
    ) -> str | None:
        body: dict[str, Any] = {"progress": round(min(1.0, max(0.0, progress)), 4), "stage": truncate(stage, MAX_STAGE_CHARS)}
        if attempt is not None:
            body["attempt"] = attempt
        if stage_code is not None:
            body["stage_code"] = require_stage_code(stage_code)
        response = self._request("POST", f"/tasks/{task_id}/heartbeat", body)
        try:
            return response.json().get("lease_expires_at")
        except ValueError:
            return None

    def complete(self, task_id: str, outputs: dict[str, str], meta: dict[str, Any] | None = None, *, attempt: int | None = None) -> None:
        body: dict[str, Any] = {"outputs": outputs}
        if attempt is not None:
            body["attempt"] = attempt
        if meta:
            body["meta"] = meta
        self._request("POST", f"/tasks/{task_id}/complete", body)

    def fail(self, task_id: str, error: str, retryable: bool, *, attempt: int | None = None) -> bool:
        body: dict[str, Any] = {"error": truncate(error.strip() or "unknown error", MAX_ERROR_CHARS), "retryable": retryable}
        if attempt is not None:
            body["attempt"] = attempt
        response = self._request("POST", f"/tasks/{task_id}/fail", body)
        try:
            return bool(response.json().get("requeued"))
        except ValueError:
            return False

    # ----- media -----------------------------------------------------------------------

    def download(self, url: str, dest: Path, *, check_abort: AbortCheck | None = None) -> Path:
        last_error: Exception | None = None
        for attempt in range(self._max_retries + 1):
            try:
                with self._media.stream("GET", url) as response:
                    if response.status_code >= 400:
                        last_error = ApiError(response.status_code, f"http_{response.status_code}", f"GET {redact_url(url)}")
                        if not is_retryable_status(response.status_code):
                            raise TransientError(f"download of {redact_url(url)} failed with {response.status_code}")
                    else:
                        tmp = dest.with_name(dest.name + ".part")
                        with tmp.open("wb") as fh:
                            for chunk in response.iter_bytes(CHUNK):
                                if check_abort:
                                    check_abort()
                                fh.write(chunk)
                        tmp.replace(dest)
                        return dest
            except httpx.TransportError as exc:
                last_error = exc
            log.warning("download %s failed (%s), attempt %d", redact_url(url), last_error, attempt + 1)
            if attempt < self._max_retries:
                self._sleep(backoff_delay(attempt))
        raise TransientError(f"download of {redact_url(url)} failed: {last_error}")

    def upload(self, url: str, path: Path, content_type: str, *, check_abort: AbortCheck | None = None) -> None:
        size = path.stat().st_size
        last_error: Exception | None = None
        for attempt in range(self._max_retries + 1):
            try:
                response = self._media.put(
                    url,
                    content=_file_chunks(path, check_abort),
                    headers={"Content-Type": content_type, "Content-Length": str(size)},
                )
                if response.status_code < 300:
                    return
                last_error = ApiError(response.status_code, f"http_{response.status_code}", f"PUT {redact_url(url)}")
                if not is_retryable_status(response.status_code):
                    raise TransientError(f"upload to {redact_url(url)} failed with {response.status_code}")
            except httpx.TransportError as exc:
                last_error = exc
            log.warning("upload %s failed (%s), attempt %d", redact_url(url), last_error, attempt + 1)
            if attempt < self._max_retries:
                self._sleep(backoff_delay(attempt))
        raise TransientError(f"upload to {redact_url(url)} failed: {last_error}")


def _file_chunks(path: Path, check_abort: AbortCheck | None) -> Iterator[bytes]:
    with path.open("rb") as fh:
        while chunk := fh.read(CHUNK):
            if check_abort:
                check_abort()
            yield chunk
