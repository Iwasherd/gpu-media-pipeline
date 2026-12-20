"""Remote image API adapter for an OpenAI-compatible Images HTTP API: `POST {base}/images/generations`
(text only) and `POST {base}/images/edits` (with a reference image, multipart) -> PNG bytes.

- Network errors, 429 and 5xx are retried with exponential backoff (honouring
  `Retry-After`); the task's abort check runs before every attempt and while
  waiting. When the retries run out the step fails retryable.
- Other 4xx (content policy, invalid size, 401/403) and a 429 for an exhausted
  quota fail at once, non-retryable, with a short message: status, the API
  error code/type and the truncated error message.
- The API key and the prompt never appear in errors, logs or `repr()`.
"""

from __future__ import annotations

import base64
import binascii
import logging
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import httpx

from .client import backoff_delay, is_retryable_status
from .errors import StepError

if TYPE_CHECKING:
    from .config import Config

log = logging.getLogger(__name__)

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
MAX_ERROR_MESSAGE = 200
MAX_RETRY_AFTER_S = 60.0
# A 429 with one of these codes is a billing/quota problem: retrying does not help.
NON_RETRYABLE_429_CODES = frozenset({"insufficient_quota", "billing_hard_limit_reached"})
_BEARER_LIKE = re.compile(r"(?i)bearer\s+[A-Za-z0-9_.~+/=-]+")

AbortCheck = Callable[[], None]


@dataclass(frozen=True)
class GeneratedImage:
    png: bytes
    model: str
    usage: dict[str, Any] = field(default_factory=dict)

    @property
    def total_tokens(self) -> int | None:
        value = self.usage.get("total_tokens")
        return value if isinstance(value, int) and not isinstance(value, bool) else None


class RemoteImageClient:
    def __init__(
        self,
        api_key: str,
        *,
        model: str,
        quality: str,
        input_fidelity: str = "",
        base_url: str = "https://images.example.com/v1",
        timeout_s: float = 300.0,
        max_retries: int = 3,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        user_agent: str = "media-worker",
    ):
        if not api_key:
            raise ValueError("remote image API key is empty")
        self._key = api_key
        self.model = model
        self.quality = quality
        self.input_fidelity = input_fidelity  # "" = omit the field on edits
        self._max_retries = max(0, max_retries)
        self._sleep = sleep
        self._http = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {api_key}", "User-Agent": user_agent, "Accept": "application/json"},
            timeout=httpx.Timeout(timeout_s, connect=30.0),
            transport=transport,
            follow_redirects=False,
        )

    @classmethod
    def from_config(cls, config: Config, **kwargs: Any) -> RemoteImageClient | None:
        """The configured client, or None when no API key is set."""
        if not config.remote_image_key:
            return None
        m = config.models
        return cls(config.remote_image_key, model=m.remote_image_model, quality=m.remote_image_quality,
                   input_fidelity=m.remote_image_input_fidelity, base_url=config.remote_image_base_url,
                   timeout_s=m.remote_image_timeout_s, **kwargs)

    def __repr__(self) -> str:
        return f"RemoteImageClient(base_url={str(self._http.base_url)!r}, model={self.model!r})"

    def close(self) -> None:
        self._http.close()

    def generate(self, prompt: str, width: int, height: int, *, check_abort: AbortCheck | None = None) -> GeneratedImage:
        """Text-to-image: `POST /images/generations` (JSON)."""
        body = {"model": self.model, "prompt": prompt, "size": f"{width}x{height}", "quality": self.quality,
                "n": 1, "output_format": "png"}
        return self._post("/images/generations", "generation", prompt, check_abort, json=body)

    def edit(self, prompt: str, image_png: bytes, width: int, height: int, *,
             check_abort: AbortCheck | None = None) -> GeneratedImage:
        """Generation guided by a reference image: `POST /images/edits` (multipart, the image as `image[]`)."""
        if not image_png.startswith(PNG_SIGNATURE):
            raise ValueError("reference image must be PNG bytes")
        data = {"model": self.model, "prompt": prompt, "size": f"{width}x{height}", "quality": self.quality,
                "n": "1", "output_format": "png"}
        if self.input_fidelity:
            data["input_fidelity"] = self.input_fidelity
        files = [("image[]", ("reference.png", image_png, "image/png"))]
        return self._post("/images/edits", "edit", prompt, check_abort, data=data, files=files)

    def _post(self, path: str, what: str, prompt: str, check_abort: AbortCheck | None, **request: Any) -> GeneratedImage:
        """One POST with the retry/backoff policy of the module docstring; errors never carry the key or the prompt."""
        attempts = self._max_retries + 1
        last = ""
        for attempt in range(attempts):
            if check_abort:
                check_abort()
            try:
                response = self._http.post(path, **request)
            except httpx.TransportError as exc:
                last = exc.__class__.__name__
                retry_after = None
            else:
                if response.status_code < 400:
                    return self._decode(response)
                status = response.status_code
                code, message = _error_details(response)
                summary = self._summary(status, code, message, prompt)
                if not is_retryable_status(status) or (status == 429 and code in NON_RETRYABLE_429_CODES):
                    prefix = "remote image" if what == "generation" else f"remote image {what}"
                    raise StepError(f"{prefix} {summary}", retryable=False)
                last = summary
                retry_after = _retry_after(response)
            log.warning("remote image %s failed (%s), attempt %d/%d", what, last, attempt + 1, attempts)
            if attempt < attempts - 1:
                self._wait(max(backoff_delay(attempt, base=1.0), retry_after or 0.0), check_abort)
        raise StepError(f"remote image {what} failed after {attempts} attempts: {last}", retryable=True)

    # ----- helpers -----------------------------------------------------------------------

    def _wait(self, delay: float, check_abort: AbortCheck | None) -> None:
        """Sleeps `delay` seconds in 1 s slices so an abort is noticed quickly."""
        left = delay
        while left > 0:
            if check_abort:
                check_abort()
            step = min(1.0, left)
            self._sleep(step)
            left -= step

    def _summary(self, status: int, code: str, message: str, prompt: str) -> str:
        """`<status> <code>: <message>` with the key and the prompt scrubbed, message <= 200 chars."""
        text = message.replace(self._key, "***")
        # APIs often echo a masked key ("abcd1234***wxyz"): drop every word that starts like the key.
        text = re.sub(re.escape(self._key[:8]) + r"\S*", "***", text)
        text = _BEARER_LIKE.sub("Bearer ***", text)
        if len(prompt) >= 8 and prompt in text:
            text = text.replace(prompt, "<prompt>")
        text = " ".join(text.split())
        if len(text) > MAX_ERROR_MESSAGE:
            text = text[: MAX_ERROR_MESSAGE - 3] + "..."
        return f"{status} {code}: {text}" if text else f"{status} {code}"

    def _decode(self, response: httpx.Response) -> GeneratedImage:
        try:
            payload = response.json()
            item = payload["data"][0]
            raw = base64.b64decode(item["b64_json"], validate=True)
        except (ValueError, KeyError, IndexError, TypeError, binascii.Error) as exc:
            raise StepError(f"remote image: malformed response ({exc.__class__.__name__})", retryable=True) from exc
        if not raw.startswith(PNG_SIGNATURE):
            raise StepError("remote image: response is not a PNG", retryable=True)
        usage = payload.get("usage") if isinstance(payload, dict) else None
        return GeneratedImage(png=raw, model=self.model, usage=usage if isinstance(usage, dict) else {})


def _error_details(response: httpx.Response) -> tuple[str, str]:
    """(API error code or type, message) from `{"error": {"code", "type", "message"}}`."""
    code, message = f"http_{response.status_code}", response.reason_phrase or ""
    try:
        body = response.json()
    except ValueError:
        return code, message
    err = body.get("error") if isinstance(body, dict) else None
    if isinstance(err, dict):
        code = str(err.get("code") or err.get("type") or code)
        if isinstance(err.get("message"), str):
            message = err["message"]
    return code, message


def _retry_after(response: httpx.Response) -> float | None:
    value = response.headers.get("retry-after")
    if not value:
        return None
    try:
        return min(MAX_RETRY_AFTER_S, max(0.0, float(value)))
    except ValueError:
        return None


def usage_meta(usage: dict[str, Any]) -> dict[str, int]:
    """Token counts worth keeping in task meta (`remote_total_tokens`, ...)."""
    meta: dict[str, int] = {}
    for name in ("total_tokens", "input_tokens", "output_tokens"):
        value = usage.get(name)
        if isinstance(value, int) and not isinstance(value, bool):
            meta[f"remote_{name}"] = value
    return meta
