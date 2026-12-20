"""HTML -> PNG with headless Chrome (transparent background, exact canvas size).

Scripts are blocked by the page CSP (`default-src 'none'`); the
`--blink-settings=scriptEnabled=false` switch cannot be used because headless
screenshots then never get written.
"""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path

from PIL import Image

from . import proc
from .errors import MediaError


def chrome_args(chrome: str, html_path: Path, out_png: Path, width: int, height: int, profile_dir: Path) -> list[str]:
    return [
        chrome,
        "--headless=new",
        "--disable-gpu",
        "--hide-scrollbars",
        "--mute-audio",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-extensions",
        "--disable-background-networking",
        "--disable-sync",
        "--force-device-scale-factor=1",
        f"--user-data-dir={profile_dir}",
        f"--window-size={width},{height}",
        "--default-background-color=00000000",
        f"--screenshot={out_png}",
        html_path.as_uri(),
    ]


class ChromeRenderer:
    def __init__(self, chrome: str, *, timeout_s: float = 90.0):
        self._chrome = chrome
        self._timeout = timeout_s

    def render(
        self,
        html: str,
        out_png: Path,
        width: int,
        height: int,
        *,
        check_abort: Callable[[], None] | None = None,
        assets_dir: Path | None = None,
    ) -> Path:
        """Renders `html` into an RGBA PNG of exactly width x height.

        `assets_dir` is where the page is written, so local images referenced
        by file: URIs next to it load (the page itself only allows file: URLs).
        """
        with tempfile.TemporaryDirectory(prefix="media-chrome-") as tmp:
            tmp_path = Path(tmp)
            page_dir = assets_dir or tmp_path
            html_path = page_dir / f"page-{out_png.stem}.html"
            html_path.write_text(html, encoding="utf-8")
            shot = tmp_path / "shot.png"
            try:
                proc.run(
                    chrome_args(self._chrome, html_path, shot, width, height, tmp_path / "profile"),
                    check_abort=check_abort,
                    timeout_s=self._timeout,
                    what="chrome",
                    retryable=True,
                )
            finally:
                if assets_dir is not None:
                    html_path.unlink(missing_ok=True)
            if not shot.exists():
                raise MediaError("chrome produced no screenshot", retryable=True)
            with Image.open(shot) as img:
                img = img.convert("RGBA")
                if img.size != (width, height):
                    # Headless window sizes can be off by a few pixels on some builds.
                    canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
                    canvas.paste(img.crop((0, 0, min(width, img.width), min(height, img.height))), (0, 0))
                    img = canvas
                out_png.parent.mkdir(parents=True, exist_ok=True)
                img.save(out_png)
        shutil.rmtree(tmp_path, ignore_errors=True)
        return out_png
