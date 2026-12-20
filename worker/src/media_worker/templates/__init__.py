"""HTML templates for cards, the end card and overlays (pure string builders).

All user-provided text is HTML-escaped. Pages carry a CSP that blocks scripts and network fetches; only local
images (file:) load. Fonts come from the system font stack (see `cards.css`), so nothing is vendored.
"""

from __future__ import annotations

import html
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

from ..protocol import Canvas, SceneOverlay

TEMPLATE_DIR = Path(__file__).resolve().parent

CSP = "default-src 'none'; img-src file: data:; style-src 'unsafe-inline'"


def esc(text: str | None) -> str:
    return html.escape(text or "", quote=True)


@lru_cache(maxsize=1)
def base_css() -> str:
    return (TEMPLATE_DIR / "cards.css").read_text(encoding="utf-8")


def page(body: str, canvas: Canvas) -> str:
    return (
        "<!doctype html>"
        "<html lang=\"en\"><head><meta charset=\"utf-8\">"
        f"<meta http-equiv=\"Content-Security-Policy\" content=\"{CSP}\">"
        f"<style>{base_css()}html,body{{width:{canvas.width}px;height:{canvas.height}px;}}</style>"
        f"</head><body>{body}</body></html>"
    )


def mark() -> str:
    """A plain geometric mark (two nested rounded squares), drawn with CSS only."""
    return "<div class=\"mark\"><div class=\"mark-inner\"></div></div>"


# ----- keyframe cards ---------------------------------------------------------------------


def image_card_html(image_uri: str, canvas: Canvas) -> str:
    """A real image (for example a screenshot) on a plain card (keyframe of `image_card`; no text)."""
    body = (
        "<div class=\"card-bg\"></div>"
        f"<div class=\"image-frame\"><img src=\"{esc(image_uri)}\" alt=\"\"></div>"
    )
    return page(body, canvas)


def end_card_html(overlay: SceneOverlay | None, canvas: Canvas, *, cta: str | None = None, footer: str = "") -> str:
    """Mark, optional title and lines, optional call-to-action button, optional footer line."""
    parts = [mark()]
    if overlay is not None and overlay.template != "none":
        if overlay.title:
            parts.append(f"<div class=\"tag\">{esc(overlay.title)}</div>")
        for line in overlay.lines:
            parts.append(f"<div class=\"sub\">{esc(line)}</div>")
    if cta:
        parts.append(f"<div class=\"btn\">{esc(cta)}</div>")
    if footer:
        parts.append(f"<div class=\"url\">{esc(footer)}</div>")
    body = "<div class=\"dark-bg\"></div><div class=\"center\">" + "".join(parts) + "</div>"
    return page(body, canvas)


def text_card_html(overlay: SceneOverlay | None, canvas: Canvas, *, footer: str = "") -> str:
    """Big title and body lines on the dark background, optional footer line."""
    parts: list[str] = []
    if overlay is not None and overlay.template != "none":
        if overlay.title:
            parts.append(f"<div class=\"title-xl\">{esc(overlay.title)}</div>")
        if overlay.lines:
            parts.append("<div class=\"body-lines\">" + "".join(f"<div>{esc(line)}</div>" for line in overlay.lines) + "</div>")
    footer_html = ""
    if footer:
        footer_html = f"<div class=\"footer\"><div class=\"url\">{esc(footer)}</div></div>"
    body = "<div class=\"dark-bg\"></div><div class=\"center\">" + "".join(parts) + "</div>" + footer_html
    return page(body, canvas)


# ----- overlays -----------------------------------------------------------------------------


def overlay_layer_count(overlay: SceneOverlay | None) -> int:
    if overlay is None or overlay.is_empty:
        return 0
    if overlay.template == "bubbles":
        return max(1, len(overlay.lines))
    return 1


def overlay_layers_html(overlay: SceneOverlay | None, canvas: Canvas) -> list[str]:
    """Transparent overlay pages, one per layer, in appearance order.

    `bubbles` gets one layer per line: every layer lays out the whole stack
    (so bubbles never move) but shows only its own bubble; the title, if any,
    rides on the first layer as a caption line.
    """
    if overlay is None or overlay.is_empty:
        return []
    template = overlay.template
    if template == "bubbles":
        lines = list(overlay.lines)
        layers: list[str] = []
        count = max(1, len(lines))
        for k in range(count):
            bubbles = "".join(
                f"<div class=\"bubble{' right' if i % 2 else ''}{'' if i == k else ' hidden'}\">{esc(line)}</div>"
                for i, line in enumerate(lines)
            )
            body = f"<div class=\"stack\">{bubbles}</div>"
            if k == 0 and overlay.title:
                body += f"<div class=\"cap\"><div class=\"line\">{esc(overlay.title)}</div></div>"
            layers.append(page(body, canvas))
        return layers
    if template == "pills":
        inner = ""
        if overlay.title:
            inner += f"<div class=\"line\">{esc(overlay.title)}</div>"
        if overlay.lines:
            inner += "<div class=\"pills\">" + "".join(f"<div class=\"pill\">{esc(p)}</div>" for p in overlay.lines) + "</div>"
        return [page(f"<div class=\"cap\">{inner}</div>", canvas)]
    # caption: stacked dark lines.
    rows = []
    if overlay.title:
        rows.append(f"<div class=\"line\">{esc(overlay.title)}</div>")
    small = " small" if overlay.title else ""
    rows += [f"<div class=\"line{small}\">{esc(line)}</div>" for line in overlay.lines]
    return [page(f"<div class=\"cap\">{''.join(rows)}</div>", canvas)]


def layer_names(prefix: str, count: int) -> Sequence[str]:
    return [f"{prefix}-{k}.png" for k in range(count)]
